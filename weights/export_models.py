"""Re-export the deterministic A3 SMPL path from this trusted 32k checkpoint."""

from pathlib import Path
import hashlib, json, argparse
import torch
from torch import nn
import onnx

DIGEST = "04e61cf110628af91c4c5711e51f99dc12d59d4335abc82087aa38e75b6d6b65"
NAMES = {
    "encoder": ("model_step_032000_smpl_encoder.onnx", "smpl_obs", 840, "tokens", 64),
    "decoder": ("model_step_032000_decoder.onnx", "obs_dict", 994, "action", 29),
    "kin": ("model_step_032000_kin_decoder.onnx", "tokens", 64, "reconstruction", 640),
    "smpl": ("model_step_032000_smpl.onnx", "obs_dict", 1770, "action", 29),
}


def check_identity(path):
    with Path(path).open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != DIGEST:
            raise ValueError("Checkpoint mismatch")


def get_weights(path):
    check_identity(path)
    cp = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    assert cp["global_step"] == 32000
    return cp["policy_state_dict"]


def from_state(d, path, dimensions):
    prefix = "actor_module." + path + ".module."
    weights = {k[len(prefix) :]: v for k, v in d.items() if k.startswith(prefix)}
    modules = []
    for i, (left, right) in enumerate(zip(dimensions, dimensions[1:])):
        if i:
            modules.append(nn.SiLU())
        modules.append(nn.Linear(left, right))
    seq = nn.Sequential(*modules).eval()
    seq.load_state_dict(weights, strict=True)
    assert all(
        torch.isfinite(v).all() and v.dtype == torch.float32
        for v in seq.state_dict().values()
    )
    return seq


def networks(path):
    d = get_weights(path)
    return {
        "smpl": from_state(d, "encoders.smpl", [840, 2048, 1024, 512, 512, 64]),
        "dyn": from_state(
            d, "decoders.g1_dyn", [994, 2048, 2048, 1024, 1024, 512, 512, 29]
        ),
        "kin": from_state(d, "decoders.g1_kin", [64, 2048, 1024, 512, 512, 640]),
    }


def pack(x):
    # SONIC external observation order is feature-major. BaseModule expects frame-major.
    a, b, c = torch.split(x, [720, 60, 60], dim=-1)
    return torch.cat(
        [a.reshape(-1, 10, 72), b.reshape(-1, 10, 6), c.reshape(-1, 10, 6)], -1
    ).reshape(-1, 840)


class Encoder(nn.Module):
    def __init__(self, seq):
        super().__init__()
        self.mlp = seq
        # vector_quantize_pytorch.FSQ.bound, levels=32, eps=1e-3.
        half = (torch.tensor([32] * 32, dtype=torch.int32) - 1) * (1 + 1e-3) / 2
        self.register_buffer("half_l", half)
        self.register_buffer("shift", torch.atanh(0.5 / half))

    def forward(self, x):
        u = self.mlp(pack(x)).reshape(-1, 2, 32)
        bounded = torch.tanh(u + self.shift) * self.half_l - 0.5
        return (torch.round(bounded) / 16.0).reshape(-1, 64)


class EndToEnd(nn.Module):
    def __init__(self, enc, dec):
        super().__init__()
        self.encoder = enc
        self.decoder = dec

    def forward(self, x):
        z = self.encoder(x[:, :840])
        return self.decoder(torch.cat([z, x[:, 840:]], dim=-1))


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    m = networks(args.checkpoint)
    enc = Encoder(m["smpl"])
    graphs = {
        "encoder": enc,
        "decoder": m["dyn"],
        "kin": m["kin"],
        "smpl": EndToEnd(enc, m["dyn"]),
    }
    for key, model in graphs.items():
        fn, inp, n, output, k = NAMES[key]
        f = args.out / fn
        if f.exists():
            raise FileExistsError(f)
        model.eval()
        torch.onnx.export(
            model,
            torch.zeros(2, n),
            str(f),
            input_names=[inp],
            output_names=[output],
            dynamic_axes={inp: {0: "batch"}, output: {0: "batch"}},
            opset_version=17,
            do_constant_folding=True,
            export_params=True,
            dynamo=False,
        )
        graph = onnx.load(str(f))
        props = {
            "source_sha256": DIGEST,
            "step": "32000",
            "path": key,
            "input_format": "float32",
            "fsq": "2x32, 32 levels",
            "schema": "See interface.json",
            "output": output,
        }
        onnx.helper.set_model_props(graph, props)
        graph.graph.output[0].type.tensor_type.shape.dim[1].dim_value = k
        assert len(graph.graph.input) == len(graph.graph.output) == 1
        assert all(v.domain in ("", "ai.onnx") for v in graph.graph.node)
        onnx.checker.check_model(graph, full_check=True)
        onnx.save_model(graph, str(f), save_as_external_data=False)
        print(key, fn, inp, n, output, k, f.stat().st_size, flush=True)


if __name__ == "__main__":
    main()
