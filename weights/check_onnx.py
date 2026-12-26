"""Run the bundled FP32 checks with NumPy and ONNX Runtime only."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent


def evaluate(key, data, schema, provider, batch):
    m = schema["models"][key]
    model = ROOT / "models" / m["file"]
    if hashlib.sha256(model.read_bytes()).hexdigest() != m["sha256"]:
        raise ValueError(f"Checksum mismatch for {model.name}")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    providers = (
        [(provider, {"use_tf32": "0"})]
        if provider == "CUDAExecutionProvider"
        else [provider]
    )
    sess = ort.InferenceSession(str(model), sess_options=opts, providers=providers)
    if sess.get_providers()[0] != provider:
        raise RuntimeError(f"Could not initialize {provider}")
    if (
        provider == "CUDAExecutionProvider"
        and sess.get_provider_options()[provider].get("use_tf32") != "0"
    ):
        raise RuntimeError("CUDA requested but TF32 disablement could not be verified.")
    (inp,) = sess.get_inputs()
    (out,) = sess.get_outputs()
    for tensor, name, width in [
        (inp, m["input"], m["width"]),
        (out, m["output"], m["output_width"]),
    ]:
        if (
            tensor.name != name
            or tensor.type != "tensor(float)"
            or len(tensor.shape) != 2
            or tensor.shape[1] != width
        ):
            raise ValueError(f"Unexpected {key} interface for {name}")
    predictions = []
    for x in data:
        if (
            x.dtype != np.float32
            or x.shape != (32, m["width"])
            or not np.isfinite(x).all()
        ):
            raise ValueError(f"Invalid {key} input")
        y = np.concatenate(
            [
                sess.run(
                    [out.name], {inp.name: np.ascontiguousarray(x[i : i + batch])}
                )[0]
                for i in range(0, len(x), batch)
            ]
        )
        if (
            y.dtype != np.float32
            or y.shape != (len(x), m["output_width"])
            or not np.isfinite(y).all()
        ):
            raise ValueError(f"Invalid {key} output")
        predictions.append(y)
    return predictions


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--batch", type=int, choices=[1, 32], default=32)
    args = p.parse_args()
    provider = (
        "CUDAExecutionProvider" if args.device == "cuda" else "CPUExecutionProvider"
    )
    if provider not in ort.get_available_providers():
        raise RuntimeError(
            f"{provider} unavailable. Installed providers: {ort.get_available_providers()}"
        )
    schema = json.loads((ROOT / "interface.json").read_text(encoding="utf-8"))
    with np.load(ROOT / "validation" / "samples.npz", allow_pickle=False) as d:
        smpl, h, z, a, k = [
            d[n] for n in ("smpl", "proprio", "tokens", "action", "kin")
        ]

    def run(key, *xs):
        return evaluate(key, xs, schema, provider, args.batch)

    print(
        f"ONNX Runtime {ort.__version__} | {provider} | batch {args.batch} | {len(smpl)} samples"
    )
    (tokens,) = run("encoder", smpl)
    act, chained = run("decoder", np.column_stack((z, h)), np.column_stack((tokens, h)))
    (kin,) = run("kin", z)
    (end_to_end,) = run("smpl", np.column_stack((smpl, h)))
    checks = [
        ("encoder", tokens, z, 0.0),
        ("decoder_same_tokens", act, a, 1e-4),
        ("kin_same_tokens", kin, k, 1e-4),
        ("smpl", end_to_end, a, 1e-4),
        ("split_vs_combined", chained, end_to_end, 1e-4),
    ]
    passed = True
    for name, y, ref, tol in checks:
        if (
            ref.shape != y.shape
            or ref.dtype != np.float32
            or not np.isfinite(ref).all()
        ):
            raise ValueError(f"Invalid {name} reference")
        err = np.max(np.abs(y.astype(np.float64) - ref), axis=1)
        outside = np.flatnonzero(err > tol)
        print(
            f"{name:22s} max_abs={err.max():.8g}  tolerance={tol:g}  failed={len(outside)}/{len(y)}"
        )
        if outside.size:
            passed = False
            print("  sample indices:", outside.tolist())
    print("PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
