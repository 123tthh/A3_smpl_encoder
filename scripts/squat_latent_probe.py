"""Compare frozen SONIC encoders on the identical valid pre-action squat observations."""

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from vector_quantize_pytorch import FSQ


def encode(w, branch, x):
    for i in range(0, 9, 2):
        p = f"actor_module.encoders.{branch}.module.{i}"
        x = F.linear(x, w[p + ".weight"], w[p + ".bias"])
        if i != 8:
            x = F.silu(x)
    assert x.shape[1] == 64 and torch.isfinite(x).all()
    return x


@torch.inference_mode()
def main(folder):
    out = Path(os.environ["E"])
    data = np.load(folder / "traces.npz")
    x = np.load(folder / "features.npy", mmap_mode="r")
    valid = data["frames"][:, :, 2].astype(bool)
    assert len(set(data["keys"])) == 32 and x.shape[:2] == valid.shape
    quant = FSQ(levels=[32] * 32, return_indices=False).eval()
    results = []
    for step in [100, 1000, 2000, 3000, 3200]:
        w = torch.load(
            out / f"encoders_{step}.pt", map_location="cpu", weights_only=True
        )
        for group in ["all", "train", "val"]:

            def match(k, group=group):
                val = "__A359" in k or "__A492" in k
                return group == "all" or (group == "val") == val

            groups = [
                x[valid[:, i], i]
                for i, k in enumerate(data["keys"])
                if match(k) and valid[:, i].any()
            ]
            batch = torch.from_numpy(np.concatenate(groups))
            # A fixed half-trajectory offset keeps the clip, performer and marginal distribution.
            offsets = []
            for g in groups:
                offsets.extend(np.roll(np.arange(len(g)), len(g) // 2) + len(offsets))
            a = encode(w, "g1", batch[:, :640])
            b = encode(w, "smpl", batch[:, 640:])
            mse = (a - b).square().mean()
            shift = (a - b[offsets]).square().mean()
            va = a.var(0, unbiased=False).mean()
            vb = b.var(0, unbiased=False).mean()
            bias = (a.mean(0) - b.mean(0)).square().mean()
            cos = ((a - a.mean(0)) * (b - b.mean(0))).mean() / (va * vb).sqrt()
            qa, qb = [quant(z.reshape(-1, 2, 32))[0].flatten(1) for z in (a, b)]
            r = {
                "step": step,
                "group": group,
                "n": len(a),
                "clips": len(groups),
                "mse": float(mse),
                "time_shift_mse": float(shift),
                "normalized_mse": float(mse / (va + vb)),
                "centered_corr": float(cos),
                "mean_bias_mse": float(bias),
                "g1_std": float(va.sqrt()),
                "smpl_std": float(vb.sqrt()),
                "smpl_token_std": float(qb.var(0, unbiased=False).mean().sqrt()),
                "distinct_smpl_codes": int(torch.unique(qb, dim=0).shape[0]),
                "fsq_element_match": float((qa == qb).float().mean()),
            }
            results.append(r)
            if group == "all":
                print(
                    step,
                    len(a),
                    " ".join(
                        f"{k}={v:.5g}"
                        for k, v in r.items()
                        if k not in ("step", "group", "n", "clips")
                    ),
                )
    (folder / "latent_probe.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
