"""Read trusted SONIC checkpoints without initializing a simulator or optimizer."""

import json
import os
from pathlib import Path

import numpy as np
import torch

run, lib, out = (Path(os.environ[k]) for k in ("RUN", "LIB", "E"))
rows = [
    json.loads(line)["variants"][0]
    for line in (lib / "train/semantic_manifest.jsonl").open()
]
starts = np.cumsum([0] + [(r["frames"] + 49) // 50 for r in rows])
for f in (run / "adaptive_sampling_stats").glob("*.json"):
    s = json.loads(f.read_text())
    for r in [s["max_bin"], s["max_motion"]]:
        i = r["motion_id"]
        assert rows[i]["output_key"] == r["motion_key"]
        if "bin_id" in r:
            assert starts[i] + r["segment_index"] == r["bin_id"]
for step in (3200, 100, 1000, 2000, 3000):
    path = run / f"model_step_{step:06d}.pt"
    if step == 3200:
        path = out / path.name
    if step == 100:
        path = run / "audit/step_000100.pt"
    c = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    assert c["state"].global_step == step
    for k in ("policy_state_dict", "value_state_dict"):
        assert all(torch.isfinite(t).all() for t in c[k].values() if torch.is_tensor(t))
    a = c["env_state_dict"]["motion_lib"]
    ep = a["adp_samp_num_episodes"].numpy()
    fail = a["adp_samp_num_failures"].numpy()
    assert len(ep) == starts[-1] == len(fail)
    updated = (ep != 1) | (fail != 1)
    data = {}
    changed = np.add.reduceat(updated.astype(int), starts[:-1])
    for i, r in enumerate(rows):
        k = r["output_key"]
        if "squat" in k.lower():
            ix = slice(starts[i], starts[i + 1])
            data[k] = {
                "bins": int(starts[i + 1] - starts[i]),
                "updated": int(changed[i]),
                "episodes": ep[ix].tolist(),
                "failures": fail[ix].tolist(),
            }
    result = {
        "step": step,
        "policy_finite": True,
        "value_finite": True,
        "motions_updated": int((changed > 0).sum()),
        "squat_updated": sum(d["updated"] > 0 for d in data.values()),
        "squat": data,
    }
    (out / f"sampling_{step}.json").write_text(json.dumps(result, indent=2))
    print(step, result["motions_updated"], result["squat_updated"], flush=True)
    weights = {
        k: v
        for k, v in c["policy_state_dict"].items()
        if k.startswith("actor_module.encoders.")
    }
    torch.save(weights, out / f"encoders_{step}.pt")
    del c, weights
