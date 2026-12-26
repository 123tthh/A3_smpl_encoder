"""Generate deterministic, synthetic numerical fixtures from the PyTorch policy."""

from pathlib import Path

import numpy as np
import torch

from export_models import Encoder, networks

root = Path(__file__).resolve().parent


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    rng = np.random.default_rng(32000)
    models = networks(root / "models/a3_step_032000_policy.pt")
    smpl = torch.from_numpy(rng.normal(0, 0.3, (32, 840)).astype("float32"))
    history = torch.from_numpy(rng.normal(0, 0.2, (32, 930)).astype("float32"))
    z = Encoder(models["smpl"])(smpl)
    action = models["dyn"](torch.cat([z, history], dim=1))
    np.savez_compressed(
        root / "validation/samples.npz",
        smpl=smpl.numpy(),
        proprio=history.numpy(),
        tokens=z.numpy(),
        action=action.numpy(),
        kin=models["kin"](z).numpy(),
    )


if __name__ == "__main__":
    main()
