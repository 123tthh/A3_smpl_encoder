"""Check real policy routing and actual weight changes, without changing SONIC's losses."""
import json
import math
import os
from pathlib import Path

import torch
from transformers import TrainerCallback
from gear_sonic.trl.modules.universal_token_modules import UniversalTokenModule


class JointTokens(UniversalTokenModule):
    route = None

    def assemble_all_tokens(self, encoded_tokens, encoder_masks, batch_size, seq_len):
        result = super().assemble_all_tokens(encoded_tokens, encoder_masks, batch_size, seq_len)
        # During a PPO update, compare the exact quantized tokens supplied to the decoder.
        if self.route is None and torch.is_grad_enabled() and os.getenv("RANK", "0") == "0":
            mask = encoder_masks["smpl"]
            if mask is not None and encoded_tokens["smpl"].numel():
                routed = result.flatten(0, 1)[mask]
                if not torch.equal(routed, encoded_tokens["smpl"]):
                    raise RuntimeError("Robot tokens overwrite the SMPL path")
                self.route = {"smpl_rows": int(mask.sum()), "rows": mask.numel(),
                              "paired_rows": int((mask & encoder_masks["g1"]).sum())}
                print("[joint-routing]", self.route, flush=True)
        return result


class JointUpdates(TrainerCallback):
    def __init__(self, save_dir):
        self.path = Path(save_dir) / "joint_updates.jsonl"
        self.initial = {}
        self.rank_audit = os.getenv("A3_RANK_AUDIT") == "1"

    def on_train_begin(self, args, state, control, model, **kwargs):
        if not state.is_world_process_zero:
            return
        net = model.policy.actor_module
        for group, names in [(net.encoders, ("g1", "smpl")), (net.decoders, ("g1_dyn", "g1_kin"))]:
            for name in names:
                param = next(p for p in group[name].parameters() if p.requires_grad and p.ndim == 2)
                self.initial[name] = (param, param.detach().clone())

    @torch.no_grad()
    def on_step_end(self, args, state, control, model, **kwargs):
        if self.rank_audit and state.global_step > 0:
            from a3_smpl.rank_audit import record

            record(self.path.parent, state.global_step, model.policy.actor_module)
        if not self.initial or state.global_step == 0:
            return
        deltas = {k: (p - initial).abs().max().item()
                  for k, (p, initial) in self.initial.items()}
        route = model.policy.actor_module.route
        ok = bool(route and route["paired_rows"] and all(
            math.isfinite(delta) and delta > 0 for delta in deltas.values()))
        record = {"step": state.global_step, "max_abs_delta": deltas,
                  "routing": route, "verified": ok}
        print("[joint-updates]", json.dumps(record), flush=True)
        with self.path.open("a") as stream:
            print(json.dumps(record), file=stream)
        if ok:
            self.initial.clear()
        elif state.global_step >= 3:
            raise RuntimeError("Joint training audit failed, see joint_updates.jsonl")
