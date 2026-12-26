"""Record valid, pre-reset frames and paired inputs from the released SONIC evaluator."""

import os
from pathlib import Path

import numpy as np
import torch
from gear_sonic.trl.callbacks.im_eval_callback import ImEvalCallback


class SquatTrace(ImEvalCallback):
    def _pre_evaluate_policy(self, reset_env=True):
        # Generic tracking/eval uses lowercase "_link". Match the release's
        # case-sensitive A3 body names before scoring any trajectory.
        tm = self.env.env.termination_manager
        names = list(self.env.motion_command.cfg.body_names)
        assert names[0] == "pelvis_link"
        lookup = {s.lower(): s for s in names}
        assert len(lookup) == len(names)
        for name in ("ee_body_pos", "foot_pos_xyz"):
            cfg = tm.get_term_cfg(name)
            cfg.params["body_names"] = [
                lookup[k.lower()] for k in cfg.params["body_names"]
            ]
            assert len(cfg.params["body_names"]) == (4 if name == "ee_body_pos" else 2)
            tm.set_term_cfg(name, cfg)
            print("Scored term", name, cfg.params, flush=True)
        super()._pre_evaluate_policy(reset_env)
        self.frames = []
        self.features = []
        self.reasons = []
        self.destination = Path(self.output_dir)
        self.destination.mkdir(parents=True, exist_ok=False)

    def env_step(self, actor_state):
        net = self.model.policy.actor_module
        obs = actor_state["obs"]["tokenizer"]
        if obs.ndim == 2:
            obs = obs.unsqueeze(1)
        obs = net.parse_tokenizer_obs({"tokenizer": obs})
        if not self.frames:
            m = self.env._motion_lib
            self.keys = np.array(
                [str(m._motion_data_keys[i]) for i in m._curr_motion_ids.tolist()]
            )
            print("Evaluated keys", self.keys, flush=True)
            print(
                "Input shapes", {k: tuple(v.shape) for k, v in obs.items()}, flush=True
            )
            print(
                "Termination terms",
                self.env.env.termination_manager.active_terms,
                flush=True,
            )
        paired = [
            torch.cat([obs[k] for k in net.encoder_input_features[branch]], -1).flatten(
                1
            )
            for branch in ("g1", "smpl")
        ]
        if paired[0].shape[1] != 640 or paired[1].shape[1] != 840:
            raise ValueError("unexpected encoder input shapes")
        if not os.getenv("A3_TRACE_ONLY"):
            self.features.append(torch.cat(paired, -1).cpu().numpy())
        return super().env_step(actor_state)

    def _post_eval_env_step(self, actor_state):
        term, valid = self._eval_step_masks(actor_state)
        gt = self.env.get_env_data("ref_body_pos_extend")
        pred = self.env.get_env_data("rigid_body_pos_extend")
        tm = self.env.env.termination_manager
        self.reasons.append(
            torch.stack([tm.get_term(n) for n in tm.active_terms], -1).cpu().numpy()
        )
        self.frames.append(
            torch.stack(
                (
                    gt[:, 0, 2],
                    pred[:, 0, 2],
                    valid.float(),
                    term.float(),
                    (gt - pred).norm(dim=-1).mean(-1),
                    actor_state["extras"]["time_outs"].float(),
                ),
                -1,
            )
            .cpu()
            .numpy()
        )
        state = super()._post_eval_env_step(actor_state)
        if state.get("end_eval", False):
            np.savez_compressed(
                self.destination / "traces.npz",
                keys=self.keys,
                frames=self.frames,
                reasons=self.reasons,
                terms=np.array(tm.active_terms),
            )
            if self.features:
                np.save(self.destination / "features.npy", np.stack(self.features))
        return state
