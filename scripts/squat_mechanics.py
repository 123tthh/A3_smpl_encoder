"""Capture pre-reset joint and aligned ankle signals in a stand-alone evaluator."""

import numpy as np
import torch
from squat_eval_trace import SquatTrace


class MechanicsTrace(SquatTrace):
    def _pre_evaluate_policy(self, reset_env=True):
        super()._pre_evaluate_policy(reset_env)
        c = self.env.motion_command
        names = list(c.robot.joint_names)
        self.joints = [
            side + "_" + joint + "_joint"
            for side in ("left", "right")
            for joint in ("hip_pitch", "knee", "ankle_pitch")
        ]
        mapping = (
            c.body_joint_indices.tolist() if c.has_dof_mismatch else range(len(names))
        )
        refnames = [names[j] for j in mapping]
        r = [refnames.index(name) for name in self.joints]
        s = [names.index(name) for name in self.joints]
        self.limits = c.robot.data.joint_pos_limits[0, s].cpu().numpy()
        self.soft = c.robot.data.soft_joint_pos_limits[:, s].cpu().numpy()
        tm = self.env.env.termination_manager
        cfg = tm.get_term_cfg("foot_pos_xyz")
        assert cfg.params["threshold"] == 0.25
        ankles = [
            list(c.cfg.body_names).index(body) for body in cfg.params["body_names"]
        ]
        assert ankles == [3, 6]
        original = cfg.func
        self.samples = []
        print("leg joint mapping", self.joints, r, s, self.limits, flush=True)

        def capture(env, **params):
            # Return the original result unchanged. Log the exact pre-reset position residual.
            result = original(env, **params)
            ref = c.body_pos_relative_w[:, ankles]
            actual = c.robot_body_pos_w[:, ankles]
            z = env.scene.env_origins[:, 2]
            self.current = torch.cat(
                [
                    c.joint_pos[:, r],
                    c.robot_joint_pos[:, s],
                    c.robot.data.joint_pos_target[:, s],
                    (actual - ref).flatten(1),
                    (ref[:, :, 2] - z[:, None]),
                    (actual[:, :, 2] - z[:, None]),
                    (c.anchor_pos_w[:, 2] - z)[:, None],
                    (c.robot_anchor_pos_w[:, 2] - z)[:, None],
                    result.float()[:, None],
                    c.robot_joint_vel[:, s],
                    c.robot.data.applied_torque[:, s],
                    (c.time_steps + c.motion_start_time_steps).reshape(-1, 1).float(),
                ],
                -1,
            )
            return result

        cfg.func = capture
        tm.set_term_cfg("foot_pos_xyz", cfg)

    def _post_eval_env_step(self, actor_state):
        self.samples.append(self.current.detach().cpu().numpy())
        state = super()._post_eval_env_step(actor_state)
        if state.get("end_eval", False):
            np.savez_compressed(
                self.destination / "mechanics.npz",
                keys=self.keys,
                joints=self.joints,
                limits=self.limits,
                soft_limits=self.soft,
                samples=self.samples,
            )
        return state
