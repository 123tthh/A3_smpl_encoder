"""A3 089 closed-chain MuJoCo plant and the step 32k ONNX policy. Simulation only."""

import hashlib
import json
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
import onnxruntime as ort

from .pico import DT, SHARE, SONIC, features

sys.path.insert(0, str(SONIC))
from gear_sonic.scripts import sim2sim_a3_mujoco as runtime


class Simulation:
    def __init__(self):
        m = self.model = mj.MjModel.from_xml_path(str(runtime.DEFAULT_LOOP_MJCF))
        self.data = mj.MjData(m)
        self.rt = runtime.build_loop_runtime(m, runtime.DEFAULT_URDF)
        self.mp = self.rt.mapping
        self.controls = runtime.controls_for_loop(self.mp)
        self.solver = runtime.A3LoopSolverBridge(
            runtime.DEFAULT_SOLVER_LIB,
            runtime.DEFAULT_SOLVER_INCLUDE,
            Path.home() / ".cache/a3-pico/solver",
            False,
        )
        self.substeps = round(DT / m.opt.timestep)
        spec = json.loads((SHARE / "interface.json").read_text())
        for names in (
            spec["action"]["joint_order"],
            spec["actor_obs"]["joint_order"],
            spec["reference_joint_order"],
        ):
            if names != list(self.mp.il_joint_names):
                raise RuntimeError("089 joint order does not match ONNX interface")
        np.testing.assert_allclose(
            self.mp.default_q_il, spec["actor_obs"]["default_joint_pos_rad"]
        )
        if self.substeps != 20 or not np.isclose(self.substeps * m.opt.timestep, DT):
            raise RuntimeError("Expected 1 ms physics and 20 ms policy")
        info = spec["models"]["smpl"]
        model = SHARE / "models" / info["file"]
        if hashlib.sha256(model.read_bytes()).hexdigest() != info["sha256"]:
            raise ValueError(f"ONNX SHA-256 mismatch in {model}")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        self.policy = ort.InferenceSession(
            str(model), opts, providers=["CPUExecutionProvider"]
        )
        self.reset()

    def reset(self):
        m, d = self.model, self.data
        mj.mj_resetData(m, d)
        d.qpos[:] = runtime.loop_key_qpos(m)
        runtime.fill_loop_qpos_motors(
            d.qpos, self.rt, self.solver, self.mp.default_q_mj29
        )
        runtime.set_loop_heads_zero(d, self.rt)
        mj.mj_forward(m, d)
        feet = [m.body(side + "_ankle_roll_Link").id for side in ("left", "right")]
        self.soles = np.flatnonzero(
            np.isin(m.geom_bodyid, feet) & (m.geom_contype != 0)
        )
        lowest = min(runtime.geom_lowest_world_z(m, d, i) for i in self.soles)
        d.qpos[2] += 0.001 - lowest
        mj.mj_forward(m, d)
        self.action = np.zeros(29)
        self.history = runtime.prime_history(self.terms())

    def terms(self):
        return runtime.build_loop_current_obs_terms(
            self.model, self.data, self.rt, self.solver, self.action
        )

    def step(self, window):
        m, d = self.model, self.data
        pelvis = runtime.body_quat_wxyz(d, self.mp.anchor_body_id)
        obs = np.concatenate(
            (features(window, pelvis), runtime.flatten_history(self.history))
        )
        if obs.shape != (1770,) or not np.isfinite(obs).all():
            raise ValueError("Invalid policy input")
        action = self.policy.run(["action"], {"obs_dict": obs[None]})[0][0]
        if action.shape != (29,) or not np.isfinite(action).all():
            raise ValueError("Invalid ONNX action")
        self.action = np.clip(action.astype(float), -20.0, 20.0)
        target = self.mp.default_q_il + self.action * self.mp.action_scale_il
        commands = runtime.target_il_to_actuator_targets(self.mp, target)
        for _ in range(self.substeps):
            runtime.apply_loop_pd_control(
                m, d, self.rt, self.solver, self.controls, commands
            )
            mj.mj_step(m, d)
            runtime.set_loop_heads_zero(d, self.rt)
        mj.mj_forward(m, d)
        runtime.append_history(self.history, self.terms())
        if np.any(d.warning.number) or not np.isfinite(d.qpos).all():
            raise RuntimeError(f"MuJoCo warning at {d.time:.3f}s {d.warning.number}")
        if d.qpos[2] < 0.24 or d.xmat[self.mp.anchor_body_id, 8] < 0.25:
            raise RuntimeError(
                f"Fall guard at {d.time:.3f}s, pelvis height {d.qpos[2]:.3f} m"
            )
