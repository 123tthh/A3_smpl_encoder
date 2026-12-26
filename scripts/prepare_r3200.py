"""Patch only a new experiment's private copy of the pinned 089 trainer."""

import sys
from pathlib import Path

import yaml


def patch(path, before, after):
    s = path.read_text()
    if s.count(before) != 1:
        raise ValueError(f"Unexpected release in {path}: {before}")
    s = s.replace(before, after)
    if path.suffix == ".py":
        compile(s, str(path), "exec")
    path.write_text(s)


def prepare(code):
    sonic = code / "gear_sonic"
    f = code / "train_a3_089.sh"
    patch(f, 'TRAIN_MODE="fine_tune"', 'TRAIN_MODE="resume"')
    patch(f, ' resume=false"', ' resume=true"')
    patch(f, "++resume=false", "++resume=true ++resume_in_place=false")
    f = sonic / "utils/motion_lib/motion_lib_base.py"
    patch(
        f,
        "    def load_motions(\n",
        """    from a3_smpl import resume_squat

    @resume_squat.limited_load
    def load_motions(
""",
    )
    patch(
        f,
        """        manager = mp.Manager()
        queue = manager.Queue()""",
        """        # No fork or IPC manager from an active CUDA / Isaac process.
        if self.multi_thread or self.randomize_upper_body_poses:
            raise ValueError("A3 resume requires serial motion loading")
        queue = None""",
    )
    patch(
        f,
        """        if random_sample:
            sample_idxes = torch.multinomial(""",
        """        if random_sample and self.m_cfg.get("squat_share"):
            sample_idxes = self.resume_squat.stratify(self, num_motion_to_load)
        elif random_sample:
            sample_idxes = torch.multinomial(""",
    )
    patch(
        f,
        '        logger.info(f"Loading {num_motion_to_load} motions...")',
        """        if hasattr(self, "squat_pool"):
            self._sampling_batch_prob = self.resume_squat.mix(
                self._sampling_batch_prob, self.squat_pool, self.m_cfg.squat_share)
        logger.info(f"Loading {num_motion_to_load} motions...")""",
    )
    patch(
        f,
        "        if not self.adp_samp_use_paired_motions:\n            return",
        """        self.resume_squat.apply_strata(self)
        if not self.adp_samp_use_paired_motions:
            return""",
    )
    patch(
        f,
        '                print("Adaptive sampling state dict does not match. Skipping load.")',
        '                raise RuntimeError("Adaptive sampler size changed")',
    )
    f = sonic / "envs/manager_env/mdp/rewards.py"
    patch(
        f,
        "    tracking_anchor_pos = None",
        "    tracking_anchor_pos = None\n    deep_squat_height = None",
    )
    f = sonic / "trl/trainer/ppo_trainer.py"
    patch(
        f,
        "range(1, args.num_total_batches + 1)",
        "range(self.state.global_step + 1, args.num_total_batches + 1)",
    )
    patch(f, "policy_state_dict, strict=False", "policy_state_dict, strict=resume")
    patch(
        f,
        """                    for param_group in self.optimizer.param_groups:
                        param_group["lr"] = self.args.learning_rate""",
        """                    # Preserve the saved optimizer group LRs as well as the adaptive LR.""",
    )
    patch(
        f,
        '        print(f"Loaded checkpoint from step',
        """        if resume:
            assert self.state.global_step == self.lr_scheduler.state_dict()["last_epoch"] == 3200
            assert self.state.tot_timesteps == 3200 * 8 * 12288 * 24
            assert len(self.optimizer.state_dict()["state"]) == len(checkpoint["optimizer_state_dict"]["state"]) > 0
            print("[a3-restored]", self.accelerator.process_index, self.state.global_step,
                  self.state.tot_timesteps, len(self.optimizer.state_dict()["state"]),
                  self.args.learning_rate, [g["lr"] for g in self.optimizer.param_groups], flush=True)
        print(f"Loaded checkpoint from step""",
    )
    f = code / "a3_smpl/rank_audit.py"
    patch(
        f, "(1, 20, 55, 90, 125, 249, 250, 251)", "(3201, 3202, 3249, 3250, 3251, 3300)"
    )
    patch(f, "if step == 1:", "if step == 3201:")
    exp = sonic / "config/exp/manager/universal_token/all_modes"
    cfg = yaml.safe_load((exp / "sonic_a3u_scratch.yaml").read_text())
    cfg.update(resume=True, resume_in_place=False, auto_load_latest=False)
    env = cfg["manager_env"]
    env["commands"]["motion"]["motion_lib_cfg"].update(
        multi_thread=False, squat_share=0.05
    )
    env["rewards"]["deep_squat_height"] = {
        "_target_": "isaaclab.managers.RewardTermCfg",
        "func": "a3_smpl.resume_squat:squat_tracking",
        "weight": 1.5,
        "params": {"command_name": "motion", "std": 0.16, "start": 0.75, "full": 0.50},
    }
    with (exp / "sonic_a3u_r3200.yaml").open("x") as stream:
        stream.write("# @package _global_\n" + yaml.safe_dump(cfg, sort_keys=False))


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
