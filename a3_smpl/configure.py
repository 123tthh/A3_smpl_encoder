"""Generate a complete Hydra experiment from the pinned AgiBot release."""
from pathlib import Path
import xml.etree.ElementTree as ET

import yaml

ROOT = Path(__file__).resolve().parents[1]
SONIC = ROOT / "third_party/sonic_for_a3/gear_sonic"
EXPS = SONIC / "config/exp/manager/universal_token/all_modes"


def generate():
    opts = yaml.safe_load((ROOT / "configs/joint.yaml").read_text())
    cfg = yaml.safe_load((EXPS / "sonic_a3_089.yaml").read_text())
    cfg.update(checkpoint=None, resume=False, resume_in_place=False, auto_load_latest=False)
    cfg["manager_env"]["_target_"] = "a3_smpl.scene.make_scene"
    motion = cfg["manager_env"]["commands"]["motion"]
    probs = motion["encoder_sample_probs"]
    weights = opts["encoder_weights"]
    if set(weights) != {"g1", "smpl"} or min(weights.values()) <= 0:
        raise ValueError("Require both robot and SMPL paths")
    # Keep the release's encoder_index column order (including inactive columns).
    probs.update({k: float(weights.get(k, 0)) for k in probs})
    motion.update(teleop_sample_prob_when_smpl=0.0, coactivate_g1_when_a3_fast=False,
                  cat_upper_body_poses=False)
    motion["motion_lib_cfg"].update(smpl_motion_file="???", motion_file="???",
                                    target_fps=50, smpl_y_up=True)
    net = cfg["algo"]["config"]["actor"]["backbone"]
    net.update(active_encoders=["g1", "smpl"], active_decoders=["g1_dyn", "g1_kin"],
               rollout_decoders=["g1_dyn"], rollout_encoder_exclusions={"g1": ["smpl"]},
               reencode_smpl_g1_recon=True, cache_encoded_cpu=False,
               aux_loss_coef=opts["loss_weights"], aux_loss_func={},
               _target_="a3_smpl.audit.JointTokens")
    for key in net["active_encoders"]:
        net["encoders"][key]["freeze"] = False
    for key in net["active_decoders"]:
        net["decoders"][key]["freeze"] = False
    for key in net["aux_loss_coef"]:
        term = SONIC / "config/aux_losses/terms" / f"{key}.yaml"
        net["aux_loss_func"][key] = yaml.safe_load(term.read_text())[key]
    cfg["callbacks"]["joint_updates"] = {
        "_target_": "a3_smpl.audit.JointUpdates", "save_dir": "${experiment_dir}"}
    return cfg


def install():
    urdf = SONIC / "data/assets/robot_description/urdf/a3/a3_089_rigid_foot.urdf"
    for mesh in ET.parse(urdf).findall(".//mesh"):
        asset = urdf.parent / mesh.attrib["filename"]
        # The stock collision preflight does not check the visual meshes.
        if not asset.is_file() or asset.stat().st_size < 160:
            raise RuntimeError(f"Missing A3 mesh or Git LFS pointer: {asset}")
    converter = ROOT / "third_party/IsaacLab/source/isaaclab/isaaclab/sim/converters/asset_converter_base.py"
    code = converter.read_text()
    old = 'self._usd_dir = f"/tmp/IsaacLab/usd_'
    new = '''self._usd_dir = f"{os.environ.get('TMPDIR', '/tmp')}/IsaacLab/usd_{os.getpid()}_'''
    if old in code:
        converter.write_text(code.replace(old, new, 1))
    elif new not in code:
        raise RuntimeError("Unexpected Isaac Lab converter")
    # A world-wide /tmp lock created by a different Unix user cannot be opened.
    trainer = SONIC / "train_agent_trl.py"
    old = 'lock_path="/tmp/isaaclab_app_launcher.lock"'
    new = 'lock_path=os.path.join(os.environ.get("TMPDIR", "/tmp"), "isaaclab_app_launcher.lock")'
    code = trainer.read_text()
    marker = '        args_cli.device = device\n'
    if old in code:
        code = code.replace(old, new, 1)
    elif new not in code:
        raise RuntimeError("Unexpected launcher version, check the AgiBot pin")
    # Each rank needs a writable Kit root. Keep all changes in this project's checkout.
    kit = '        # AppLauncher can\'t handle multiple processes'
    if 'os.environ.get("A3_KIT_ROOT")' not in code:
        if kit not in code or marker not in code:
            raise RuntimeError("Unexpected Kit options")
        extra = '''        if os.environ.get("A3_KIT_ROOT"):
            rank_root = Path(os.environ["A3_KIT_ROOT"]) / os.environ.get("LOCAL_RANK", "0")
            rank_root.mkdir(parents=True, exist_ok=True)
            args_cli.kit_args += f" --portable-root {rank_root}"
            user_exts = Path.home() / ".local/share/ov/data/exts/v2"
            if user_exts.is_dir():
                args_cli.kit_args += f" --ext-folder {user_exts}"

'''
        code = code.replace(kit, extra + kit, 1)
    if code != trainer.read_text():
        trainer.write_text(code)
    path = EXPS / "sonic_a3u_scratch.yaml"
    rendered = "# @package _global_\n" + yaml.safe_dump(generate(), sort_keys=False)
    if not path.exists() or path.read_text() != rendered:
        path.write_text(rendered)
    print("A3 Ultra scratch Hydra experiment", path)


if __name__ == "__main__":
    install()
