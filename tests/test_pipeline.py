from pathlib import Path
import xml.etree.ElementTree as ET

import joblib
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from gear_sonic.data_process.convert_soma_csv_to_motion_lib import A3_29D_SPEC

from a3_smpl.configure import SONIC, generate
from a3_smpl.pack import align, actor_split, build, validate_smpl
from a3_smpl.select import select


def test_no_warm_start():
    cfg = generate()
    assert cfg["checkpoint"] is None and not cfg["resume"] and not cfg["auto_load_latest"]
    net = cfg["algo"]["config"]["actor"]["backbone"]
    assert [name for name in net["encoders"] if name in net["active_encoders"]] == ["g1", "smpl"]
    assert net["active_decoders"] == ["g1_dyn", "g1_kin"]
    assert net["reencode_smpl_g1_recon"]
    assert set(net["aux_loss_coef"]) == set(net["aux_loss_func"]) == {
        "g1_smpl_latent", "g1_recon", "reencoded_smpl_g1_latent"}
    motion = cfg["manager_env"]["commands"]["motion"]
    assert motion["motion_lib_cfg"]["smpl_motion_file"] == "???"
    assert motion["encoder_sample_probs"] == dict(a3_fast=0., g1=1., smpl=1., teleop=0.)


def test_urdf_assets():
    urdf = SONIC / "data/assets/robot_description/urdf/a3/a3_089_rigid_foot.urdf"
    for mesh in ET.parse(urdf).findall(".//mesh"):
        asset = urdf.parent / mesh.attrib["filename"]
        with asset.open("rb") as stream:
            assert not stream.read(64).startswith(b"version https://git-lfs"), asset


def test_timing_and_shortest_rotation():
    seq = dict(A3_29D_SPEC)
    seq["joint_pos"] = np.zeros((121,31))
    seq["joint_pos"][:, 0] = np.linspace(0, 1, 121)
    seq["body_pos_w"] = np.zeros((121,1,3))
    q = Rotation.from_euler("z", np.linspace(179, 181, 121), degrees=True).as_quat()
    q[60:] *= -1
    seq["body_quat_w"] = q[:, None, [3,0,1,2]]
    result = align(seq, 121, 120, 51)
    assert result["dof"].shape == (51,29) and result["fps"] == 50
    assert result["dof"][25,0] == pytest.approx(.5)
    assert abs(result["root_rot"][25,2]) == pytest.approx(1.)
    with pytest.raises(ValueError, match="duration mismatch"):
        align(seq, 121, 120, 71)


def test_no_bad_pairs():
    assert actor_split("crouch__A245") == actor_split("crouch__A245_M")
    with pytest.raises(ValueError):
        actor_split("unknown")
    human = dict(pose_aa=np.zeros((60,72)), smpl_joints=np.zeros((60,24,3)),
                 transl=np.zeros((60,3)), fps=50)
    with pytest.raises(ValueError, match="empty"):
        validate_smpl(human)
    human["smpl_joints"][5,0,0] = np.nan
    with pytest.raises(ValueError, match="invalid"):
        validate_smpl(human)


def test_paired_layout(tmp_path: Path):
    src, raw, out = (tmp_path / folder for folder in ("src", "raw", "out"))
    raw.mkdir()
    key = "walk__A057"
    (raw / f"{key}.bvh").write_text("MOTION\nFrames: 121\nFrame Time: 0.008333\n")
    (raw / "other__A019.bvh").touch()
    smpl = dict(pose_aa=np.zeros((51,72)), smpl_joints=np.ones((51,24,3)),
                transl=np.zeros((51,3)), fps=50)
    joblib.dump(smpl, raw / f"{key}.pkl")
    columns = ["Frame"] + ["root_" + k + ax for k in ("translate","rotate") for ax in "XYZ"]
    columns.extend(A3_29D_SPEC["joint_names"])
    (raw / f"{key}.csv").write_text(",".join(columns)+"\n" +
        "".join(str(i) + ",0" * (len(columns)-1) + "\n" for i in range(121)))
    select(raw, raw, src)
    build(src, raw, out, 1)
    assert list((src / "bvh").iterdir()) == [src / "bvh" / f"{key}.bvh"]
    robot = joblib.load(out / "train/robot" / f"{key}.pkl")[key]
    human = joblib.load(out / "train/smpl" / f"{key}.pkl")
    assert robot["pose_aa"].shape == (51,32,3)
    assert human["smpl_joints"].shape == (51,24,3)
