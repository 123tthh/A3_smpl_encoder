import numpy as np
import pytest
from scipy.spatial.transform import Rotation as R

from a3_smpl.pico import (
    DATA,
    SHARE,
    align_heading,
    episode,
    features,
    parquet,
    root,
    validate,
    windows,
)
from a3_smpl.pico_live import PERIOD_NS, BodyStream, interpolate, read_body


def test_block_order_and_heading():
    row = np.r_[np.arange(72) / 100, 1.0, 0.0, 0.0, 0.0, np.arange(6)]
    rows = np.tile(row, (11, 1))
    rows[1:, 72:76] = np.roll(R.from_euler("z", np.pi / 2).as_quat(), 1)
    w = list(windows(rows))
    x = features(w[0], row[72:76])
    assert x.shape == (840,) and x.dtype == np.float32
    np.testing.assert_allclose(x[:720], np.tile(row[:72], 10))
    np.testing.assert_allclose(
        x[720:732], [1, 0, 0, 1, 0, 0, 0, -1, 1, 0, 0, 0], atol=1e-6
    )
    np.testing.assert_array_equal(x[780:], np.tile(row[-6:], 10))
    np.testing.assert_array_equal(w[-1][0], w[-1][-1])
    r = align_heading(rows[1:])
    np.testing.assert_allclose(r[0, 72:76], [1, 0, 0, 0], atol=1e-6)
    np.testing.assert_array_equal(r[0, :72], row[:72])
    assert np.allclose(
        root(interpolate(rows[0], rows[1], 0.5)[72:76]).as_rotvec(), [0, 0, np.pi / 4]
    )
    rows[1, 72:76] = -rows[0, 72:76]
    assert np.allclose(interpolate(rows[0], rows[1], 0.5), row)
    with pytest.raises(ValueError):
        validate(np.zeros((2, 82)))


def test_sdk_duplicate_and_torn_reads():
    class Fake:
        def __init__(self, stamps):
            self.s = iter(stamps)

        def is_body_data_available(self):
            return True

        def get_body_timestamp_ns(self):
            return next(self.s)

        def get_body_joints_timestamp(self):
            return [7] * 24

        def get_body_joints_pose(self):
            return np.zeros((24, 7))

    assert read_body(Fake([2]), 2) is None
    assert read_body(Fake([3, 4]), 2) is None
    assert read_body(Fake([3, 3]), 2)[0] == 3
    assert read_body(Fake([0, 0]), 2)[0] == 7


def need_hardware_dependencies():
    pytest.importorskip("zmq")
    pytest.importorskip("pyarrow")
    if not (DATA / "data").is_dir():
        pytest.skip("Local LeRobot episodes unavailable")


def reconstructed_xr(path, count):
    """Synthetic XR packets from recorded SMPL. NOT original headset measurements."""
    import pyarrow.parquet as pq

    rows = parquet(path)[:count]
    aa = np.array(
        pq.read_table(path, columns=["teleop.smpl_pose"]).column(0).to_pylist()
    )[:count]
    parents = [
        -1,
        0,
        0,
        0,
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        8,
        9,
        9,
        9,
        12,
        13,
        14,
        16,
        17,
        18,
        19,
        20,
        21,
    ]
    z_to_y = R.from_euler("x", -np.pi / 2)
    outputs = []
    for row, local in zip(rows, aa):
        rotate = z_to_y * root(row[72:76])
        j = row[:72].reshape(24, 3)
        pos = rotate.apply(j - j[0]) + [0, 1.0, 0]
        chain = [rotate * R.from_quat([0.5] * 4)]
        for i, r in enumerate(
            R.from_rotvec(np.pad(local.reshape(21, 3), ((0, 2), (0, 0))))
        ):
            chain.append(chain[parents[i + 1]] * r)
        xyzq = (R.concatenate(chain) * R.from_euler("y", np.pi)).as_quat()
        outputs.append(np.column_stack([pos, xyzq]))
    return np.stack(outputs), rows


@pytest.mark.parametrize("task", ["skill2", "skill3"])
def test_real_teleop_fk_wrist_and_drop(task):
    need_hardware_dependencies()
    xr, rows = reconstructed_xr(episode(task), 32)
    stream = BodyStream()
    for i in (0, 12, 31):
        got = stream.convert(xr[i])
        np.testing.assert_allclose(got[:72], rows[i, :72], atol=0.001)
        np.testing.assert_allclose(got[76:], rows[i, 76:], atol=1e-5)
        assert (root(got[72:76]).inv() * root(rows[i, 72:76])).magnitude() < 1e-5
    ref = []
    for i in range(80):
        if i == 62:
            continue
        ref += stream.push(i * 10_000_000, xr[max(0, (i - 50) // 2)])
    assert len(ref) == 6
    assert ref[0][0] == 500_000_000
    assert np.all(np.diff([p[0] for p in ref]) == PERIOD_NS)
    assert np.allclose(ref[0][1][1:], ref[1][1][:-1])
    assert stream.push(790_000_000, xr[0]) == []
    with pytest.raises(ValueError, match="gap"):
        stream.push(910_000_000, xr[0])
    assert not stream.buffer and stream.calibration is None
    bad = xr[0].copy()
    bad[2, 4] = np.nan
    with pytest.raises(ValueError):
        stream.push(920_000_000, bad)


def test_policy_roundtrip_and_closed_loop(tmp_path):
    need_hardware_dependencies()
    for name in ("mujoco", "torch", "onnxruntime"):
        pytest.importorskip(name)
    from a3_smpl.pico_demo import output, replay
    from a3_smpl.pico_sim import Simulation, runtime

    sim = Simulation()
    with np.load(SHARE / "validation/samples.npz") as x:
        sample = np.column_stack([x["smpl"], x["proprio"]])[:1]
        pred = sim.policy.run(["action"], {"obs_dict": sample})[0]
        np.testing.assert_allclose(pred, x["action"][:1], atol=1.0e-4)
    frames = np.stack(list(windows(parquet(episode("skill2"))[:25])))
    path = tmp_path / "sample.npz"
    np.savez(
        path,
        windows=frames,
        reference_ns=np.arange(len(frames)) * PERIOD_NS,
        segment=np.zeros(len(frames)),
    )
    with pytest.raises(ValueError):
        output(DATA / "test.npz")
    with pytest.raises(FileExistsError):
        output(path)
    for _, w, _ in replay(path):
        sim.step(w)
    assert sim.data.time == pytest.approx(0.5) and sim.data.qpos[2] > 0.8
    assert sim.data.ncon and np.linalg.norm(sim.data.ctrl) > 0
    h = runtime.flatten_history(sim.history)
    assert h.shape == (930,)
    np.testing.assert_allclose(h[871:900], sim.action)
    sim.solver.close()


def test_live_recenter_loss_and_recovery(monkeypatch):
    need_hardware_dependencies()
    for name in ("mujoco", "torch", "onnxruntime"):
        pytest.importorskip(name)
    from a3_smpl import pico_demo

    xr, _ = reconstructed_xr(episode("skill3"), 1)

    class MockSDK:
        stamp = PERIOD_NS
        button = False

        def get_B_button(self):
            return self.button

        def is_body_data_available(self):
            return True

        def get_body_timestamp_ns(self):
            return self.stamp

        def get_body_joints_pose(self):
            return xr[0]

    sdk = MockSDK()
    capture = pico_demo.Live(sdk)
    wall = [0.0]
    monkeypatch.setattr(pico_demo.time, "monotonic", lambda: wall[0])

    def advance(n):
        frames = []
        for _ in range(n):
            wall[0] += 0.02
            sdk.stamp += PERIOD_NS
            frames.extend(capture.poll(True))
        return frames

    assert len(advance(35)) == 1
    assert len(capture.raw) == 35
    wall[0] += 0.11
    assert capture.poll(True) == []
    assert capture.drops == 1 and capture.segment == 1
    assert not capture.stream.buffer
    assert len(advance(35)) == 1
    sdk.button = True
    assert not advance(2)
    assert capture.segment == 2
    assert capture.stream.calibration is None


def test_example_closed_loop_without_user_data(monkeypatch, tmp_path):
    """The public demo needs the simulation assets and policy, no PICO or episodes."""
    from a3_smpl.pico import SONIC

    if (
        not (SONIC / "gear_sonic/data").is_dir()
        or not (SHARE / "models/model_step_032000_smpl.onnx").is_file()
    ):
        pytest.skip("Install simulation assets and the ONNX policy for this test")
    for name in ("mujoco", "torch", "onnxruntime", "zmq"):
        pytest.importorskip(name)
    from a3_smpl import pico_demo

    def no_episode(task):
        pytest.fail(f"Unexpected data lookup for {task}")

    monkeypatch.setattr(pico_demo, "episode", no_episode)
    record = tmp_path / "example.npz"
    monkeypatch.setattr(
        "sys.argv", ["pico_demo", "--example", "--headless", "--record", str(record)]
    )
    pico_demo.main()
    with np.load(record, allow_pickle=False) as z:
        assert z["action"].shape == (300, 29)
        assert np.isfinite(z["action"]).all()
        assert z["xr_pose"].shape == (0, 24, 7)
        np.testing.assert_array_equal(z["reference_ns"], np.arange(300) * PERIOD_NS)
        assert z["windows"].shape == (300, 10, 82)
        wrists = z["windows"][[50, 150, 250], 0, :72].reshape(3, 24, 3)[:, 20:22, 2]
        np.testing.assert_array_equal(wrists > 0, [[1, 0], [0, 1], [1, 1]])
        assert np.min(z["qpos"][:, 2]) > 0.8
