"""Launch PICO -> SMPL -> ONNX -> 089 MuJoCo, or replay the same policy inputs."""

import argparse
import contextlib
import io
import json
import subprocess
import time
from contextlib import ExitStack, closing
from pathlib import Path

import mujoco as mj
import numpy as np

from . import pico_session
from .pico import DATA, DT, MAX_GAP, episode, parquet, validate, windows
from .pico_live import PERIOD_NS, BodyStream, read_body
from .pico_sim import Simulation
from .pico_view import follow, labels, offset, skeleton


def output(path):
    p = path.expanduser().resolve()
    if p.is_relative_to(DATA.resolve()):
        raise ValueError("The source data tree is read-only")
    if p.exists():
        raise FileExistsError("Refusing to overwrite an existing output")
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def reference_frames(rows):
    for i, w in enumerate(windows(rows)):
        yield i * PERIOD_NS, w, 0


def replay(path):
    if path.suffix == ".parquet":
        yield from reference_frames(parquet(path))
    else:
        with np.load(path, allow_pickle=False) as z:
            refs, stamps, segments = z["windows"], z["reference_ns"], z["segment"]
        if refs.shape != (len(stamps), 10, 82) or stamps.shape != segments.shape:
            raise ValueError("Bad reference recording")
        validate(refs.reshape(-1, 82))
        yield from zip(stamps, refs, segments, strict=True)


class Live:
    def __init__(self, sdk):
        self.sdk = sdk
        self.stream = BodyStream()
        self.segment = 0
        self.raw = []
        self.last_stamp = self.received = None
        self.drops = 0
        self.status = self.stream.status
        self.button = False
        self.body_count = 0

    def reset(self, reason):
        print(f"PICO | {reason} | reset, stand still")
        self.segment += 1
        self.received = None
        self.stream.reset()
        self.status = reason

    def poll(self, record):
        now = time.monotonic()
        held = self.sdk.get_B_button()
        if held and not self.button:
            self.reset("B - recalibrate")
        self.button = held
        if self.received is not None and now - self.received > MAX_GAP:
            self.drops += 1
            self.reset("No fresh body for 100 ms")
        result = read_body(self.sdk, self.last_stamp)
        if result is None:
            return []
        self.body_count += 1
        self.last_stamp, pose = result
        self.received = now
        if record and pose.shape == (24, 7):
            self.raw.append((self.last_stamp, time.monotonic_ns(), pose))
        try:
            frames = self.stream.push(self.last_stamp, pose)
        except ValueError as exc:
            self.drops += 1
            self.reset(str(exc))
            return []
        self.status = self.stream.status
        return [(t, w, self.segment) for t, w in frames]


def camera(cam, solo):
    cam.lookat[:] = (0, 0, 0.91)
    cam.distance, cam.azimuth, cam.elevation = 3.1, 132, -10
    if not solo:
        cam.lookat[:2] = -offset(cam) * 0.5


class Video:
    """Offline MuJoCo renderer. Never use video encoding in the live loop."""

    def __init__(self, sim, path, solo):
        self.solo = solo
        width, height = 960, 640
        m = sim.model
        m.vis.global_.offwidth = width
        m.vis.global_.offheight = height
        m.vis.quality.shadowsize = 2048
        self.cam = mj.MjvCamera()
        camera(self.cam, solo)
        self.opt = mj.MjvOption()
        self.opt.geomgroup[3:] = 0
        self.renderer = mj.Renderer(m, height, width)
        self.pipe = subprocess.Popen(
            [
                "ffmpeg",
                "-nostdin",
                "-loglevel",
                "error",
                "-n",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{width}x{height}",
                "-r",
                "50",
                "-i",
                "-",
                "-an",
                "-vf",
                labels(solo),
                "-c:v",
                "libx264",
                "-threads",
                "4",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(path),
            ],
            stdin=subprocess.PIPE,
        )

    def draw(self, d, row):
        follow(self.cam, d, self.solo)
        self.renderer.update_scene(d, camera=self.cam, scene_option=self.opt)
        if not self.solo:
            skeleton(self.renderer.scene, self.cam, d, row)
        self.pipe.stdin.write(self.renderer.render().tobytes())

    def close(self):
        self.renderer.close()
        self.pipe.stdin.close()
        if self.pipe.wait() != 0:
            raise RuntimeError("ffmpeg failed")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Use scripts/pico_demo.sh --analyze TAKE.npz [--plot FILE.png] to compare recorded poses.",
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--live", action="store_true", help="Read local XRoboToolkit SDK"
    )
    source.add_argument(
        "--input", type=Path, help="LeRobot parquet or saved reference NPZ"
    )
    source.add_argument(
        "--example", action="store_true", help="Run six seconds of synthetic arm raises"
    )
    source.add_argument("--task", choices=["toy", "basket"], default="basket")
    parser.add_argument(
        "--record",
        type=Path,
        help="Save policy windows and simulated trajectory to a new NPZ",
    )
    parser.add_argument(
        "--video", type=Path, help="Write a new MP4 during offline replay"
    )
    parser.add_argument(
        "--solo", action="store_true", help="Hide the reference skeleton"
    )
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--frames", type=int, help="Maximum number of policy frames")
    parser.add_argument(
        "--timeout", type=float, help="Live wall-clock limit in seconds"
    )
    parser.add_argument("--summary", type=Path, help="Write JSON measurements")
    args = parser.parse_args()
    if args.live and args.video:
        parser.error(
            "Use --record then --input RECORD --video FILE for offline rendering"
        )
    if args.video:
        args.headless = True
    if args.frames is not None and args.frames <= 0:
        parser.error("--frames must be positive")
    targets = set()
    for key in ("record", "summary", "video"):
        path = getattr(args, key)
        if path is not None:
            path = output(path)
            if path in targets:
                parser.error("Output filenames must differ")
            targets.add(path)
            setattr(args, key, path)
    if args.live:
        with pico_session.receiver(), pico_session.quiet_native_sdk():
            run(args)
    else:
        run(args)


def run(args):
    live = viewer = video = None
    if args.live:
        source_name = "XRoboToolkit"
    elif args.example:
        source_name = "Synthetic arm raises"
    else:
        path = (
            args.input.expanduser()
            if args.input
            else episode("skill2" if args.task == "toy" else "skill3")
        )
        source_name = "Parquet" if path.suffix == ".parquet" else "NPZ"
    print(f"A3 Ultra 089 | ONNX 32000 CPU | {source_name}")
    sim = Simulation()
    m, d = sim.model, sim.data
    m.vis.headlight.ambient[:] = (0.29, 0.32, 0.36)
    m.vis.headlight.diffuse[:] = (0.47, 0.48, 0.50)
    m.mat_texrepeat[2] = [2.5, 2.5]
    m.mat_reflectance[2] = 0.1
    m.geom_rgba[(m.geom_group == 2) & (m.geom_rgba[:, 0] < 0.2), :3] = (
        0.14,
        0.16,
        0.20,
    )
    costs, heights, positions, contacts, records = [], [], [], [], []
    interrupted = False
    with ExitStack() as stack:
        stack.callback(sim.solver.close)
        if args.video:
            video = stack.enter_context(closing(Video(sim, args.video, args.solo)))
        if not args.headless:
            from mujoco import viewer as mj_viewer

            viewer = stack.enter_context(
                mj_viewer.launch_passive(m, d, show_left_ui=False, show_right_ui=False)
            )
            camera(viewer.cam, args.solo)
            viewer.opt.geomgroup[3:] = 0
            viewer.sync()
        if args.live:
            try:
                import xrobotoolkit_sdk as sdk
            except ImportError:
                raise SystemExit(
                    "Install the PICO SDK with ./scripts/install_pico.sh"
                ) from None

            with contextlib.redirect_stdout(io.StringIO()):
                live = Live(sdk)
            sdk.init()
            stack.callback(sdk.close)
            print(
                "Select Full Body + Send. Stand still for calibration. B to recenter."
            )
        elif args.example:
            from .pico_example import example_rows

            # The upstream FK helper prints its absolute asset path on initialization.
            with contextlib.redirect_stdout(io.StringIO()):
                iterator = reference_frames(example_rows())
        else:
            iterator = stack.enter_context(closing(replay(path)))
        start = deadline = time.monotonic()
        next_report = next_draw = 0
        shown = None
        segment = 0
        try:
            while viewer is None or viewer.is_running():
                now = time.monotonic()
                if live:
                    if args.timeout and now - start >= args.timeout:
                        break
                    frames = live.poll(args.record)
                    if segment != live.segment:
                        sim.reset()
                        segment = live.segment
                        shown = None
                    status = live.status
                else:
                    frame = next(iterator, None)
                    if frame is None:
                        break
                    frames = [frame]
                    status = (
                        "EXAMPLE" if args.example else "REPLAY"
                    ) + "  |  ONNX 32000  |  50 Hz"
                for stamp, window, part in frames:
                    if part != segment:
                        sim.reset()
                        segment = part
                    begin = time.perf_counter()
                    try:
                        sim.step(window)
                    except RuntimeError as exc:
                        if not live:
                            raise
                        live.reset(str(exc))
                        break
                    costs.append((time.perf_counter() - begin) * 1e3)
                    heights.append(float(d.qpos[2]))
                    contacts.append(
                        bool(
                            np.any(
                                np.isin(d.contact.geom, sim.soles)
                                & (d.contact.geom[:, ::-1] == 0)
                            )
                        )
                    )
                    positions.append(d.qpos[:2].copy())
                    if args.record:
                        records.append(
                            (stamp, window, part, sim.action.copy(), d.qpos.copy())
                        )
                    shown = window[0]
                    if video:
                        video.draw(d, shown)
                    if args.frames and len(costs) >= args.frames:
                        break
                if viewer and (frames or now >= next_draw):
                    with viewer.lock():
                        follow(viewer.cam, d, args.solo)
                        if not args.solo:
                            viewer.user_scn.ngeom = 0
                            skeleton(viewer.user_scn, viewer.cam, d, shown)
                    viewer.set_texts(
                        (
                            None,
                            None,
                            "A3 ULTRA    /    " + status,
                            f"{len(costs)} frames   |   pelvis {d.qpos[2]:.2f} m",
                        )
                    )
                    viewer.sync()
                    next_draw = now + 0.05
                if args.frames and len(costs) >= args.frames:
                    break
                if live:
                    if now >= next_report:
                        pico_session.publish(
                            live.status, live.body_count, len(costs), live.drops
                        )
                        print(
                            f"{status} | body {live.body_count} | frames {len(costs)} | gaps/errors {live.drops}"
                        )
                        next_report = now + 2
                    if not frames:
                        time.sleep(0.001)
                elif viewer:
                    deadline = max(deadline + DT, time.monotonic() - 0.05)
                    time.sleep(max(0, deadline - time.monotonic()))
        except KeyboardInterrupt:
            interrupted = True
        finally:
            if args.record and records:
                stamps, refs, segments, actions, qpos = map(np.asarray, zip(*records))
                raw = live.raw if live else []
                with args.record.open("xb") as file:
                    np.savez_compressed(
                        file,
                        source=source_name,
                        windows=refs,
                        reference_ns=stamps,
                        segment=segments,
                        action=actions,
                        qpos=qpos,
                        step_ms=costs,
                        xr_ns=np.array([p[0] for p in raw], np.int64),
                        receive_ns=np.array([p[1] for p in raw], np.int64),
                        xr_pose=np.array([p[2] for p in raw]).reshape(-1, 24, 7),
                    )
                print("Saved reference recording")
    if not costs:
        raise SystemExit(
            "No policy frames. Check PC Service, Full Body, Send and calibration."
            if live
            else "No replay frames"
        )
    summary = {
        "source": source_name,
        "frames": len(costs),
        "sim_s": round(len(costs) * DT, 3),
        "step_p95_ms": round(float(np.percentile(costs, 95)), 3),
        "step_max_ms": round(max(costs), 3),
        "over_20ms": sum(x > 20 for x in costs),
        "pelvis_z_m": [round(min(heights), 4), round(max(heights), 4)],
        "xy_span_m": np.ptp(positions, axis=0).round(4).tolist(),
        "foot_ground_frames": sum(contacts),
        "live_errors": live.drops if live else None,
        "xr_frames": live.body_count if live else None,
        "interrupted": interrupted,
    }
    print(json.dumps(summary, ensure_ascii=False))
    if args.summary:
        with args.summary.open("x") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
