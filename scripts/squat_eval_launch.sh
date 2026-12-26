#!/usr/bin/env bash
# E is a new, isolated diagnostic directory containing the trusted checkpoint copy.
set -eo pipefail
: "${E:?}" "${A3:?}" "${A3_KIT_ROOT:?}"
branch=${1:?}
label=${2:?}
step=${3:-3200}
checkpoint=$(printf '%s/model_step_%06d.pt' "$E" "$step")
test -f "$checkpoint"
test ! -e "$E/$label"
cd "$A3"
python - <<'PY'
from pathlib import Path
import os
e=Path(os.environ["E"])
s=Path("gear_sonic/eval_agent_trl.py").read_text()
s=s.replace("sys.path.insert(0, _repo_root)", "sys.path.insert(0, _repo_root)\nsys.path.insert(0, _script_dir)")
s=s.replace('config_path="config"', 'config_path="'+str(Path("gear_sonic/config").resolve())+'"')
s=s.replace('"/tmp/isaaclab_app_launcher.lock"', 'os.path.join(os.environ["TMPDIR"], "isaaclab_eval.lock")')
s=s.replace('        with filelock.FileLock(_lock_path):','''        args_cli.kit_args += " --portable-root " + os.environ["A3_KIT_ROOT"]
        exts = Path.home() / ".local/share/ov/data/exts/v2"
        if exts.is_dir():
            args_cli.kit_args += " --ext-folder " + str(exts)
        with filelock.FileLock(_lock_path):''')
(e/"eval_isolated.py").write_text(s)
PY
python -u "$E/eval_isolated.py" "+checkpoint=$checkpoint" +headless=True \
  "hydra.run.dir=$E/logs_$label" ++eval_callbacks=im_eval ++run_eval_loop=False \
  "++use_encoder=$branch" ++num_envs=32 "++seed=${EVAL_SEED:-0}" "++eval_output_dir=$E/$label" \
  +manager_env/terminations=tracking/eval \
  "++manager_env.terminations.ee_body_pos.params.body_names=[left_ankle_roll_Link,right_ankle_roll_Link,left_wrist_yaw_Link,right_wrist_yaw_Link]" \
  "++manager_env.commands.motion.motion_lib_cfg.motion_file=[$E/robot]" \
  "++manager_env.commands.motion.motion_lib_cfg.smpl_motion_file=$E/smpl" \
  ++manager_env.commands.motion.motion_lib_cfg.multi_thread=False \
  ++callbacks.im_eval._target_=squat_eval_trace.SquatTrace ++callbacks.im_eval.empty_cache_freq=200
