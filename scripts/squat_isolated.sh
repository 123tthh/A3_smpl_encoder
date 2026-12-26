#!/usr/bin/env bash
# Run from the project root. Keep diagnostics outside the experiment.
set -eo pipefail
run=$(realpath "${1:?run directory}")
base=$(realpath "${2:?scratch directory}")
step=${3:?step}
branch=${4:-smpl}
export A3_LOCAL_CACHE="/dev/shm/$USER-a3-squat-diag-1522"
source scripts/env.sh
set -u
export OMNI_KIT_ACCEPT_EULA=YES PRIVACY_CONSENT=Y A3_TRACE_ONLY=1 EVAL_SEED=0 CUDA_VISIBLE_DEVICES=0
export E="$base/${branch}_${step}" PYTHONPATH="$base/scripts:$PYTHONPATH"
mkdir "$E"
for b in robot smpl; do ln -s "$run/squat_eval/$b" "$E/$b"; done
cp "$run/source/config.yaml" "$E/config.yaml"
cp "$base/scripts/squat_eval_trace.py" "$base/scripts/squat_mechanics.py" "$E/"
python - "$run" "$step" <<'PY'
import os,sys,shutil
from pathlib import Path
from squat_watch import room
run=Path(sys.argv[1])
step=int(sys.argv[2])
if not room(run): raise RuntimeError("insufficient margin for independent evaluation")
dst=Path(os.environ["E"])/f"model_step_{step:06d}.pt"
src=run/"last.pt"
if step==3300: src=run/"squat_eval/first_003300.pt"
if step==3200: src=run/"source/step_003200.pt"
shutil.copyfile(src,dst)
print("frozen snapshot",dst,flush=True)
PY
sed -e 's/squat_eval_trace.SquatTrace/squat_mechanics.MechanicsTrace/' \
    -e '/^(e\/"eval_isolated.py").write_text(s)/i s=s.replace("    global_step = state.global_step\\n", "    global_step = state.global_step\\n    assert global_step == int(ckpt_num)\\n    print(\x27verified_step\x27,global_step,flush=True)\\n")' \
    "$base/scripts/squat_eval_launch.sh" > "$E/launch.sh"
grep -q verified_step "$E/launch.sh"
bash "$E/launch.sh" "$branch" replay "$step"
test -s "$E/replay/mechanics.npz"
