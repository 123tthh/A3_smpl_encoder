"""Sample host headroom and GPU use until this experiment's launcher exits."""

import csv
import subprocess
import sys
import time
from pathlib import Path

folder = Path(sys.argv[1]) / "monitor"
pid = int((folder / "launcher.pid").read_text())
proc = Path(f"/proc/{pid}/stat")
start = proc.read_text().split()[21]
cg = Path("/sys/fs/cgroup/memory")
with (folder / "resources.csv").open("x", buffering=1) as f:
    writer = csv.writer(f)
    writer.writerow(
        ["unix", "available_gib", "cgroup_free_gib", "failcnt", "gpu_mib", "busy_pct"]
    )
    while proc.exists() and proc.read_text().split()[21] == start:
        try:
            mem = int(
                Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]
            )
            free = int((cg / "memory.limit_in_bytes").read_text()) - int(
                (cg / "memory.usage_in_bytes").read_text()
            )
            fail = int((cg / "memory.failcnt").read_text())
            raw = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.used,utilization.gpu",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=8,
            )
            used, busy = zip(
                *(line.split(", ") for line in raw.splitlines()), strict=True
            )
            writer.writerow(
                [
                    round(time.time(), 2),
                    round(mem / 2**20, 2),
                    round(free / 2**30, 2),
                    fail,
                    " ".join(used),
                    " ".join(busy),
                ]
            )
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            print(time.time(), exc, flush=True)
        time.sleep(5)
