#!/usr/bin/env bash
# Ubuntu 24.04 x86-64, per-user installation. No sudo or system service.
set -euo pipefail
base="$HOME/.local/share/a3-pico"
py="${A3_PYTHON:-$(command -v python3)}"
if [[ ! -x "$py" ]]; then py=python3; fi
mkdir -p "$base"
work="$(mktemp -d "$base/setup.XXXXXX")"
trap 'rm -rf -- "$work"' EXIT
if [[ ! -e "$base/sdk" ]]; then
    "$py" -m pip install --only-binary=:all: --no-deps --target "$work/sdk" xrobotoolkit-sdk==1.1.0 pyzmq==27.3.0
    mv "$work/sdk" "$base/sdk"
fi
PYTHONPATH="$base/sdk" "$py" -c 'import zmq, xrobotoolkit_sdk as x; print(x.get_body_joints_pose.__doc__)'
if [[ -x /opt/apps/roboticsservice/RoboticsServiceProcess || -x "$base/pc-service/RoboticsServiceProcess" ]]; then
    echo 'Found XRoboToolkit PC Service'
    exit 0
fi
if [[ "$(uname -m)" != x86_64 ]] || ! grep -q '^VERSION_ID="24.04"' /etc/os-release; then
    echo 'Install the PC Service for your platform from XR-Robotics.' >&2
    exit 1
fi
url="https://github.com/XR-Robotics/XRoboToolkit-PC-Service/releases/download/v1.0.0/XRoboToolkit_PC_Service_1.0.0_ubuntu_24.04_amd64.deb"
curl -fL --retry 2 "$url" -o "$work/service.deb"
echo "bce661f0be0b8a246ceecb2e5f1675a81c26b834648dc7fdf23f8c0bfe2a5d19  $work/service.deb" | sha256sum -c -
dpkg-deb -x "$work/service.deb" "$work/unpacked"
dir="$work/unpacked/opt/apps/roboticsservice"
sed -i 's/LiveAutoShareOn=true/LiveAutoShareOn=false/g' "$dir/setting.ini"
mv -T "$dir" "$base/pc-service"
