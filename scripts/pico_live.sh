#!/usr/bin/env bash
# Only supervise a new PC service when a local one isn't listening already.
set -eu
cd "$(dirname "$0")/.."
service_dir="${XRT_SERVICE_DIR:-/opt/apps/roboticsservice}"
if [[ ! -x "$service_dir/RoboticsServiceProcess" ]]; then
    service_dir="$HOME/.local/share/a3-pico/pc-service"
fi
listening() { ss -H -ltn 'sport = :60061' | grep -q .; }
if ! listening; then
    if [[ ! -x "$service_dir/RoboticsServiceProcess" ]]; then
        echo 'XRoboToolkit PC Service not found. See docs/pico.md.' >&2
        exit 1
    fi
    mkdir -p "$HOME/.cache/a3-pico"
    log="$HOME/.cache/a3-pico/service.log"
    (
        cd "$service_dir"
        export LD_LIBRARY_PATH="$PWD:$PWD/lib:$PWD/SDK/x64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        export QT_PLUGIN_PATH="$PWD/plugins"
        export QT_QML_PATH="$PWD/qml"
        exec ./RoboticsServiceProcess
    ) >"$log" 2>&1 &
    child=$!
    finish_service() {
        if kill -0 "$child" 2>/dev/null; then
            kill -TERM "$child" 2>/dev/null || true
            wait "$child" || true
        fi
    }
    trap finish_service EXIT
    for ((i=0; i<100; i++)); do
        if listening; then break; fi
        if ! kill -0 "$child" 2>/dev/null; then break; fi
        sleep .1
    done
    if ! listening; then
        echo "PC Service failed, check $log" >&2
        exit 1
    fi
fi
echo 'Select this PC in XRoboToolkit, Full Body, Send. Local IPv4 addresses:'
ip -4 -brief address show scope global
scripts/pico_demo.sh --live "$@"
