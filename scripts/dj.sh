#!/usr/bin/env bash
# Connect once, including on SSH hosts that prompt for a password.
set -eu
cd "$(dirname "$0")/.."
if [[ $# -lt 1 || $# -gt 2 ]]; then
    echo 'Usage: bash scripts/dj.sh [user@]host [ssh-port]' >&2
    exit 2
fi
target=$1
port=${2:-22}
[[ $target =~ ^([a-zA-Z0-9_][a-zA-Z0-9_.-]*@)?[a-zA-Z0-9][a-zA-Z0-9_.-]*$ && $port =~ ^[0-9]+$ ]] || exit 2
dir=$(mktemp -d)
socket=$dir/session
disconnect() {
    if [[ -S $socket ]]; then ssh -S "$socket" -p "$port" -O exit "$target" || true; fi
    rmdir "$dir" || true
}
trap disconnect EXIT
ssh -S "$socket" -p "$port" -MNf -o ControlPersist=30m -o ServerAliveInterval=30 "$target"
ssh -S "$socket" -p "$port" -o BatchMode=yes "$target" \
    'cd /workspace/taku-live && . /workspace/taku-runtime/isaac-env.sh && test -f experiments/isaac/booth_worker.py && command -v ffmpeg >/dev/null'
echo 'After entering the API key, open http://127.0.0.1:8791 in your browser.'
.venv/bin/python -m taku_live.console_booth --vm "$target" --port-ssh "$port" --control-path "$socket" --port 8791
