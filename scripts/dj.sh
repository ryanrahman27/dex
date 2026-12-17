#!/usr/bin/env bash
# Connect once, including on SSH hosts that prompt for a password.
set -eu
cd "$(dirname "$0")/.."
if [[ $# -lt 1 ]]; then
    echo 'Usage: bash scripts/dj.sh [user@]host [ssh-port [options]]' >&2
    exit 2
fi
module=taku_live.console_booth
worker=booth_worker
port_http=8791
extra=()
if [[ ${TAKU_DECKS:-0} == 1 ]];then
    module=taku_live.console_decks
    worker=performance_worker
    port_http=8793
elif [[ ${TAKU_DECKS:-0} == 2 ]];then
    module=taku_live.console_live
    worker=listening_worker
    port_http=8795
    extra=(--astra)
    if [[ ${TAKU_MANUAL:-0} == 1 ]]; then extra=(); fi
fi
target=$1
port=${2:-22}
if [[ $# -gt 2 ]]; then extra+=("${@:3}"); fi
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
    "cd /workspace/taku-live && . /workspace/taku-runtime/isaac-env.sh && test -f experiments/isaac/$worker.py && command -v ffmpeg >/dev/null"
echo "When the server is ready, open http://127.0.0.1:$port_http in your browser."
.venv/bin/python -m "$module" --vm "$target" --port-ssh "$port" --control-path "$socket" --port "$port_http" "${extra[@]}"
