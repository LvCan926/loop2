#!/usr/bin/env bash
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../.."
source validation/bootstrap-runtime.sh
exec .venv/bin/python "$here/run.py" "$@"
