#!/bin/sh
set -eu
base=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
export DMS_ORT_THREADS="${DMS_ORT_THREADS:-2}"
export DMS_ORT_SPIN="${DMS_ORT_SPIN:-0}"
exec python3 "$base/run-pi.py" "$@"
