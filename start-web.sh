#!/bin/sh
set -eu
base=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
if [ ! -x "$base/build_pi_release/pipeline/person_pipeline_app" ]; then
    echo 'Run sh build.sh first.' >&2
    exit 1
fi
if [ ! -f "$base/validation-inputs/cabin-full-225.mkv" ]; then
    echo 'Run python3 prepare-input.py first.' >&2
    exit 1
fi
export DMS_WEB_HOST="${DMS_WEB_HOST:-127.0.0.1}"
exec python3 "$base/live-web/serve.py"
