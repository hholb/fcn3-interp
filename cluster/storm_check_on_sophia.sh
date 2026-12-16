#!/usr/bin/env bash
# Run the storm check's GPU work on Sophia: forecasts, then single steps, one job after
# another, stopping at the first that fails. Whatever is already stored on Eagle is skipped,
# so this can be run again after an interruption.
#
#   ALCF_PROJECT=<project> cluster/storm_check_on_sophia.sh
set -euo pipefail

: "${ALCF_PROJECT:?Set ALCF_PROJECT to the allocation to charge}"
export GROUNDHOG_NO_BOOTSTRAP=1

# The endpoint gives a GPU back about three minutes after its job's work ends. A job submitted
# sooner would run inside the old one and be cut off by what is left of its time limit.
SECONDS_FOR_THE_GPU_TO_BE_RETURNED=600

on_sophia() {
    echo "== $(date -u +%H:%M) UTC: $*"
    hog run cluster_app.py "$@"
}

on_sophia sophia_storms -- --cases cases/tropical.json
sleep "$SECONDS_FOR_THE_GPU_TO_BE_RETURNED"
on_sophia sophia_storms -- --cases cases/winter.json
sleep "$SECONDS_FOR_THE_GPU_TO_BE_RETURNED"
on_sophia sophia_steps -- --cases cases/tropical.json
sleep "$SECONDS_FOR_THE_GPU_TO_BE_RETURNED"
on_sophia sophia_steps -- --cases cases/winter.json
echo "== $(date -u +%H:%M) UTC: done"
