#!/usr/bin/env bash
# Run SciDB autotuning with all configs pre-wired.
# Usage:
#   ./mlos_bench/run.sh                     # query knobs only
#   SCIDB_CONTAINER=<id> ./mlos_bench/run.sh  # + server knobs
set -euo pipefail

cd "$(dirname "$0")/.."
export MLOS_PROJECT_ROOT="$PWD"

if [[ -z "${SCIDB_CONTAINER:-}" ]]; then
    SCIDB_CONTAINER=$(docker ps -qf "ancestor=rvernica/scidb:19.11" 2>/dev/null | head -1)
    if [[ -n "$SCIDB_CONTAINER" ]]; then
        echo "Auto-detected SCIDB_CONTAINER=$SCIDB_CONTAINER"
        export SCIDB_CONTAINER
    fi
fi

python3 mlos_bench/scripts/run_mlos.py --config mlos_bench/cli.jsonc "$@"
