#!/usr/bin/env bash
# Called by mlos-bench when scidb_server_params change (cost:1 group).
# Env vars are exported by mlos-bench via shell_env_params.
#
# Set SCIDB_CONTAINER to the container name or ID (e.g. the value from
# "docker ps"). If unset, server-side knobs are skipped silently and only
# query-level knobs (flat_chunk_factor / dim_chunk_factor) take effect.
#
# Example:
#   export SCIDB_CONTAINER=$(docker ps -qf "ancestor=rvernica/scidb:19.11")
set -euo pipefail

SCIDB_CONTAINER="${SCIDB_CONTAINER:-}"
SCIDB_CONFIG="${SCIDB_CONFIG:-/opt/scidb/19.11/etc/config.ini}"

mem_array_threshold_mb="${mem_array_threshold_mb:-1024}"
merge_sort_nstreams="${merge_sort_nstreams:-8}"
execution_threads="${execution_threads:-4}"

if [[ -z "$SCIDB_CONTAINER" ]]; then
    SCIDB_CONTAINER=$(docker ps -qf "ancestor=rvernica/scidb:19.11" 2>/dev/null | head -1)
fi
if [[ -z "$SCIDB_CONTAINER" ]]; then
    echo "No SciDB container found — skipping server config" >&2
    exit 0
fi

docker exec "$SCIDB_CONTAINER" bash -c "
    sed -i 's/^mem-array-threshold=.*/mem-array-threshold=${mem_array_threshold_mb}/' '${SCIDB_CONFIG}'
    sed -i 's/^merge-sort-nstreams=.*/merge-sort-nstreams=${merge_sort_nstreams}/'     '${SCIDB_CONFIG}'
    sed -i 's/^execution-threads=.*/execution-threads=${execution_threads}/'           '${SCIDB_CONFIG}'
"

docker restart "$SCIDB_CONTAINER"

# Wait for Shim to be reachable before handing control back to mlos-bench.
echo "Waiting for SciDB to come back up..."
for i in $(seq 1 30); do
    if curl -sf "http://localhost:8080/version" > /dev/null 2>&1; then
        echo "SciDB ready (${i}s)"
        exit 0
    fi
    sleep 2
done
echo "SciDB did not respond after 60s" >&2
exit 1
