#!/usr/bin/env python3
"""
Benchmark runner called by mlos-bench for each trial.
Reads tunable values from env vars, runs the SciDB benchmark,
writes {"score": <mean_wall_clock_s>} to mlos_bench/results/output.json.
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[2]))

import numpy as np
import InfiniQuantumSim.db_backends.scidb_backend as scidb_backend
from simulation import qpy_to_quantum_circuit, simulation_benchmark

RESULTS_FILE = Path("mlos_bench/results/output.json")
JSONL_PATH   = Path("/home/bruno/Desktop/rp/InferQ/data/ooc/circuits_mlos_scidb.jsonl")


def load_circuits():
    with open(JSONL_PATH) as f:
        entries = [json.loads(line) for line in f]
    qcs = {e["hash"]: qpy_to_quantum_circuit(e["qpy_path"]) for e in entries}
    circuit_n_qubits = {h: [qc.num_qubits] for h, qc in qcs.items()}
    circuits = {h: (lambda c: lambda _: c.to_dict())(qc) for h, qc in qcs.items()}
    return circuit_n_qubits, circuits


def main():
    scidb_backend._FLAT_CHUNK_FACTOR = float(os.environ.get("flat_chunk_factor", "1.0"))
    scidb_backend._DIM_CHUNK_FACTOR  = float(os.environ.get("dim_chunk_factor",  "1.0"))

    try:
        circuit_n_qubits, circuits = load_circuits()
        results = simulation_benchmark(
            n_runs=10,
            circuit_n_qubits=circuit_n_qubits,
            circuits=circuits,
            mem_db_only=True,
            timeout_seconds=1800,
        )
    except Exception as exc:
        print(f"Benchmark error: {exc}", file=sys.stderr)
        sys.exit(1)

    times = []
    for cdata in results.values():
        for mdata in cdata.values():
            t = mdata.get("scidb", {}).get("time")
            if t:
                times.extend(t)

    score = float(np.mean(times)) if times else float("inf")

    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_FILE, "w") as f:
        json.dump({"score": score}, f)

    print(f"score={score:.4f}")


if __name__ == "__main__":
    main()
