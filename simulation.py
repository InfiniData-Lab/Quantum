import sys
import warnings

# 1. Force silence all future warnings matching this pattern
warnings.filterwarnings(
    "ignore", 
    category=FutureWarning, 
    message=".*In the future `np.object` will be defined.*"
)

import os, sys, json, datetime

import InfiniQuantumSim.TLtensor as tlt

def _build_iqs_query(qc) -> tuple[str, int, int]:
    """Transpile to IQS-supported basis, build the IQS circuit, emit SQL.

    Returns (query, num_qubits, num_gates). Query generation itself is expensive
    (opt_einsum path finding) but is NOT counted in the timed runs.
    """
    from qiskit import transpile
    from InfiniQuantumSim.TLtensor import QuantumCircuit as IQSQuantumCircuit, Gate as IQSGate
    from InfiniQuantumSim.utils import INDICES

    transpiled = transpile(qc, basis_gates=["u", "cx", "id", "rz", "sx", "x"], optimization_level=3)
    num_qubits = transpiled.num_qubits
    estimated = num_qubits + 3 * len(transpiled.data)
    if estimated >= len(INDICES):
        # raise RuntimeError(f"circuit exceeds IQS index budget: {estimated} >= {len(INDICES)}")
        raise Exception(f"circuit exceeds IQS index budget: {estimated} >= {len(INDICES)}")
    iqs = IQSQuantumCircuit(num_qubits=num_qubits)
    for instr in transpiled.data:
        op = instr.operation
        if op.name in ("barrier", "measure"):
            continue
        qubits = [transpiled.find_bit(q).index for q in instr.qubits]
        mat = op.to_matrix()
        if len(qubits) == 1:
            tensor = mat
        elif len(qubits) == 2:
            tensor = mat.reshape(2, 2, 2, 2)
        else:
            raise RuntimeError(f"unsupported {op.name} on {len(qubits)} qubits")
        gate_name = f"{op.name}_{id(op)}" if op.params else op.name
        iqs.add_gate(IQSGate(qubits, tensor, name=gate_name, two_qubit_gate=(len(qubits) == 2)))

    # return iqs.to_query(complex=True), num_qubits, len(iqs.gates)

    return iqs


def qpy_to_quantum_circuit(qpy_path):
    from qiskit import qpy

    with open(qpy_path, "rb") as f:
        qc = qpy.load(f)[0]

    # iqs = tlt.QuantumCircuit(num_qubits=qc.num_qubits)
    # for instr in qc.data:
    #     op = instr.operation
    #     if op.name in ("barrier", "measure"):
    #         continue
    #     qubits = [qc.find_bit(q).index for q in instr.qubits]
    #     mat = op.to_matrix()
    #     if len(qubits) == 1:
    #         tensor = mat
    #     elif len(qubits) == 2:
    #         tensor = mat.reshape(2, 2, 2, 2)
    #     else:
    #         raise RuntimeError(f"unsupported {op.name} on {len(qubits)} qubits")
    #     gate_name = f"{op.name}_{id(op)}" if op.params else op.name
    #     iqs.add_gate(tlt.Gate(qubits, tensor, name=gate_name, two_qubit_gate=(len(qubits) == 2)))
    iqs = _build_iqs_query(qc)
    return iqs

def init_simulation_params():
    circuit_n_qubits = {
        'W': range(5,35),
        'QFT': range(5,25),
        'GHZ': range(5,35),
        'QPE': range(5,19)
    } 

    circuits = {
        'GHZ': tlt.generate_ghz_circuit, 
        'W': tlt.generate_w_circuit,
        'QFT': tlt.generate_qft_circuit,
        'QPE': tlt.generate_qpe_circuit,
    }

    return circuit_n_qubits, circuits


def init_test_params():
    circuit_n_qubits = {
        'QFT': range(5, 10)
    } 

    circuits = {
        'QFT': tlt.generate_qft_circuit
    }

    return circuit_n_qubits, circuits


# def save_results_to_json(results, fname = None):
#     if fname is None:
#         fname = datetime.datetime.now().strftime("results/%m%d%y")

#     if fname[-5:] == ".json":
#          fname = fname[:-5]

#     if os.path.exists(fname + ".json"):
#         i = 1
#         while os.path.exists(fname + f"_{i}" + ".json"):
#             i += 1

#         fname += f"_{i}"

#     fname += ".json"
#     with open(fname, "w") as file:
#         json.dump(results, file)


import json
import numpy as np
import datetime
import os

def json_converter(obj):
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")


def save_results_to_json(results, fname=None):
    if fname is None:
        fname = datetime.datetime.now().strftime("results/%m%d%y")

    if fname[-5:] == ".json":
        fname = fname[:-5]

    if os.path.exists(fname + ".json"):
        i = 1
        while os.path.exists(fname + f"_{i}" + ".json"):
            i += 1

        fname += f"_{i}"

    fname += ".json"

    with open(fname, "w") as file:
        json.dump(results, file, default=json_converter, indent=2)

from tqdm import tqdm

def simulation_benchmark(n_runs, circuit_n_qubits, circuits, mem_limit_bytes=2**34, time_limit_seconds=1800, mem_db_only=False, timeout_seconds=15):
    results = {}
    skip_db = []

    if mem_db_only:
        #  skip_db = ["psql", "ducksql", "umbra", "tiledb", "sqlite", "np-one-shot", "np-mps", "eqc"]
        # skip_db = ["tiledb"]
        skip_db = ["ducksql", "umbra", "scidb", "tiledb", "np-one-shot", "np-mps", "eqc"]
        
    for cname, circuit in tqdm(circuits.items()):
        oom = skip_db
        results[cname] = {}
        for n_qubits in circuit_n_qubits[cname]:
            sys.stdout.write('\r')
            circuit_dict = circuit(n_qubits)
            qc = tlt.QuantumCircuit(circuit_dict=circuit_dict)

            results[cname][n_qubits] = qc.benchmark_ciruit_performance(n_runs, oom = oom,timeout_seconds=timeout_seconds)
            for method in results[cname][n_qubits].keys():
                if method in oom or method == "eqc":
                        continue
                method_result = results[cname][n_qubits][method]
                mem_data = method_result.get("memory")
                tim_data = method_result.get("time")
                if mem_data is None or tim_data is None:
                        reason = "timeout" if method_result.get("timeout") else "error/skip"
                        continue
                mem_avg = sum(mem_data)/n_runs
                tim_avg = sum(tim_data)/n_runs
                if "sql" in method:
                        mem_avg += sum(results[cname][n_qubits]["eqc"]["tensor"]["memory"])/n_runs
                        tim_avg += sum(results[cname][n_qubits]["eqc"]["tensor"]["time"])/n_runs
                        mem_avg += sum(results[cname][n_qubits]["eqc"]["contraction"]["memory"])/n_runs
                        tim_avg += sum(results[cname][n_qubits]["eqc"]["contraction"]["time"])/n_runs

                if  mem_avg >= mem_limit_bytes:
                        print(f'{method} kicked out due to memory limitations!\n')
                        oom.append(method)
                elif tim_avg >= time_limit_seconds:
                        print(f'{method} kicked out due to time limitations!\n')
                        oom.append(method)
                        
        print(cname + " done!")
    
    return results


if __name__ == "__main__":

    mem_db_only = False
    if len(sys.argv) > 1:
        if sys.argv[1] in ["sqlite", "test"]:
             mem_db_only = True
             
    
    n_runs = 10

    if len(sys.argv) > 1 and sys.argv[1] != "test":
        circuit_n_qubits, circuits = init_simulation_params()
        timeout_seconds = 15
    else:
        # jsonl_path = "test.jsonl"
        # jsonl_path = "/home/bruno/rp/InferQ/data/ooc/circuits_qft_3_26.jsonl"
        # jsonl_path = "circuits_small_scidb.jsonl"
        # jsonl_path = "final_scidb.jsonl"
        jsonl_path = "large_sparse.jsonl"
        with open(jsonl_path) as f:
            entries = [json.loads(line) for line in f]
        
        # qcs = {e["hash"]: qpy_to_quantum_circuit(e["qpy_path"]) for e in entries}
        qcs = {}
        count = 0
        for e in entries:
            try:
                qcs[e["hash"]] = qpy_to_quantum_circuit(e["qpy_path"])
            except Exception as ex:
                count += 1
                print(f"Skipping entry {e['hash']}: {ex}")
        print(f"Success IQS : {len(entries) - count}")
        circuit_n_qubits = {h: [qc.num_qubits] for h, qc in qcs.items()}
        circuits = {h: (lambda c: lambda _: c.to_dict())(qc) for h, qc in qcs.items()}
        timeout_seconds = 1800

    results = simulation_benchmark(n_runs, circuit_n_qubits, circuits, mem_db_only=mem_db_only, timeout_seconds=timeout_seconds)
    save_results_to_json(results)