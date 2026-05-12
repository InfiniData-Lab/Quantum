import os, sys, json, datetime

import numpy as np
import InfiniQuantumSim.TLtensor as tlt


def qpy_to_quantum_circuit(qpy_path):
    from qiskit import qpy
    from qiskit.quantum_info import Operator

    with open(qpy_path, "rb") as f:
        qiskit_circ = qpy.load(f)[0]

    qc = tlt.QuantumCircuit(num_qubits=qiskit_circ.num_qubits)

    for instruction in qiskit_circ.data:
        op = instruction.operation
        qubits = [qiskit_circ.find_bit(q).index for q in instruction.qubits]
        matrix = np.array(Operator(op).data)
        # Encode params in name so parametric gates (e.g. cp) get unique tensor entries
        gate_name = op.name if not op.params else op.name + "_" + "_".join(f"{p:.6g}".replace(".", "p").replace("-", "n") for p in op.params)

        if len(qubits) == 1:
            qc.add_gate(tlt.Gate(qubits, matrix, gate_name))
        elif len(qubits) == 2:
            # Qiskit is little-endian (qubit[0] = LSB); internal tensors are big-endian.
            # Reshape to (2,2,2,2) as [q1_out,q0_out,q1_in,q0_in] then transpose to
            # [q0_out,q1_out,q0_in,q1_in] for the internal einsum convention.
            tensor = matrix.reshape(2, 2, 2, 2).transpose(1, 0, 3, 2)
            qc.add_gate(tlt.Gate(qubits, tensor, gate_name, two_qubit_gate=True))
        else:
            raise ValueError(f"Gates acting on {len(qubits)} qubits are not supported")

    return qc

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


def save_results_to_json(results, fname = None):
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
        json.dump(results, file)


def simulation_benchmark(n_runs, circuit_n_qubits, circuits, mem_limit_bytes=2**34, time_limit_seconds=2**4, mem_db_only=False, timeout_seconds=15):
    results = {}
    skip_db = []

    if mem_db_only:
         skip_db = ["psql", "ducksql", "umbra", "tiledb"]

    for cname, circuit in circuits.items():
        oom = skip_db
        results[cname] = {}
        progress = 0
        l_qbits = max(len(circuit_n_qubits[cname]) - 1, 1)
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

            sys.stdout.write("[%-20s] %d%%" % ('='*int((20/l_qbits)*progress), progress*(100/l_qbits)))
            sys.stdout.flush()
            progress += 1

        print("\n" + cname + " done!")
    
    return results



if __name__ == "__main__":

    mem_db_only = False
    if len(sys.argv) > 1:
        if sys.argv[1] in ["sqlite", "test"]:
             mem_db_only = True
             
    
    n_runs = 2

    if len(sys.argv) > 1 and sys.argv[1] != "test":
        circuit_n_qubits, circuits = init_simulation_params()
        timeout_seconds = 15
    else:
        jsonl_path = "/home/bruno/rp/InferQ/data/ooc/circuits_qft_3_26.jsonl"
        with open(jsonl_path) as f:
            entries = [json.loads(line) for line in f]
        qcs = {e["hash"]: qpy_to_quantum_circuit(e["qpy_path"]) for e in entries}
        circuit_n_qubits = {h: [qc.num_qubits] for h, qc in qcs.items()}
        circuits = {h: (lambda c: lambda _: c.to_dict())(qc) for h, qc in qcs.items()}
        timeout_seconds = 180

    results = simulation_benchmark(n_runs, circuit_n_qubits, circuits, mem_db_only=mem_db_only, timeout_seconds=timeout_seconds)
    save_results_to_json(results)