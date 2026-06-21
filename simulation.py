import os, sys, json, datetime

import InfiniQuantumSim.TLtensor as tlt


def qpy_to_quantum_circuit(qpy_path):
    from qiskit import qpy

    with open(qpy_path, "rb") as f:
        qc = qpy.load(f)[0]

    iqs = tlt.QuantumCircuit(num_qubits=qc.num_qubits)
    for instr in qc.data:
        op = instr.operation
        if op.name in ("barrier", "measure"):
            continue
        qubits = [qc.find_bit(q).index for q in instr.qubits]
        mat = op.to_matrix()
        if len(qubits) == 1:
            tensor = mat
        elif len(qubits) == 2:
            tensor = mat.reshape(2, 2, 2, 2)
        else:
            raise RuntimeError(f"unsupported {op.name} on {len(qubits)} qubits")
        gate_name = f"{op.name}_{id(op)}" if op.params else op.name
        iqs.add_gate(tlt.Gate(qubits, tensor, name=gate_name, two_qubit_gate=(len(qubits) == 2)))

    return iqs

def init_simulation_params():
    circuit_n_qubits = {
        # 'W': range(5,35),
        # 'QFT': range(3,40),
        'GHZ': range(3,41),
        # 'QPE': range(5,19)
    } 

    circuits = {
        'GHZ': tlt.generate_ghz_circuit, 
        # 'W': tlt.generate_w_circuit,
        # 'QFT': tlt.generate_qft_circuit,
        # 'QPE': tlt.generate_qpe_circuit,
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

    return fname


def simulation_benchmark(n_runs, circuit_n_qubits, circuits, mem_limit_bytes=2**34, time_limit_seconds=1800, mem_db_only=False, timeout_seconds=15, output_fname=None, return_state=False):
    results = {}
    skip_db = []

    if mem_db_only:
         skip_db = ["ducksql", "psql", "scidb", "umbra", "tiledb", "np-one-shot", "np-mps", "eqc"]

    for cname, circuit in circuits.items():
        oom = skip_db
        results[cname] = {}
        for n_qubits in circuit_n_qubits[cname]:
            sys.stdout.write('\r')
            circuit_dict = circuit(n_qubits)
            qc = tlt.QuantumCircuit(circuit_dict=circuit_dict)

            results[cname][n_qubits] = qc.benchmark_ciruit_performance(n_runs, oom = oom,timeout_seconds=timeout_seconds, return_state=return_state)
            for method in results[cname][n_qubits].keys():
                if method in oom:
                        continue
                method_result = results[cname][n_qubits][method]
                if isinstance(method_result, dict) and method_result.get("oom"):
                        print(f'{method} kicked out because the database ran out of memory!\n')
                        oom.append(method)
                        continue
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

            print(cname + " " + str(n_qubits) + " done!")

            if output_fname is not None:
                with open(output_fname, "w") as file:
                    json.dump(results, file)


    return results



if __name__ == "__main__":

    mem_db_only = False
    if len(sys.argv) > 1:
        if sys.argv[1] in ["sqlite", "test"]:
             mem_db_only = True
             
    
    n_runs = 5

    if len(sys.argv) > 1 and sys.argv[1] != "test":
        circuit_n_qubits, circuits = init_simulation_params()
        timeout_seconds = 1800
    else:
        # jsonl_path = "/home/bruno/Desktop/rp/InferQ/data/ooc/qft.jsonl"
        # with open(jsonl_path) as f:
        #     entries = [json.loads(line) for line in f]
        # qcs = {e["hash"]: qpy_to_quantum_circuit(e["qpy_path"]) for e in entries}
        # circuit_n_qubits = {h: [qc.num_qubits] for h, qc in qcs.items()}
        # circuits = {h: (lambda c: lambda _: c.to_dict())(qc) for h, qc in qcs.items()}
        circuit_n_qubits, circuits = init_simulation_params()
        timeout_seconds = 1800

    output_fname = save_results_to_json({})
    simulation_benchmark(n_runs, circuit_n_qubits, circuits, mem_db_only=mem_db_only, timeout_seconds=timeout_seconds, output_fname=output_fname)