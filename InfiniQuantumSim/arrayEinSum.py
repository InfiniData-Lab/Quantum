import tracemalloc
import gc
from timeit import default_timer as timer
import numpy as np
import os

from InfiniQuantumSim.db_backends import contraction_eval_tiledb, contraction_eval_scidb


def connect_and_setup_db(db: str = "scidb"):
    match db:
        case "scidb":
            import scidbpy
            con = scidbpy.connect(scidb_url=os.getenv('SCIDB_URL'), no_ops=True)
            cur = None

    return con, cur

def array_time_contraction_eval(einstein, parameters, tensors, path_info, n_runs: int, skip_db: list = [], timeout_seconds=None):
    result = {"tiledb": {}, "scidb": {}}

    if "tiledb" not in skip_db:
        tiledb_mems = []
        tiledb_times = []

        contr_result = contraction_eval_tiledb(einstein, parameters, tensors, path_info, timeout=timeout_seconds)

        if contr_result is None:
            result["tiledb"] = {"runs": 0, "time": None, "memory": None, "non-zero": None, "timeout": True}
        else:
            tracemalloc.start()
            timeout_count = 0

            for _ in range(n_runs):
                tic = timer()
                mem_tic, _ = tracemalloc.get_traced_memory()

                contr_result = contraction_eval_tiledb(einstein, parameters, tensors, path_info, timeout=timeout_seconds)

                if contr_result is None:
                    timeout_count += 1
                    if timeout_count >= 3:
                        break
                    continue

                _, mem_toc = tracemalloc.get_traced_memory()
                toc = timer()
                tiledb_mems.append(mem_toc - mem_tic)
                tiledb_times.append(toc - tic)
                tracemalloc.clear_traces()

            tracemalloc.stop()

            if tiledb_times:
                result["tiledb"] = {
                    "runs": len(tiledb_times),
                    "time": tiledb_times,
                    "memory": tiledb_mems,
                    "non-zero": int(np.count_nonzero(contr_result)),
                    "timeout": timeout_count > 0,
                }
            else:
                result["tiledb"] = {"runs": 0, "time": None, "memory": None, "non-zero": None, "timeout": True}

            gc.collect()
    else:
        result["tiledb"] = {"time": None, "memory": None, "iterations": None}

    if "scidb" not in skip_db:
        scidb_mems = []
        scidb_times = []

        con, _ = connect_and_setup_db()

        # Initial test run to check if query completes
        contr_result = contraction_eval_scidb(einstein, parameters, tensors, path_info, con, timeout=timeout_seconds)

        if contr_result is None:
            result["scidb"] = {"runs": 0, "time": None, "memory": None, "non-zero": None, "timeout": True}
        else:
            tracemalloc.start()
            timeout_count = 0

            for _ in range(n_runs):
                tic = timer()
                mem_tic, _ = tracemalloc.get_traced_memory()

                contr_result = contraction_eval_scidb(einstein, parameters, tensors, path_info, con, timeout=timeout_seconds)

                if contr_result is None:
                    timeout_count += 1
                    if timeout_count >= 3:
                        break
                    continue

                _, mem_toc = tracemalloc.get_traced_memory()
                toc = timer()
                scidb_mems.append(mem_toc - mem_tic)
                scidb_times.append(toc - tic)
                tracemalloc.clear_traces()

            tracemalloc.stop()

            if scidb_times:
                result["scidb"] = {
                    "runs": len(scidb_times),
                    "time": scidb_times,
                    "memory": scidb_mems,
                    "non-zero": int(np.count_nonzero(contr_result)),
                    "timeout": timeout_count > 0,
                }
            else:
                result["scidb"] = {"runs": 0, "time": None, "memory": None, "non-zero": None, "timeout": True}

            gc.collect()
    else:
        result["scidb"] = {"time": None, "memory": None, "iterations": None}

    return result
