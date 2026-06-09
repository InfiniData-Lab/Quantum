import tracemalloc
import gc
import os
import threading
from timeit import default_timer as timer
import opt_einsum as oe
import numpy as np
import sqlite3
from dotenv import load_dotenv
load_dotenv()

_docker_client = None

def _get_docker_client():
    global _docker_client
    if _docker_client is None:
        import docker
        _docker_client = docker.from_env()
    return _docker_client


class ContainerMemTracker:
    """Track peak working-set memory of a Docker container around a query."""

    def __init__(self, container_name: str):
        self._name = container_name
        self._peak = 0
        self._stop = threading.Event()
        self._thread = None

    @staticmethod
    def _net_usage(stats: dict) -> int:
        mem = stats.get("memory_stats", {})
        usage = mem.get("usage", 0)
        # inactive_file is reclaimable page cache; subtract for working-set
        s = mem.get("stats", {})
        inactive = s.get("inactive_file", s.get("cache", 0))
        return max(0, usage - inactive)

    def _poll(self):
        try:
            container = _get_docker_client().containers.get(self._name)
            for stat in container.stats(stream=True, decode=True):
                if self._stop.is_set():
                    break
                usage = self._net_usage(stat)
                if usage > self._peak:
                    self._peak = usage
        except Exception:
            pass

    def start(self):
        self._peak = 0
        self._stop.clear()
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()

    def stop(self) -> int:
        """Return absolute peak working-set memory in bytes observed during the query."""
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)
        return self._peak

import InfiniQuantumSim.sql_commands as sqlC
import InfiniQuantumSim.TLtensor as tlt
from InfiniQuantumSim.db_backends import (
    contraction_eval_duckdb,
    contraction_eval_sqlite,
    contraction_eval_psql,
    contraction_eval_umbra,
    contraction_eval_scidb,
    contraction_eval_tiledb
)

def connect_and_setup_db(db: str = "sqlite"):
    match db:
        case "sqlite":
            con = sqlite3.connect(":memory:")
            cur = con.cursor()
        case "psql":
            import psycopg2 as psql
            con = psql.connect(
                user=os.getenv('POSTGRES_USER', 'postgres'),
                password=os.getenv('POSTGRES_PASSWORD', 'postgres'),
                database=os.getenv('POSTGRES_DB', 'postgres'),
                host=os.getenv('POSTGRES_HOST', 'localhost'),
                port=os.getenv('POSTGRES_PORT', '5432')
            )
            con.set_isolation_level(psql.extensions.ISOLATION_LEVEL_AUTOCOMMIT)
            cur = con.cursor()
        case "umbra":
            import psycopg2 as psql
            con = psql.connect(
                user=os.getenv('UMBRA_USER', 'postgres'),
                password=os.getenv('UMBRA_PASSWORD', 'password'),
                database=os.getenv('UMBRA_DB', 'postgres'),
                host=os.getenv('UMBRA_HOST', 'localhost'),
                port=os.getenv('UMBRA_PORT', '5484')
            )
            con.set_isolation_level(psql.extensions.ISOLATION_LEVEL_AUTOCOMMIT)
            cur = con.cursor()
        case "scidb":
            import scidbpy
            con = scidbpy.connect(scidb_url=os.getenv('SCIDB_URL'), no_ops=True)
            cur = None

    return con, cur

def disconnect_db(con):
    con.close()

def change_page_size_sqlite(con, cur, size: int):
    if size < 512 or size > 65536:
        raise ValueError(f"sqlite page size has to be between 512 and 65536 bytes, not {size}!")
    if (size & (size-1) != 0):
        raise ValueError("size has to be a power of 2")
    
    cur.execute(f'PRAGMA page_size = {size};')
    cur.execute('VACUUM;')
    con.commit()

def db_time_contraction_eval(einstein, parameters, tensors, path_info, n_runs: int, skip_db: list = [], p_size = None, timeout_seconds=None):
    eqc_tensor_mems = []
    eqc_tensor_times = []
    eqc_contr_mems = []
    eqc_contr_times = []

    if "eqc" not in skip_db:
        tracemalloc.start()
        for _ in range(n_runs):
            tic = timer()
            tracemalloc.clear_traces()
            mem_tic, _ = tracemalloc.get_traced_memory()
            tensor_definitions = sqlC.var_list_to_sql(tensors)
            _, mem_toc = tracemalloc.get_traced_memory()
            toc = timer()
            eqc_tensor_mems.append(mem_toc - mem_tic)
            eqc_tensor_times.append(toc - tic)
            tracemalloc.clear_traces()

            tic = timer()
            tracemalloc.clear_traces()
            mem_tic, _ = tracemalloc.get_traced_memory()
            contraction = sqlC._einsum_notation_to_opt_sql(einstein, parameters, tensors, complex=True, path_info=path_info)
            _, mem_toc = tracemalloc.get_traced_memory()
            toc = timer()
            eqc_contr_mems.append(mem_toc - mem_tic)
            eqc_contr_times.append(toc - tic)
            tracemalloc.clear_traces()

            query = tensor_definitions + ")" + contraction.replace("WITH", ",")

        tracemalloc.stop()

    result = {"sqlite": {}, "psql": {}, "ducksql": {}, "umbra": {}, "scidb": {}, "tiledb": {}, "eqc": {"tensor": {"memory": eqc_tensor_mems, "time": eqc_tensor_times}, "contraction": {"memory": eqc_contr_mems, "time": eqc_contr_times}}}
    if "sqlite" not in skip_db:
        ## one-shot SQLite performance
        con = sqlite3.connect(':memory:', check_same_thread=False)
        cur = con.cursor()

        if p_size is not None:
            change_page_size_sqlite(con, cur, size=p_size)

        sqlite_mems = []
        sqlite_times = []

        # Initial test run to check if query completes
        contr_result = contraction_eval_sqlite(query, con, cur, timeout=timeout_seconds)

        if contr_result is None:
            # Timeout occurred on first run
            con.close()
            result["sqlite"] = {"runs": 0, "time": None, "memory": None, "non-zero": None, "timeout": True}
        else:
            tracemalloc.start()
            timeout_count = 0

            for run_idx in range(n_runs):
                tic = timer()
                mem_tic, _ = tracemalloc.get_traced_memory()

                contr_result = contraction_eval_sqlite(query, con, cur, timeout=timeout_seconds)

                if contr_result is None:
                    # Timeout on this run
                    timeout_count += 1
                    if timeout_count >= 3:  # Skip after 3 consecutive timeouts
                        break
                    continue

                _, mem_toc = tracemalloc.get_traced_memory()
                toc = timer()
                sqlite_mems.append(mem_toc - mem_tic)
                sqlite_times.append(toc - tic)
                tracemalloc.clear_traces()

            tracemalloc.stop()
            con.commit()
            con.close()

            if sqlite_times:
                result["sqlite"] = {
                    "runs": len(sqlite_times),
                    "time": sqlite_times,
                    "memory": sqlite_mems,
                    "non-zero": len(contr_result),
                    "timeout": timeout_count > 0
                }
            else:
                result["sqlite"] = {"runs": 0, "time": None, "memory": None, "non-zero": None, "timeout": True}
            
            gc.collect()
    else:
        result['sqlite'] = {"time": None, "memory": None, "iterations": None}

    if "psql" not in skip_db:
        ## one-shot PostgreSQL performance
        con, cur = connect_and_setup_db("psql")

        psql_mems = []
        psql_times = []
        
        # Initial test run to check if query completes
        contr_result = contraction_eval_psql(query, cur, con, timeout=timeout_seconds)
        
        if contr_result is None:
            # Timeout occurred on first run
            cur.close()
            con.close()
            result["psql"] = {"runs": 0, "time": None, "memory": None, "non-zero": None, "timeout": True}
        else:
            psql_tracker = ContainerMemTracker(os.getenv('PSQL_CONTAINER', 'postgres'))
            timeout_count = 0

            for run_idx in range(n_runs):
                psql_tracker.start()
                tic = timer()

                contr_result = contraction_eval_psql(query, cur, con, timeout=timeout_seconds)

                toc = timer()
                mem_peak = psql_tracker.stop()

                if contr_result is None:
                    # Timeout on this run
                    timeout_count += 1
                    if timeout_count >= 3:  # Skip after 3 consecutive timeouts
                        break
                    continue

                psql_mems.append(mem_peak)
                psql_times.append(toc - tic)

            cur.close()
            con.close()

            if psql_times:
                result["psql"] = {
                    "runs": len(psql_times), 
                    "time": psql_times, 
                    "memory": psql_mems, 
                    "non-zero": len(contr_result),
                    "timeout": timeout_count > 0
                }
            else:
                result["psql"] = {"runs": 0, "time": None, "memory": None, "non-zero": None, "timeout": True}
            
            gc.collect()
    else:
        result["psql"] = {"time": None, "memory": None, "non-zero": None}

    if "ducksql" not in skip_db:
        duck_mems = []
        duck_times = []

        # Initial test run to check if query completes
        contr_result = contraction_eval_duckdb(query, timeout=timeout_seconds)

        if contr_result is None:
            # Timeout occurred on first run
            result["ducksql"] = {"runs": 0, "time": None, "memory": None, "non-zero": None, "timeout": True}
        else:
            tracemalloc.start()
            timeout_count = 0

            for run_idx in range(n_runs):
                tic = timer()
                mem_tic, _ = tracemalloc.get_traced_memory()

                contr_result = contraction_eval_duckdb(query, timeout=timeout_seconds)

                if contr_result is None:
                    # Timeout on this run
                    timeout_count += 1
                    if timeout_count >= 3:  # Skip after 3 consecutive timeouts
                        break
                    continue

                _, mem_toc = tracemalloc.get_traced_memory()
                toc = timer()
                duck_mems.append(mem_toc - mem_tic)
                duck_times.append(toc - tic)
                tracemalloc.clear_traces()

            tracemalloc.stop()

            if duck_times:
                result["ducksql"] = {
                    "runs": len(duck_times),
                    "time": duck_times,
                    "memory": duck_mems,
                    "non-zero": len(contr_result),
                    "timeout": timeout_count > 0
                }
            else:
                result["ducksql"] = {"runs": 0, "time": None, "memory": None, "non-zero": None, "timeout": True}

            gc.collect()
    else:
        result["ducksql"] = {"time": None, "memory": None, "non-zero": None}

    if "umbra" not in skip_db:
        ## one-shot Umbra performance
        con, cur = connect_and_setup_db("umbra")

        umbra_mems = []
        umbra_times = []

        # Initial test run to check if query completes
        contr_result = contraction_eval_umbra(query, cur, con, timeout=timeout_seconds)

        if contr_result is None:
            # Timeout occurred on first run
            cur.close()
            con.close()
            result["umbra"] = {"runs": 0, "time": None, "memory": None, "non-zero": None, "timeout": True}
        else:
            umbra_tracker = ContainerMemTracker(os.getenv('UMBRA_CONTAINER', 'umbra'))
            timeout_count = 0

            for run_idx in range(n_runs):
                umbra_tracker.start()
                tic = timer()

                contr_result = contraction_eval_umbra(query, cur, con, timeout=timeout_seconds)

                toc = timer()
                mem_peak = umbra_tracker.stop()

                if contr_result is None:
                    # Timeout on this run
                    timeout_count += 1
                    if timeout_count >= 3:  # Skip after 3 consecutive timeouts
                        break
                    continue

                umbra_mems.append(mem_peak)
                umbra_times.append(toc - tic)

            cur.close()
            con.close()

            if umbra_times:
                result["umbra"] = {
                    "runs": len(umbra_times),
                    "time": umbra_times,
                    "memory": umbra_mems,
                    "non-zero": len(contr_result),
                    "timeout": timeout_count > 0
                }
            else:
                result["umbra"] = {"runs": 0, "time": None, "memory": None, "non-zero": None, "timeout": True}

            gc.collect()
    else:
        result["umbra"] = {"time": None, "memory": None, "non-zero": None}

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

        con, _ = connect_and_setup_db("scidb")

        # Initial test run to check if query completes
        contr_result = contraction_eval_scidb(einstein, parameters, tensors, path_info, con, timeout=timeout_seconds)

        if contr_result is None:
            result["scidb"] = {"runs": 0, "time": None, "memory": None, "non-zero": None, "timeout": True}
        else:
            scidb_tracker = ContainerMemTracker(os.getenv('SCIDB_CONTAINER', 'scidb'))
            timeout_count = 0

            for _ in range(n_runs):
                scidb_tracker.start()
                tic = timer()

                contr_result = contraction_eval_scidb(einstein, parameters, tensors, path_info, con, timeout=timeout_seconds)

                toc = timer()
                mem_peak = scidb_tracker.stop()

                if contr_result is None:
                    timeout_count += 1
                    if timeout_count >= 3:
                        break
                    continue

                scidb_mems.append(mem_peak)
                scidb_times.append(toc - tic)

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


def np_time_contraction_eval(einstein, parameters, tensors, path, circuit, n_runs, skip_method = []):
    evidence = [tensors[name] for name in parameters]

    if 'np-one-shot' not in skip_method:
        one_shot_mems = []
        one_shot_times = []
        # one-shot benchmark
        tracemalloc.start()
        for _ in range(n_runs):
            tic = timer()
            mem_tic, _ = tracemalloc.get_traced_memory()
            result = oe.contract(einstein, *evidence, optimize=path)
            _, mem_toc = tracemalloc.get_traced_memory()
            one_shot_mems.append(mem_toc - mem_tic)
            toc = timer()
            one_shot_times.append(toc - tic)
            tracemalloc.clear_traces()

        tracemalloc.stop()
        os_dict = {"runs": n_runs, "time": one_shot_times, "memory": one_shot_mems, "iterations": [1 / one_shot_time for one_shot_time in one_shot_times], "non-zero": np.count_nonzero(result)}

        del mem_tic, mem_toc, tic, toc, one_shot_mems, one_shot_times
        gc.collect()
    else:
        os_dict = {'time' : None, 'memory': None, 'iterations': None, "non-zero": None}

    if 'np-mps' not in skip_method:
        # MPS approach with sequential gate application
        mps_times = []
        mps_mems = []
        tracemalloc.start()
        for _ in range(n_runs):
            tracemalloc.clear_traces()
            mps_nonzero = 0
            mps_n_entries = 0
            sub_tic = timer()
            mem_tic, _ = tracemalloc.get_traced_memory()
            mps = tlt.MPS(circuit.num_qubits, contr_method="np")
            for gate in circuit.gates:
                mps.apply_gate(gate, max_bond_dim=10)
            _, mem_toc = tracemalloc.get_traced_memory()
            sub_toc = timer()
            mps_times.append(sub_toc - sub_tic)
            mps_mems.append(mem_toc - mem_tic)
            for tensor in mps.tensors:
                mps_nonzero += np.count_nonzero(tensor)
                mps_n_entries += tensor.size
            mps.__del__()
            del sub_tic, sub_toc, mem_toc, mem_tic
        tracemalloc.stop()
        mps_dict = {"runs": n_runs, "time": mps_times, "memory": mps_mems, "iterations": [1 / mps_time for mps_time in mps_times], "non-zero": mps_nonzero, "n_elem": mps_n_entries}
        del mps_mems, mps_times
    else:
        mps_dict = {'time' : None, 'memory': None, 'iterations': None, "non-zero": None, "n_elem": None}
    

    return {"one-shot": os_dict, "mps": mps_dict}