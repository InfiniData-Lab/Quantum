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

import subprocess
import json as _json


def _resolve_cgroup_dir(container_name: str) -> str:
    """Resolve the cgroup v2 directory for a running Docker container."""
    out = subprocess.check_output(
        ["docker", "inspect", container_name],
        stderr=subprocess.DEVNULL,
    ).decode()
    info = _json.loads(out)[0]
    cid = info["Id"]
    pid = info["State"]["Pid"]

    for c in (
        f"/sys/fs/cgroup/system.slice/docker-{cid}.scope",
        f"/sys/fs/cgroup/docker/{cid}",
    ):
        if os.path.isfile(os.path.join(c, "memory.current")):
            return c

    with open(f"/proc/{pid}/cgroup") as f:
        for line in f:
            parts = line.strip().split(":", 2)
            if len(parts) == 3:
                full = f"/sys/fs/cgroup{parts[2]}"
                if os.path.isfile(os.path.join(full, "memory.current")):
                    return full
    raise RuntimeError(f"could not resolve cgroup for container {container_name!r}")


class ContainerMemTracker:
    """Track peak working-set memory of a Docker container by polling cgroup v2.

    Reads ``memory.current`` minus ``inactive_file`` (the "working set" definition
    that ``docker stats`` reports), polling at a millisecond cadence from a
    background thread. This bypasses the Docker daemon's ~1 Hz stats throttle, so
    even sub-second queries get usable samples.
    """

    DEFAULT_POLL_INTERVAL = 0.002

    def __init__(self, container_name: str, poll_interval: float = DEFAULT_POLL_INTERVAL):
        self._name = container_name
        self._poll_interval = poll_interval
        self._peak = 0
        self._stop = threading.Event()
        self._thread = None
        cgdir = _resolve_cgroup_dir(container_name)
        self._cur_path = os.path.join(cgdir, "memory.current")
        self._stat_path = os.path.join(cgdir, "memory.stat")

    def _read_working_set(self) -> int:
        with open(self._cur_path) as f:
            usage = int(f.read().strip())
        inactive = 0
        with open(self._stat_path) as f:
            for line in f:
                if line.startswith("inactive_file "):
                    inactive = int(line.split()[1])
                    break
        return max(0, usage - inactive)

    def _poll(self):
        interval = self._poll_interval
        while not self._stop.is_set():
            ws = self._read_working_set()
            if ws > self._peak:
                self._peak = ws
            self._stop.wait(interval)

    def start(self):
        self._peak = self._read_working_set()
        self._stop.clear()
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()

    def stop(self) -> int:
        """Return absolute peak working-set memory in bytes observed during the query."""
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)
        ws = self._read_working_set()
        if ws > self._peak:
            self._peak = ws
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

_OOM = object()  # sentinel: the database ran out of memory executing the query


def _rows_to_state(rows):
    # SQL backends (sqlite/psql/umbra) return rows of (coord0, ..., re, im) as
    # tuples. Convert to a JSON-serialisable sparse list [[c0, ..., re, im], ...]
    # so the full amplitudes can be compared against a reference in a notebook.
    if rows is None:
        return None
    return [list(row) for row in rows]


def _scidb_dict_to_state(state):
    # SciDB returns a sparse {coords_tuple: complex} dict. Flatten to the same
    # [[c0, ..., re, im], ...] layout as the SQL backends.
    if state is None:
        return None
    return [[*coords, val.real, val.imag] for coords, val in state.items()]


def _eval_or_oom(eval_fn, *args, **kwargs):
    # The contraction itself can exhaust the server's memory budget (Umbra
    # raises ProgramLimitExceeded "unable to allocate memory", SQLite an
    # OperationalError "out of memory"). Record that as a per-backend result
    # instead of letting it kill the whole benchmark sweep.
    try:
        return eval_fn(*args, **kwargs)
    except Exception as e:
        msg = str(e).lower()
        if "unable to allocate memory" in msg or "out of memory" in msg:
            return _OOM
        raise


def db_time_contraction_eval(einstein, parameters, tensors, path_info, n_runs: int, skip_db: list = [], p_size = None, timeout_seconds=None, return_state=False):
    # return_state=True attaches the full set of non-zero amplitudes (a sparse
    # [[coord0, ..., re, im], ...] list) under result[backend]["state"] for each
    # backend, on top of the usual timing/memory/non-zero stats. Intended for
    # fidelity checks at small qubit counts; leave False for benchmark sweeps
    # where shipping the dense state back would dominate cost.
    eqc_tensor_mems = []
    eqc_tensor_times = []
    eqc_contr_mems = []
    eqc_contr_times = []

    tensor_definitions = sqlC.var_list_to_sql(tensors)
    # order_by=False: results are only counted, never read back, so sorting
    # the dense output server-side is pure overhead (and a major memory
    # consumer at high qubit counts).
    contraction = sqlC._einsum_notation_to_opt_sql(einstein, parameters, tensors, complex=True, path_info=path_info, order_by=False)
    query = tensor_definitions + ")" + contraction.replace("WITH", ",")

    if "eqc" not in skip_db:
        tracemalloc.start()
        for _ in range(n_runs):
            tic = timer()
            tracemalloc.clear_traces()
            mem_tic, _ = tracemalloc.get_traced_memory()
            sqlC.var_list_to_sql(tensors)
            _, mem_toc = tracemalloc.get_traced_memory()
            toc = timer()
            eqc_tensor_mems.append(mem_toc - mem_tic)
            eqc_tensor_times.append(toc - tic)
            tracemalloc.clear_traces()

            tic = timer()
            tracemalloc.clear_traces()
            mem_tic, _ = tracemalloc.get_traced_memory()
            sqlC._einsum_notation_to_opt_sql(einstein, parameters, tensors, complex=True, path_info=path_info, order_by=False)
            _, mem_toc = tracemalloc.get_traced_memory()
            toc = timer()
            eqc_contr_mems.append(mem_toc - mem_tic)
            eqc_contr_times.append(toc - tic)
            tracemalloc.clear_traces()

        tracemalloc.stop()

    result = {"sqlite": {}, "psql": {}, "ducksql": {}, "umbra": {}, "scidb": {}, "tiledb": {}, "eqc": {"tensor": {"memory": eqc_tensor_mems, "time": eqc_tensor_times}, "contraction": {"memory": eqc_contr_mems, "time": eqc_contr_times}}}
    if "sqlite" not in skip_db:
        ## one-shot SQLite performance
        # In-memory DB so SQLite runs entirely in-process; memory is traced
        # with tracemalloc like the other in-process backends.
        con = sqlite3.connect(":memory:", check_same_thread=False)
        cur = con.cursor()

        if p_size is not None:
            change_page_size_sqlite(con, cur, size=p_size)

        sqlite_mems = []
        sqlite_times = []

        # Initial test run to check if query completes
        contr_result = _eval_or_oom(contraction_eval_sqlite, query, con, cur, timeout=timeout_seconds, count_only=True)

        if contr_result is None or contr_result is _OOM:
            # Timeout or DB out-of-memory on first run
            con.close()
            result["sqlite"] = {"runs": 0, "time": None, "memory": None, "non-zero": None, "timeout": contr_result is None, "oom": contr_result is _OOM}
        else:
            tracemalloc.start()
            timeout_count = 0

            for run_idx in range(n_runs):
                tic = timer()
                mem_tic, _ = tracemalloc.get_traced_memory()

                contr_result = _eval_or_oom(contraction_eval_sqlite, query, con, cur, timeout=timeout_seconds, count_only=True)

                if contr_result is _OOM:
                    break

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

            sqlite_state = None
            if return_state and contr_result is not _OOM:
                sqlite_state = _rows_to_state(
                    contraction_eval_sqlite(query, con, cur, timeout=timeout_seconds, count_only=False)
                )

            con.commit()
            con.close()

            if sqlite_times:
                result["sqlite"] = {
                    "runs": len(sqlite_times),
                    "time": sqlite_times,
                    "memory": sqlite_mems,
                    "non-zero": None if contr_result is _OOM else contr_result,
                    "timeout": timeout_count > 0,
                    "oom": contr_result is _OOM,
                    "state": sqlite_state
                }
            else:
                result["sqlite"] = {"runs": 0, "time": None, "memory": None, "non-zero": None, "timeout": timeout_count > 0, "oom": contr_result is _OOM, "state": sqlite_state}

            del contr_result
            gc.collect()
    else:
        result['sqlite'] = {"time": None, "memory": None, "iterations": None}

    if "psql" not in skip_db:
        ## one-shot PostgreSQL performance
        con, cur = connect_and_setup_db("psql")

        psql_mems = []
        psql_times = []
        
        # Initial test run to check if query completes
        contr_result = _eval_or_oom(contraction_eval_psql, query, cur, con, timeout=timeout_seconds, count_only=True)

        if contr_result is None or contr_result is _OOM:
            # Timeout or DB out-of-memory on first run
            cur.close()
            con.close()
            result["psql"] = {"runs": 0, "time": None, "memory": None, "non-zero": None, "timeout": contr_result is None, "oom": contr_result is _OOM}
        else:
            psql_tracker = ContainerMemTracker(os.getenv('PSQL_CONTAINER', 'postgres'))
            timeout_count = 0

            for run_idx in range(n_runs):
                psql_tracker.start()
                tic = timer()

                contr_result = _eval_or_oom(contraction_eval_psql, query, cur, con, timeout=timeout_seconds, count_only=True)

                toc = timer()
                mem_peak = psql_tracker.stop()

                if contr_result is _OOM:
                    break

                if contr_result is None:
                    # Timeout on this run
                    timeout_count += 1
                    if timeout_count >= 3:  # Skip after 3 consecutive timeouts
                        break
                    continue

                psql_mems.append(mem_peak)
                psql_times.append(toc - tic)

            psql_state = None
            if return_state and contr_result is not _OOM:
                psql_state = _rows_to_state(
                    contraction_eval_psql(query, cur, con, timeout=timeout_seconds, count_only=False)
                )

            cur.close()
            con.close()

            if psql_times:
                result["psql"] = {
                    "runs": len(psql_times),
                    "time": psql_times,
                    "memory": psql_mems,
                    "non-zero": None if contr_result is _OOM else contr_result,
                    "timeout": timeout_count > 0,
                    "oom": contr_result is _OOM,
                    "state": psql_state
                }
            else:
                result["psql"] = {"runs": 0, "time": None, "memory": None, "non-zero": None, "timeout": timeout_count > 0, "oom": contr_result is _OOM, "state": psql_state}

            del contr_result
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

            del contr_result
            gc.collect()
    else:
        result["ducksql"] = {"time": None, "memory": None, "non-zero": None}

    if "umbra" not in skip_db:
        ## one-shot Umbra performance
        con, cur = connect_and_setup_db("umbra")

        umbra_mems = []
        umbra_times = []

        # Initial test run to check if query completes
        contr_result = _eval_or_oom(contraction_eval_umbra, query, cur, con, timeout=timeout_seconds, count_only=True)

        if contr_result is None or contr_result is _OOM:
            # Timeout or DB out-of-memory on first run
            cur.close()
            con.close()
            result["umbra"] = {"runs": 0, "time": None, "memory": None, "non-zero": None, "timeout": contr_result is None, "oom": contr_result is _OOM}
        else:
            umbra_tracker = ContainerMemTracker(os.getenv('UMBRA_CONTAINER', 'umbra'))
            timeout_count = 0

            for run_idx in range(n_runs):
                umbra_tracker.start()
                tic = timer()

                contr_result = _eval_or_oom(contraction_eval_umbra, query, cur, con, timeout=timeout_seconds, count_only=True)

                toc = timer()
                mem_peak = umbra_tracker.stop()

                if contr_result is _OOM:
                    break

                if contr_result is None:
                    # Timeout on this run
                    timeout_count += 1
                    if timeout_count >= 3:  # Skip after 3 consecutive timeouts
                        break
                    continue

                umbra_mems.append(mem_peak)
                umbra_times.append(toc - tic)

            umbra_state = None
            if return_state and contr_result is not _OOM:
                umbra_state = _rows_to_state(
                    contraction_eval_umbra(query, cur, con, timeout=timeout_seconds, count_only=False)
                )

            cur.close()
            con.close()

            if umbra_times:
                result["umbra"] = {
                    "runs": len(umbra_times),
                    "time": umbra_times,
                    "memory": umbra_mems,
                    "non-zero": None if contr_result is _OOM else contr_result,
                    "timeout": timeout_count > 0,
                    "oom": contr_result is _OOM,
                    "state": umbra_state
                }
            else:
                result["umbra"] = {"runs": 0, "time": None, "memory": None, "non-zero": None, "timeout": timeout_count > 0, "oom": contr_result is _OOM, "state": umbra_state}

            del contr_result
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

            del contr_result
            gc.collect()
    else:
        result["tiledb"] = {"time": None, "memory": None, "iterations": None}

    if "scidb" not in skip_db:
        scidb_mems = []
        scidb_times = []

        con, _ = connect_and_setup_db("scidb")

        # Initial test run to check if query completes
        contr_result = _eval_or_oom(contraction_eval_scidb, einstein, parameters, tensors, path_info, con, timeout=timeout_seconds, count_only=True)

        if contr_result is None or contr_result is _OOM:
            result["scidb"] = {"runs": 0, "time": None, "memory": None, "non-zero": None, "timeout": contr_result is None, "oom": contr_result is _OOM}
        else:
            scidb_tracker = ContainerMemTracker(os.getenv('SCIDB_CONTAINER', 'scidb'))
            timeout_count = 0

            for _ in range(n_runs):
                scidb_tracker.start()
                tic = timer()

                contr_result = _eval_or_oom(contraction_eval_scidb, einstein, parameters, tensors, path_info, con, timeout=timeout_seconds, count_only=True)

                toc = timer()
                mem_peak = scidb_tracker.stop()

                if contr_result is _OOM:
                    break

                if contr_result is None:
                    timeout_count += 1
                    if timeout_count >= 3:
                        break
                    continue

                scidb_mems.append(mem_peak)
                scidb_times.append(toc - tic)

            scidb_state = None
            if return_state and contr_result is not _OOM:
                scidb_state = _scidb_dict_to_state(
                    contraction_eval_scidb(einstein, parameters, tensors, path_info, con, timeout=timeout_seconds, count_only=False)
                )

            if scidb_times:
                result["scidb"] = {
                    "runs": len(scidb_times),
                    "time": scidb_times,
                    "memory": scidb_mems,
                    "non-zero": None if contr_result is _OOM else contr_result,
                    "timeout": timeout_count > 0,
                    "oom": contr_result is _OOM,
                    "state": scidb_state
                }
            else:
                result["scidb"] = {"runs": 0, "time": None, "memory": None, "non-zero": None, "timeout": timeout_count > 0, "oom": contr_result is _OOM, "state": scidb_state}

            del contr_result
            gc.collect()
    else:
        result["scidb"] = {"time": None, "memory": None, "iterations": None}

    del query, tensor_definitions, contraction
    gc.collect()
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