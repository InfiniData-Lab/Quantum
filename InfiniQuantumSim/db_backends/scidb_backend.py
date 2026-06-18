"""
SciDB backend for quantum circuit simulation.
"""
import os
import threading
import uuid
import weakref

import numpy as np
from requests.exceptions import HTTPError

# scidb-py was written for NumPy <2.0; restore the aliases it relies on.
import numpy as _np_compat
if not hasattr(_np_compat, 'bool'):
    _np_compat.bool = bool
if not hasattr(_np_compat, 'object'):
    _np_compat.object = object
if not hasattr(_np_compat, 'string_'):
    _np_compat.string_ = _np_compat.bytes_

from scidbpy import connect
from scidbpy.db import Shim

_SCIDB_URL = os.getenv('SCIDB_URL')

# Tunable chunk-size multipliers for MLOS autotuning (see mlos_tune_scidb.py).
# mlos_tune_scidb.py monkey-patches these before each trial.
_FLAT_CHUNK_FACTOR = 1.0
_DIM_CHUNK_FACTOR = 1.0


def _close_db(db):
    # Release the Shim session, then detach the weakref.finalize callback that
    # scidb-py registered so the GC doesn't attempt a second release_session
    # on the now-gone session ID (which would print 404 noise).
    # Use .values() + .peek() so this works regardless of _registry key format
    # (changed from (id, counter) tuples to finalize objects in Python 3.13).
    try:
        db._shim(Shim.release_session)
    except Exception:
        pass
    for fin in list(weakref.finalize._registry):  # keys are finalize objects in 3.13
        try:
            info = fin.peek()
            if info is not None and info[0] is db:
                fin.detach()
                break
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Tensor serialisation and upload
# ---------------------------------------------------------------------------

def _tensor_to_tsv(tensor):
    # Serialize non-zero elements as TSV: coord0 coord1 ... re im.
    tensor = np.asarray(tensor, dtype=complex)
    nonzero_idx = np.nonzero(tensor)
    if len(nonzero_idx[0]) == 0:
        return b""
    lines = []
    for i in range(len(nonzero_idx[0])):
        coords = [int(nonzero_idx[d][i]) for d in range(tensor.ndim)]
        val = tensor[tuple(coords)]
        lines.append("\t".join(str(c) for c in coords) + f"\t{val.real}\t{val.imag}")
    return "\n".join(lines).encode()


def _upload_tensors(tensor_uniques):
    # Each tensor needs its own Shim session — the Shim reuses one buffer per
    # session, so a single connection would overwrite the same temp file for
    # every tensor. no_ops=True skips load_ops() while still creating an independent session per tensor.
    upload_dbs = []
    uploaded = {}
    for name, tensor in tensor_uniques.items():
        db = connect(_SCIDB_URL, no_ops=True)
        path = db._shim(Shim.upload, data=_tensor_to_tsv(tensor)).text
        uploaded[name] = path
        upload_dbs.append(db)
    return uploaded, upload_dbs


# ---------------------------------------------------------------------------
# AFL expression builders
# ---------------------------------------------------------------------------

def _safe_id(c):
    # Map a subscript character to a valid SciDB identifier.
    if c.isascii() and c.isalpha():
        return c
    return f"x{ord(c):04x}"


def _tensor_leaf_afl(server_path, tensor, subs):
    # Build the AFL leaf expression for one tensor operand.
    tensor = np.asarray(tensor, dtype=complex)
    shape = tensor.shape
    ndim = tensor.ndim
    n_nz = int(np.count_nonzero(tensor))

    flat_chunk = max(1, int(n_nz * _FLAT_CHUNK_FACTOR))
    flat_attrs = ", ".join(f"{subs[i]}:int64 NOT NULL" for i in range(ndim))
    flat_schema = (
        f"<{flat_attrs}, re:double NOT NULL, im:double NOT NULL>"
        f"[_idx_=0:{max(n_nz - 1, 0)}:0:{flat_chunk}]"
    )
    dim_specs = ", ".join(
        f"{subs[i]}=0:{shape[i] - 1}:0:{max(1, int(shape[i] * _DIM_CHUNK_FACTOR))}"
        for i in range(ndim)
    )
    target_schema = f"<re:double NOT NULL,im:double NOT NULL>[{dim_specs}]"
    return f"redimension(input({flat_schema}, '{server_path}', -2, 'tsv'), {target_schema})"


def _step_afl(expr_a, sub_a, expr_b, sub_b, sub_c, step_id):
    # Build the AFL sub-expression for one contraction step.
    la = f"_sa{step_id}"
    lb = f"_sb{step_id}"

    shared = [c for c in sub_a if c in set(sub_b)]
    contracted = [c for c in shared if c not in set(sub_c)]

    if shared:
        join_pairs = ", ".join(f"{la}.{c}, {lb}.{c}" for c in shared)
        joined = f"cross_join(({expr_a}) as {la}, ({expr_b}) as {lb}, {join_pairs})"
    else:
        joined = f"cross_join(({expr_a}) as {la}, ({expr_b}) as {lb})"

    if contracted:
        applied = (
            f"apply({joined}, "
            f"pr, {la}.re * {lb}.re - {la}.im * {lb}.im, "
            f"pi, {la}.re * {lb}.im + {la}.im * {lb}.re)"
        )
        group_by = ", ".join(sub_c)
        return (
            f"aggregate({applied}, sum(pr) as re, sum(pi) as im"
            + (f", {group_by}" if group_by else "")
            + ")"
        )
    else:
        return (
            f"project(apply({joined}, "
            f"re, {la}.re * {lb}.re - {la}.im * {lb}.im, "
            f"im, {la}.re * {lb}.im + {la}.im * {lb}.re), "
            f"re, im)"
        )


def build_afl_contraction(einstein, parameters, tensor_uniques, path_info, uploaded_files):
    # Build the complete AFL contraction expression in one shot.
    lhs, _ = einstein.split("->")
    operand_subs = lhs.split(",")

    # Leaf expressions — sparse arrays loaded from uploaded TSV files
    operands = [
        (_tensor_leaf_afl(uploaded_files[name], tensor_uniques[name],
                          [_safe_id(c) for c in operand_subs[i]]),
         [_safe_id(c) for c in operand_subs[i]])
        for i, name in enumerate(parameters)
    ]

    # Compose contraction steps as nested AFL expressions
    for step_id, contraction in enumerate(path_info.contraction_list):
        inds, _idx_rm, einsum_str, _remaining, _blas = contraction
        ind_a, ind_b = inds[0], inds[1]

        expr_a, sub_a = operands[ind_a]
        expr_b, sub_b = operands[ind_b]
        _step_lhs, step_sub_c_raw = einsum_str.split("->")
        step_sub_c = [_safe_id(c) for c in step_sub_c_raw]

        step_expr = _step_afl(expr_a, sub_a, expr_b, sub_b, step_sub_c, step_id)

        operands = [op for k, op in enumerate(operands) if k not in (ind_a, ind_b)]
        operands.append((step_expr, step_sub_c))

    return operands[0]  # (final_afl_expression, final_subscripts)


# ---------------------------------------------------------------------------
# Result parsing
# ---------------------------------------------------------------------------

def _parse_result(rows, subs):
    # Parse iquery_readlines output into a sparse {coords: value} dict.
    # SciDB only materialises cells that exist, so the Python-side result must
    # stay proportional to the non-zero count too — a dense 2^n_qubits array
    # OOMs past ~30 qubits even when the state has only a couple amplitudes.
    result = {}

    if not subs:
        if rows:
            parts = rows[0] if isinstance(rows[0], list) else [rows[0]]
            if len(parts) >= 2:
                val = complex(float(parts[0]), float(parts[1]))
                if val != 0:
                    result[()] = val
        return result

    n_dims = len(subs)
    for row in rows:
        parts = row if isinstance(row, list) else [row]
        if len(parts) < n_dims + 2:
            continue
        try:
            coords = tuple(int(parts[i]) for i in range(n_dims))
            val = complex(float(parts[n_dims]), float(parts[n_dims + 1]))
        except (ValueError, IndexError):
            continue
        if val != 0:
            result[coords] = val

    return result


def _count_result(con, query):
    # Count cells server-side: transferring the dense result (>10 GB of TSV
    # for a 24-qubit state) through the Shim just to count it dominated both
    # the timed path and the server's disk/memory, so only a single number
    # leaves SciDB.
    rows = con.iquery_readlines(f"aggregate({query}, count(*) as _c)")
    if not rows:
        return 0
    parts = rows[0] if isinstance(rows[0], list) else [rows[0]]
    return int(parts[0])


def contraction_eval_scidb(einstein, parameters, tensor_uniques, path_info, con, timeout=None, count_only=False):
    # Evaluate a tensor-network contraction using SciDB.
    # Returns a sparse {coords: complex} dict of non-zero amplitudes — or just
    # their count when count_only is True — (None on timeout), never a dense
    # state vector.
    result_data = [None]
    exception = [None]

    def run_contraction():
        temp_arrays = []
        upload_dbs = []
        try:
            run_id = uuid.uuid1().hex[:12]

            uploaded_files, upload_dbs = _upload_tensors(tensor_uniques)

            lhs, _ = einstein.split("->")
            operand_subs = lhs.split(",")
            operands = [
                (_tensor_leaf_afl(uploaded_files[name], tensor_uniques[name],
                                  [_safe_id(c) for c in operand_subs[i]]),
                 [_safe_id(c) for c in operand_subs[i]])
                for i, name in enumerate(parameters)
            ]

            n_steps = len(path_info.contraction_list)
            for step_id, contraction in enumerate(path_info.contraction_list):
                inds, _idx_rm, einsum_str, _remaining, _blas = contraction
                ind_a, ind_b = inds[0], inds[1]

                expr_a, sub_a = operands[ind_a]
                expr_b, sub_b = operands[ind_b]
                _step_lhs, step_sub_c_raw = einsum_str.split("->")
                step_sub_c = [_safe_id(c) for c in step_sub_c_raw]

                step_expr = _step_afl(expr_a, sub_a, expr_b, sub_b, step_sub_c, step_id)

                if step_id < n_steps - 1:
                    # Store intermediate so the next step sees a simple array name
                    # instead of an ever-growing nested expression.
                    # Use _shim directly (no save=) — store cannot be nested in save().
                    temp_name = f"_qsim_{run_id}_{step_id}"
                    con._shim(Shim.execute_query, query=f"store({step_expr}, {temp_name})")
                    temp_arrays.append(temp_name)
                    new_expr = temp_name
                else:
                    new_expr = step_expr

                operands = [op for k, op in enumerate(operands) if k not in (ind_a, ind_b)]
                operands.append((new_expr, step_sub_c))

            final_expr, final_sub = operands[0]

            # Wrap to expose dimension coordinates, execute, parse
            if final_sub:
                apply_dims = ", ".join(f"{c}, {c}" for c in final_sub)
                cols = ", ".join(final_sub) + ", re, im"
                query = f"project(apply({final_expr}, {apply_dims}), {cols})"
            else:
                query = final_expr

            if count_only:
                result_data[0] = _count_result(con, query)
            else:
                rows = con.iquery_readlines(query)
                result_data[0] = _parse_result(rows, final_sub)

        except HTTPError as e:
            if e.response is not None and e.response.status_code == 502:
                pass  # SciDB instance crashed; result_data[0] stays None
            else:
                exception[0] = e
        except Exception as e:
            exception[0] = e
        finally:
            for db in upload_dbs:
                _close_db(db)
            for temp_name in temp_arrays:
                try:
                    con._shim(Shim.execute_query, query=f"remove({temp_name})")
                except Exception:
                    pass

    if timeout is None:
        run_contraction()
    else:
        thread = threading.Thread(target=run_contraction, daemon=True)
        thread.start()
        thread.join(timeout=timeout)
        if thread.is_alive():
            return None

    if exception[0] is not None:
        raise exception[0]

    return result_data[0]
