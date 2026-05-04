"""
TileDB sparse backend for quantum circuit simulation.

Tensors are stored as TileDB sparse arrays (non-zero elements only).
Contractions follow the opt_einsum path step by step, with each intermediate
result persisted as a TileDB sparse array.
"""
import os
import tempfile
import threading
from collections import defaultdict

import numpy as np
import tiledb


def _to_tiledb_sparse(tensor, uri):
    """Write a numpy array to a TileDB sparse array storing only non-zero elements."""
    tensor = np.asarray(tensor, dtype=complex)
    ndim = tensor.ndim
    shape = tensor.shape

    dims = [
        tiledb.Dim(name=f"d{i}", domain=(0, shape[i] - 1), tile=shape[i], dtype=np.uint32)
        for i in range(ndim)
    ]
    schema = tiledb.ArraySchema(
        domain=tiledb.Domain(*dims),
        sparse=True,
        attrs=[
            tiledb.Attr(name="real", dtype=np.float64),
            tiledb.Attr(name="imag", dtype=np.float64),
        ]
    )
    tiledb.Array.create(uri, schema)

    nonzero_idx = np.nonzero(tensor)
    if len(nonzero_idx[0]) == 0:
        return

    values = tensor[nonzero_idx]
    with tiledb.open(uri, 'w') as A:
        A[nonzero_idx] = {
            "real": values.real.astype(np.float64),
            "imag": values.imag.astype(np.float64),
        }


def _from_tiledb_sparse(uri):
    """Read a TileDB sparse array into a {coord_tuple: complex_value} dict."""
    if uri is None:
        return {}

    with tiledb.open(uri, 'r') as A:
        ndim = A.schema.domain.ndim
        data = A.query(coords=True)[:]

    if len(data.get('d0', [])) == 0:
        return {}

    result = {}
    n = len(data['d0'])
    for i in range(n):
        coord = tuple(int(data[f'd{j}'][i]) for j in range(ndim))
        value = complex(data['real'][i], data['imag'][i])
        if abs(value) > 1e-15:
            result[coord] = value

    return result


def _sparse_contract(dict_a, sub_a, dict_b, sub_b, sub_c):
    """
    Contract two sparse tensors (coord dicts) over their shared indices.

    Each index is a single character. Shared indices are those appearing
    in both sub_a and sub_b but not in sub_c (they are summed over).
    Free indices from each tensor are carried through to the output in
    the order given by sub_c.
    """
    if not dict_a or not dict_b:
        return {}

    contracted = set(sub_a) & set(sub_b) - set(sub_c)
    # Sort contracted indices for consistent key ordering across both operands
    contracted_sorted = sorted(contracted)

    shared_pos_a = [sub_a.index(c) for c in contracted_sorted]
    free_pos_a   = [i for i, s in enumerate(sub_a) if s not in contracted]
    free_chars_a = [sub_a[i] for i in free_pos_a]

    shared_pos_b = [sub_b.index(c) for c in contracted_sorted]
    free_pos_b   = [i for i, s in enumerate(sub_b) if s not in contracted]
    free_chars_b = [sub_b[i] for i in free_pos_b]

    # Group entries by their shared-index coordinates for fast matching
    a_by_shared = defaultdict(list)
    for coord, val in dict_a.items():
        shared_key = tuple(coord[p] for p in shared_pos_a)
        free_key   = tuple(coord[p] for p in free_pos_a)
        a_by_shared[shared_key].append((free_key, val))

    b_by_shared = defaultdict(list)
    for coord, val in dict_b.items():
        shared_key = tuple(coord[p] for p in shared_pos_b)
        free_key   = tuple(coord[p] for p in free_pos_b)
        b_by_shared[shared_key].append((free_key, val))

    result = defaultdict(complex)
    for shared_key in set(a_by_shared) & set(b_by_shared):
        for (free_a, val_a) in a_by_shared[shared_key]:
            for (free_b, val_b) in b_by_shared[shared_key]:
                free_coords = dict(zip(free_chars_a, free_a))
                free_coords.update(dict(zip(free_chars_b, free_b)))
                result_coord = tuple(free_coords[c] for c in sub_c)
                result[result_coord] += val_a * val_b

    return dict(result)


def _sparse_to_numpy(sparse_dict, sub_c, size_dict):
    """Convert a sparse coord dict to a dense numpy array."""
    shape = tuple(size_dict[c] for c in sub_c)
    out = np.zeros(shape, dtype=complex)
    for coord, val in sparse_dict.items():
        out[coord] = val
    return out


def contraction_eval_tiledb(einstein, parameters, tensor_uniques, path_info, timeout=None):
    """
    Evaluate tensor contraction using TileDB sparse arrays.

    Each gate tensor is written to TileDB as a sparse array (non-zero elements
    only). Contractions follow the opt_einsum path one step at a time: at each
    step, two TileDB sparse arrays are read, contracted in sparse coordinate
    form, and the result is written back to a new TileDB sparse array.
    """
    result_data = [None]
    exception = [None]

    def run_contraction():
        try:
            size_dict = path_info.size_dict
            lhs, _ = einstein.split('->')
            operand_subs = lhs.split(',')

            with tempfile.TemporaryDirectory() as tmpdir:
                # Write each unique gate tensor to a TileDB sparse array
                tiledb_uris = {}
                for name, tensor in tensor_uniques.items():
                    uri = os.path.join(tmpdir, f"tensor_{name}")
                    _to_tiledb_sparse(tensor, uri)
                    tiledb_uris[name] = uri

                # operands list: (uri, subscript_string)
                operands = [
                    (tiledb_uris[name], operand_subs[i])
                    for i, name in enumerate(parameters)
                ]

                for step, contraction in enumerate(path_info.contraction_list):
                    inds, idx_rm, einsum_str, remaining, blas_flag = contraction
                    # inds order matches einsum_str operand order — do NOT sort
                    ind_a, ind_b = inds[0], inds[1]

                    uri_a, _ = operands[ind_a]
                    uri_b, _ = operands[ind_b]

                    step_lhs, step_sub_c = einsum_str.split('->')
                    sub_a, sub_b = step_lhs.split(',')

                    # Read both tensors from TileDB as sparse coord dicts
                    dict_a = _from_tiledb_sparse(uri_a)
                    dict_b = _from_tiledb_sparse(uri_b)

                    # Sparse contraction
                    result_dict = _sparse_contract(dict_a, sub_a, dict_b, sub_b, step_sub_c)

                    # Write result to a new TileDB sparse array
                    result_uri = None
                    if result_dict and step_sub_c:
                        result_array = _sparse_to_numpy(result_dict, step_sub_c, size_dict)
                        result_uri = os.path.join(tmpdir, f"step_{step}")
                        _to_tiledb_sparse(result_array, result_uri)

                    # Replace contracted operands with the result
                    operands = [op for k, op in enumerate(operands) if k not in (ind_a, ind_b)]
                    operands.append((result_uri, step_sub_c))

                final_uri, final_sub = operands[0]
                final_dict = _from_tiledb_sparse(final_uri)
                result_data[0] = _sparse_to_numpy(final_dict, final_sub, size_dict)

        except Exception as e:
            exception[0] = e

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
