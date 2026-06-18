"""
Umbra backend for quantum circuit simulation queries.
"""
import threading

from .psql_backend import _execute


def contraction_eval_umbra(query, db_cur, db_con=None, timeout=None, count_only=False):
    """Execute Umbra query with optional timeout.

    Args:
        query: SQL query to execute
        db_cur: Database cursor
        db_con: Database connection (optional, needed for cancellation)
        timeout: Maximum execution time in seconds. If None, no timeout.
        count_only: If True, return only the number of result rows.

    Returns:
        Query results (or row count) or None if timeout occurred
    """
    if timeout is None:
        return _execute(query, db_cur, count_only)

    # Umbra with timeout support (uses the PostgreSQL-compatible API,
    # including the count(*) wrapper for the count_only path)
    result_data = [None]
    exception = [None]

    def run_query():
        try:
            result_data[0] = _execute(query, db_cur, count_only)
        except Exception as e:
            exception[0] = e

    thread = threading.Thread(target=run_query, daemon=True)
    thread.start()
    thread.join(timeout=timeout)

    if thread.is_alive():
        # Timeout occurred - cancel the query
        try:
            if db_con is not None:
                # Umbra uses PostgreSQL-compatible cancel
                db_con.cancel()
        except:
            pass

        # Give thread time to clean up
        thread.join(timeout=0.5)

        return None  # Indicate timeout

    if exception[0] is not None:
        raise exception[0]

    return result_data[0]
