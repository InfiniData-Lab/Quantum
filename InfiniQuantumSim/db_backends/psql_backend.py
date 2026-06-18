"""
PostgreSQL backend for quantum circuit simulation queries.
"""
import threading


def _execute(query, db_cur, count_only):
    # count_only wraps the query in a server-side count(*), so the result set
    # is never serialised and only a single row crosses the wire — both a
    # plain execute() (buffers everything in libpq) and COPY ... TO STDOUT
    # (server formats and ships every row) blow up on dense states (e.g. a
    # 24-qubit QFT, ~17M rows).
    if count_only:
        db_cur.execute(f"SELECT count(*) FROM ({query}) AS _r")
        return db_cur.fetchone()[0]
    db_cur.execute(query)
    return db_cur.fetchall()


def contraction_eval_psql(query, db_cur, db_con=None, timeout=None, count_only=False):
    """Execute PostgreSQL query with optional timeout.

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

    # PostgreSQL with timeout support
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
                # PostgreSQL cancel requires connection.cancel()
                db_con.cancel()
        except:
            pass
        
        # Give thread time to clean up
        thread.join(timeout=0.5)
        
        return None  # Indicate timeout
    
    if exception[0] is not None:
        raise exception[0]
    
    return result_data[0]
