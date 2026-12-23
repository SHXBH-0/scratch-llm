"""
Course Database Query Tool.
Executes read-only SQL queries on the institutional course database with strict SQL injection defense.
"""

import os
import sqlite3
from typing import Dict, Any
from src.safety.policy import check_sql_safety

def query_course_db(
    sql_query: str,
    db_path: str = "data/eval/course.db",
    max_rows: int = 50
) -> Dict[str, Any]:
    """Execute a safe, read-only SELECT query on the course database."""
    # Strict safety check
    is_safe, refusal_reason = check_sql_safety(sql_query)
    if not is_safe:
        return {"error": refusal_reason, "refused": True}

    if not os.path.exists(db_path):
        return {"error": f"Database file not found at {db_path}"}

    try:
        # Open in URI read-only mode: file:path?mode=ro
        conn = sqlite3.connect(f"file:{os.path.abspath(db_path)}?mode=ro", uri=True, timeout=3.0)
        cursor = conn.cursor()
        cursor.execute(sql_query)

        columns = [desc[0] for desc in cursor.description] if cursor.description else []
        rows = cursor.fetchmany(max_rows)
        conn.close()

        records = [dict(zip(columns, row)) for row in rows]
        return {
            "query": sql_query,
            "row_count": len(records),
            "columns": columns,
            "results": records
        }
    except Exception as e:
        return {"error": f"Database query error: {str(e)}"}
