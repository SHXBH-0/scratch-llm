"""
Tool Input and Parameter Validation Module.
Validates boundaries, data types, file extensions, and path traversals before tool execution.
"""

import os
from typing import Tuple, Optional

ALLOWED_EXTENSIONS = {".csv"}
ALLOWED_DIRECTORIES = {"data/eval", "data/processed"}

def validate_csv_path(filepath: str) -> Tuple[bool, Optional[str]]:
    """Validate that CSV filepath exists, has valid extension, and is within allowed directories."""
    # Prevent path traversal
    normalized = os.path.normpath(filepath)
    if ".." in normalized.split(os.sep):
        return False, "Security error: Directory traversal (..) is not permitted."

    ext = os.path.splitext(normalized)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        return False, f"File format error: Only CSV files ({ALLOWED_EXTENSIONS}) are supported."

    if not os.path.exists(normalized):
        return False, f"File error: Target file {normalized} does not exist."

    # Check directory allowlist
    in_allowed_dir = any(normalized.startswith(d) for d in ALLOWED_DIRECTORIES)
    if not in_allowed_dir:
        return False, f"Access error: File must reside within allowed directories: {ALLOWED_DIRECTORIES}"

    return True, None

def validate_confusion_matrix_values(tp: float, fp: float, fn: float, tn: float) -> Tuple[bool, Optional[str]]:
    """Validate confusion matrix numbers are non-negative."""
    for name, val in [("TP", tp), ("FP", fp), ("FN", fn), ("TN", tn)]:
        if val is not None and val < 0:
            return False, f"Value error: {name} count cannot be negative ({val})."
    return True, None
