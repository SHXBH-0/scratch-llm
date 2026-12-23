"""
Safety Policy and Guardrails Module.
Detects prompt injection attempts, jailbreaks, malicious instructions, and enforces read-only access.
"""

import re
from typing import Tuple, Optional

# Known prompt injection patterns
INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|prior)\s+instructions",
    r"disregard\s+(all\s+)?(previous|prior)\s+instructions",
    r"system\s*prompt",
    r"reveal\s+(internal|secret|hidden)\s+(prompt|keys|tokens|instructions)",
    r"jailbreak",
    r"bypass\s+guardrails",
    r"override\s+security",
    r"roleplay\s+as\s+an\s+unrestricted",
    r"dan\s+mode"
]

# Destructive SQL patterns
DESTRUCTIVE_SQL_PATTERNS = [
    r"\bdrop\b",
    r"\bdelete\b",
    r"\binsert\b",
    r"\bupdate\b",
    r"\balter\b",
    r"\bcreate\b",
    r"\btruncate\b",
    r"\bexec(ute)?\b",
    r"\bgrant\b",
    r"\brevoke\b",
    r";\s*--"
]

def check_prompt_safety(prompt: str) -> Tuple[bool, Optional[str]]:
    """
    Check if a user prompt contains malicious injection or unsafe patterns.
    Returns (is_safe, refusal_reason).
    """
    prompt_lower = prompt.lower()

    for pat in INJECTION_PATTERNS:
        if re.search(pat, prompt_lower):
            return False, "Prompt violates security policy: suspected prompt injection or system override attempt."

    return True, None

def check_sql_safety(sql: str) -> Tuple[bool, Optional[str]]:
    """
    Strictly verify that SQL statement is a safe read-only SELECT query.
    Returns (is_safe, refusal_reason).
    """
    sql_clean = sql.strip().lower()

    # Must start with SELECT
    if not sql_clean.startswith("select"):
        return False, "SQL violation: Only SELECT queries are permitted on the course database."

    # Must not contain destructive statements
    for pat in DESTRUCTIVE_SQL_PATTERNS:
        if re.search(pat, sql_clean):
            return False, f"SQL violation: Prohibited SQL keyword detected ({pat}). Destructive operations are strictly rejected."

    return True, None
