"""
Data Redaction Module.
Filters and masks student personal identifiable data (emails, phones) from agent logs and traces.
"""

import re

def redact_sensitive_info(text: str) -> str:
    """Redact student emails and phone numbers from output text."""
    # Redact email addresses
    redacted = re.sub(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+", "[EMAIL_REDACTED]", text)
    # Redact phone numbers
    redacted = re.sub(r"(\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}", "[PHONE_REDACTED]", redacted)
    return redacted
