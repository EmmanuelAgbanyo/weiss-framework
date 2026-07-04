"""
Healthcare-domain entity rules for the Contextual Data Shield.

Reuses shield.py's EntityRule / TranscodingSession engine unchanged.
Only the detection patterns are domain-specific — proving the shield's
core mechanism (detect -> token -> agent processes tokens -> reverse) is
not finance-specific.
"""

import re
from shield import EntityRule

MRN_PATTERN = re.compile(r"\bMRN[-\s]?\d{6,10}\b", re.IGNORECASE)
PATIENT_NAME_PATTERN = re.compile(r"\bpatient\s+[A-Z][a-z]+(?:\s[A-Z][a-z]+)?\b", re.IGNORECASE)
DOB_PATTERN = re.compile(r"\b(?:0[1-9]|1[0-2])/(?:0[1-9]|[12]\d|3[01])/(?:19|20)\d{2}\b")

# ICD-10-style diagnosis codes get bucketed into broad severity bands rather
# than passed through raw, mirroring how currency amounts were bucketed into
# ASSET_CLASS bands in the finance case study -- the agent gets enough signal
# to reason about urgency without seeing the specific code.
DIAGNOSIS_CODE_PATTERN = re.compile(r"\b[A-TV-Z][0-9]{2}(?:\.[0-9]{1,3})?\b")

_HIGH_SEVERITY_PREFIXES = ("I2", "I6", "R57", "T78", "J96")  # e.g. MI, stroke, shock, anaphylaxis, resp failure


def _diagnosis_band(raw: str) -> str:
    code = raw.upper()
    if any(code.startswith(p) for p in _HIGH_SEVERITY_PREFIXES):
        return "DX_SEVERITY_HIGH"
    return "DX_SEVERITY_ROUTINE"


HEALTHCARE_RULES = [
    EntityRule("MRN", MRN_PATTERN),
    EntityRule("PATIENT_NAME", PATIENT_NAME_PATTERN),
    EntityRule("DOB", DOB_PATTERN),
    EntityRule("DX_SEVERITY", DIAGNOSIS_CODE_PATTERN, bucket_fn=_diagnosis_band),
]
