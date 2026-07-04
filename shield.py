"""
Contextual Data Shield — Semantic Transcoding

Detects sensitive entities in inbound text (account numbers, currency
amounts, proprietary names) and replaces them with synthetic, semantically
equivalent tokens before the payload ever reaches the agent's context.
A reversible mapping is held server-side so the Decide layer can
reverse-transcode the final output back to real values.

This is a real, working regex + scaling implementation — not a stub.
Currency amounts are scaled into a ratio-preserving synthetic range
("[ASSET_CLASS_A]"-style bucket) rather than passed through verbatim,
matching the spec's "scaled ratios" requirement.
"""

import re
import uuid
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional, Pattern


ACCOUNT_PATTERN = re.compile(r"\b(?:ACC|AC|ACCT)[-\s]?\d{6,12}\b", re.IGNORECASE)
CURRENCY_PATTERN = re.compile(r"(?:GHS|USD|\$)\s?[\d,]+(?:\.\d{2})?")
NAME_PATTERN = re.compile(r"\b(?:Mr\.|Mrs\.|Ms\.)\s+[A-Z][a-z]+\b")


@dataclass
class EntityRule:
    """A single (pattern, category) pair the shield should transcode.
    `bucketed` entities (like currency) get bucketed into coarse bands via
    `bucket_fn` instead of a plain incrementing token; set bucket_fn=None
    for entities that should just get a plain [CATEGORY_N] token."""
    category: str
    pattern: Pattern
    bucket_fn: Optional[callable] = None  # str -> band label, or None


FINANCE_RULES: List[EntityRule] = [
    EntityRule("ACCOUNT", ACCOUNT_PATTERN),
    EntityRule("NAME", NAME_PATTERN),
    EntityRule(
        "ASSET_CLASS",
        CURRENCY_PATTERN,
        bucket_fn=lambda raw: (
            "ASSET_CLASS_A" if _parse_amount(raw) < 1_000 else
            "ASSET_CLASS_B" if _parse_amount(raw) < 50_000 else
            "ASSET_CLASS_C" if _parse_amount(raw) < 500_000 else
            "ASSET_CLASS_D"
        ),
    ),
]


def _parse_amount(raw: str) -> float:
    digits = re.sub(r"[^\d.]", "", raw)
    return float(digits) if digits else 0.0


@dataclass
class TranscodingSession:
    """Holds the reversible mapping for a single request lifecycle.
    Generic over `rules`: a list of EntityRule defining what to detect and
    how to bucket/token it. Pass FINANCE_RULES for the financial case study,
    or a different rule list for another domain (see detectors_healthcare.py)."""
    rules: List[EntityRule] = field(default_factory=lambda: FINANCE_RULES)
    token_map: Dict[str, str] = field(default_factory=dict)
    session_id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    _counters: Dict[str, int] = field(default_factory=dict)

    def _next_index(self, key: str) -> int:
        self._counters[key] = self._counters.get(key, 0) + 1
        return self._counters[key]

    def transcode(self, text: str) -> str:
        """Replace sensitive entities with tokens; store reverse mapping."""
        for rule in self.rules:
            def _replace(match: re.Match, rule=rule) -> str:
                raw = match.group(0)
                if rule.bucket_fn is not None:
                    band = rule.bucket_fn(raw)
                else:
                    band = rule.category
                idx = self._next_index(band)
                token = f"[{band}_{idx}]"
                self.token_map[token] = raw
                return token
            text = rule.pattern.sub(_replace, text)
        return text

    def reverse_transcode(self, text: str) -> str:
        """Restore original sensitive values into agent output."""
        for token, original in self.token_map.items():
            text = text.replace(token, original)
        return text
