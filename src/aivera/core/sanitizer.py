"""Secret-Targeted Sanitizer (Invariant 5): masks true secrets without corrupting math/names."""

import re
from dataclasses import dataclass, field


@dataclass(frozen=True)
class SanitizedPayload:
    """Sanitized text plus reversible placeholder map for local re-hydration."""

    text: str
    replacements: dict[str, str] = field(default_factory=dict)

    @property
    def redacted_count(self) -> int:
        return len(self.replacements)


# Ordered from most specific tokens/keys to general secret patterns.
_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("PEM_KEY", re.compile(r"-----BEGIN [A-Z ]+PRIVATE KEY-----.*?-----END [A-Z ]+PRIVATE KEY-----", re.S)),
    ("API_KEY", re.compile(r"\b(?:AIza[0-9A-Za-z\-_]{20,}|gsk_[0-9A-Za-z]{20,}|sk-[0-9A-Za-z\-_]{20,}|ghp_[0-9A-Za-z]{20,})\b")),
    ("CARD", re.compile(r"\b(?:\d[ -]*?){13,19}\b")),
    ("OTP", re.compile(r"(?i)\b(?:otp|pin|verification\s*code|passcode|code)\s*(?:is|:|=|-)?\s*([0-9]{4,8})\b")),
    ("PASSWORD", re.compile(r"(?i)\b(?:password|passwd|pwd|secret)\s*(?:is|:|=)\s*(\S+)")),
    ("BANK_ACCT", re.compile(r"(?i)\b(?:account|acct|a/c)\s*(?:no|number|#|:)?\s*([0-9]{8,18})\b")),
)


class SecretSanitizer:
    """Masks high-risk secrets locally before free-tier cloud LLM calls."""

    def sanitize(self, text: str) -> SanitizedPayload:
        """Replace detected secrets with typed placeholders and store reverse map."""
        replacements: dict[str, str] = {}
        counter = 0
        sanitized = text

        for label, pattern in _SECRET_PATTERNS:
            def _replace(match: re.Match[str], tag: str = label) -> str:
                nonlocal counter
                counter += 1
                placeholder = f"[REDACTED_{tag}_{counter}]"
                # If pattern has a capturing group (e.g., OTP digits), mask only the secret value
                if match.lastindex:
                    secret_val = match.group(1)
                    replacements[placeholder] = secret_val
                    full = match.group(0)
                    start = match.start(1) - match.start(0)
                    end = match.end(1) - match.start(0)
                    return full[:start] + placeholder + full[end:]

                secret_val = match.group(0)
                replacements[placeholder] = secret_val
                return placeholder

            sanitized = pattern.sub(_replace, sanitized)

        return SanitizedPayload(text=sanitized, replacements=replacements)

    def rehydrate(self, text: str, payload: SanitizedPayload) -> str:
        """Restore masked placeholders locally when explicitly required."""
        restored = text
        for placeholder, original in payload.replacements.items():
            restored = restored.replace(placeholder, original)
        return restored

