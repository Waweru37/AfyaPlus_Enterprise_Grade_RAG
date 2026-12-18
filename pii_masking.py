# pii_masking.py - Reversible Kenyan PII masking / de-masking middleware (Kenya Data Protection Act 2019).
# Flags Kenyan phone numbers (+2547..., +2541..., 07..., 01...) and emails in raw input,
# replaces them with unique placeholder tokens before anything reaches the model,
# and safely re-injects originals into the approved final response.
import re
from typing import Dict

# Kenyan mobile formats:
#   +254 7XX XXX XXX / 2547XXXXXXXX / 07XX XXX XXX / 07XXXXXXXX
#   +254 1XX XXX XXX / 2541XXXXXXXX / 01XX XXX XXX / 01XXXXXXXX
PHONE_RE = re.compile(
    r"(?:\+?254[\s-]?(?:7|1)\d{2}[\s-]?\d{3}[\s-]?\d{3}|0(?:7|1)\d{2}[\s-]?\d{3}[\s-]?\d{3})"
)
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


class PIIMaskingMiddleware:
    """Mask Kenyan PII before it reaches the model; reversibly de-mask on output."""

    def __init__(self) -> None:
        self._vault: Dict[str, str] = {}
        self._counter = 0

    def mask(self, text: str) -> str:
        """Replace phone numbers and emails with indexed placeholder tokens."""
        self._vault.clear()
        self._counter = 0

        def phone_sub(match: re.Match) -> str:
            self._counter += 1
            token = f"[PHONE_{self._counter}]"
            self._vault[token] = match.group(0)
            return token

        def email_sub(match: re.Match) -> str:
            self._counter += 1
            token = f"[EMAIL_{self._counter}]"
            self._vault[token] = match.group(0)
            return token

        masked = PHONE_RE.sub(phone_sub, text)
        masked = EMAIL_RE.sub(email_sub, masked)
        return masked

    def demask(self, text: str) -> str:
        """Re-inject original credentials back into the final presented output."""
        for token, original in self._vault.items():
            text = text.replace(token, original)
        return text

    def has_pii(self, text: str) -> bool:
        return bool(PHONE_RE.search(text) or EMAIL_RE.search(text))


pii = PIIMaskingMiddleware()

if __name__ == "__main__":
    sample = (
        "Call John at +254 712 345 678 or 0110234567, "
        "or email nurse.kenya@example.com about the referral."
    )
    masked = pii.mask(sample)
    demasked = pii.demask(masked)
    print("Original :", sample)
    print("Masked   :", masked)
    print("De-masked:", demasked)
    assert demasked == sample, "Round-trip PII demasking failed!"
    assert "+254 712" not in masked and "0110234567" not in masked and "nurse.kenya@example.com" not in masked
    print("PASS: Reversible Kenyan PII masking verified.")
