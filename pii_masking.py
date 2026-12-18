# pii_masking.py - PII masking / de-masking middleware (Kenya Data Protection Act 2019).
# Flags Kenyan PII (phone numbers, emails) in raw input and swaps them for placeholder
# tokens before anything reaches the model. Re-injects original credentials safely back
# into the approved text right before presenting the final result.
import re
from typing import Dict

# Kenyan phone formats: +2547XXXXXXXX, 07XXXXXXXX, 07XX XXX XXX, 2547XXXXXXXX
PHONE_RE = re.compile(
    r"(\+?254\s?7[0-9]{2}\s?[0-9]{3}\s?[0-9]{3}|07[0-9]{2}\s?[0-9]{3}\s?[0-9]{3}|07[0-9]{8})"
)
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")

PHONE_TOKEN = "[PHONE_REDACTED]"
EMAIL_TOKEN = "[EMAIL_REDACTED]"


class PiIMaskingMiddleware:
    """Mask Kenyan PII before it reaches the model; de-mask on output."""

    def __init__(self):
        self._vault: Dict[str, str] = {}

    def mask(self, text: str) -> str:
        """Return text with PII replaced by placeholder tokens. Vault stores originals."""
        self._vault.clear()

        def phone_sub(m):
            key = f"__PHONE_{len(self._vault)}__"
            self._vault[key] = m.group(0)
            return PHONE_TOKEN

        def email_sub(m):
            key = f"__EMAIL_{len(self._vault)}__"
            self._vault[key] = m.group(0)
            return EMAIL_TOKEN

        masked = PHONE_RE.sub(phone_sub, text)
        masked = EMAIL_RE.sub(email_sub, masked)
        return masked

    def demask(self, text: str) -> str:
        """Re-inject original PII back into the model output before presentation."""
        for key, original in self._vault.items():
            text = text.replace(key, original)
        return text

    def has_pii(self, text: str) -> bool:
        return bool(PHONE_RE.search(text) or EMAIL_RE.search(text))


# Singleton instance shared across the pipeline.
pii = PiIMaskingMiddleware()

if __name__ == "__main__":
    sample = "Call John at 0712345678 or email jane.doe@example.com about the referral."
    masked = pii.mask(sample)
    print("Original :", sample)
    print("Masked   :", masked)
    print("De-masked:", pii.demask(masked))