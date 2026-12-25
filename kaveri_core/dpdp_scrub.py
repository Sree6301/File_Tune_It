"""Single source of truth for the Indian DPDP Act 2025 PII scrubber (stdlib only).

Order matters: structured IDs first, then phone, then Aadhaar. Both digit patterns use
lookarounds so neither can start/stop inside a longer digit run (a bare 12-digit Aadhaar is
not a phone; "+919876543210" is a phone, not an Aadhaar).

Hardening (2026-11-16):
  * Indic digits (Devanagari, Tamil, Bengali, ...) are matched as their ASCII equivalents.
    Normalisation is strictly 1 char -> 1 char, so match spans map back onto the original text.
  * A 12-digit candidate is redacted as Aadhaar only if it passes the Verhoeff check digit
    OR is preceded by an Aadhaar-related word. Bank/UPI reference numbers (UTR) that fail the
    checksum and carry no Aadhaar context are left alone. ~1 in 10 random 12-digit numbers
    still passes Verhoeff by chance, so some false positives remain.
Person names: optional context-triggered detector, OFF by default (see NAME_RE). Addresses: not detected.
"""
import os
import re
import unicodedata

AADHAAR_RE = re.compile(r"(?<!\d)[2-9]\d{3}[\s-]?\d{4}[\s-]?\d{4}(?!\d)")
PAN_RE = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")
GSTIN_RE = re.compile(r"\b\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z]\b")
IFSC_RE = re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b")
INDIAN_PHONE_RE = re.compile(r"(?<!\d)(?:\+91[\s-]?)?[6-9]\d{9}(?!\d)")
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")

_ORDER = (
    ("gstin", GSTIN_RE, "[REDACTED_GSTIN]"),
    ("ifsc", IFSC_RE, "[REDACTED_IFSC]"),
    ("pan", PAN_RE, "[REDACTED_PAN]"),
    ("phone", INDIAN_PHONE_RE, "[REDACTED_IN_PHONE]"),
    ("aadhaar", AADHAAR_RE, "[REDACTED_AADHAAR]"),
    ("email", EMAIL_RE, "[REDACTED_EMAIL]"),
)

# --- Verhoeff checksum (the check used by Aadhaar numbers) ---
_D = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9), (1, 2, 3, 4, 0, 6, 7, 8, 9, 5), (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7), (4, 0, 1, 2, 3, 9, 5, 6, 7, 8), (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2), (7, 6, 5, 9, 8, 2, 1, 0, 4, 3), (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)
_P = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9), (1, 5, 7, 6, 2, 8, 3, 0, 9, 4), (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7), (9, 4, 5, 3, 1, 2, 6, 8, 7, 0), (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5), (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)


def verhoeff_valid(number: str) -> bool:
    """True if the digit string passes the Verhoeff check (last digit is the check digit)."""
    if not number or not number.isdigit():
        return False
    c = 0
    for i, ch in enumerate(reversed(number)):
        c = _D[c][_P[i % 8][int(ch)]]
    return c == 0


_AADHAAR_WORDS = re.compile(
    r"(aadhaar|aadhar|adhar|uidai|\buid\b|आधार|আধার|આધાર|ஆதார்|ఆధార్|ಆಧಾರ್|ആധാർ|आधार)", re.IGNORECASE)
_FINANCIAL_REF_WORDS = re.compile(
    r"\b(utr|ref|reference|txn|transaction|imps|neft|rtgs|upi|invoice)\b", re.IGNORECASE)
_CONTEXT_WINDOW = 40


def _to_ascii_digits(text: str) -> str:
    """Map every Unicode decimal digit (Nd) to its ASCII digit. Length is preserved 1:1."""
    if text.isascii():
        return text
    return "".join(str(unicodedata.digit(ch)) if (not ch.isascii() and unicodedata.category(ch) == "Nd") else ch
                   for ch in text)


def empty_counts() -> dict[str, int]:
    return {k: 0 for k, _, _ in _ORDER}


def _aadhaar_ok(norm: str, m: "re.Match") -> bool:
    digits = re.sub(r"\D", "", m.group(0))
    before = norm[max(0, m.start() - _CONTEXT_WINDOW):m.start()]
    if _FINANCIAL_REF_WORDS.search(before) and not _AADHAAR_WORDS.search(before):
        return False
    if verhoeff_valid(digits):
        return True
    return bool(_AADHAAR_WORDS.search(before))


# --- Optional, OFF by default: context-triggered person-name detection ---------------------
# Heuristic, not NER. It only fires when a name follows an honorific or a label such as
# "Name:", "S/o", "Shri". Latin-script names only; names without such a cue, and names in Indic
# scripts, are NOT detected. Enable with scrub(text, detect_names=True) or KAVERI_SCRUB_NAMES=1.
_CAP = r"[A-Z][a-z]{1,}"
# Words that follow "Customer"/"Client"/... in ordinary text and are not names.
_NOT_NAMES = (r"(?:Support|Service|Services|Care|Team|Desk|Success|Relations|Relationship|Department|Dept|"
              r"Data|Details|Detail|Id|ID|Number|Name|Account|Accounts|Record|Records|Portal|Complaint|Feedback|"
              r"Experience|Journey|Base|Segment|Request|Requests|Query|Queries|Information|Profile|Type|Code|Order|Orders)")
NAME_RE = re.compile(
    r"(?P<label>\b(?:Mr|Mrs|Ms|Miss|Shri|Sri|Smt|Kumari|Dr|Prof)\.?\s+"
    r"|\b(?:Name|Applicant|Customer|Account\s*Holder|Patient|Candidate|Employee)\s*[:\-]\s*"
    r"|\b(?:S/o|D/o|W/o|C/o)\s+"
    r"|\b(?:Customer|Applicant|Patient|Candidate|Employee|Client)\s+(?!" + _NOT_NAMES + r"\b))"
    r"(?P<name>" + _CAP + r"(?:\s+" + _CAP + r"){0,3})"
)


def _names_enabled(flag):
    if flag is not None:
        return bool(flag)
    return os.environ.get("KAVERI_SCRUB_NAMES", "").strip().lower() in ("1", "true", "yes")


def scrub(text: str, detect_names=None) -> tuple[str, dict[str, int]]:
    counts = empty_counts()
    cleaned = text or ""
    for key, rx, token in _ORDER:
        norm = _to_ascii_digits(cleaned)  # same length as `cleaned`
        spans = []
        for m in rx.finditer(norm):
            if key == "aadhaar" and not _aadhaar_ok(norm, m):
                continue
            spans.append((m.start(), m.end()))
        counts[key] = len(spans)
        for s, e in reversed(spans):
            cleaned = cleaned[:s] + token + cleaned[e:]
    if _names_enabled(detect_names):
        spans = [m.span("name") for m in NAME_RE.finditer(cleaned)]
        counts["name"] = len(spans)
        for s, e in reversed(spans):
            cleaned = cleaned[:s] + "[REDACTED_NAME]" + cleaned[e:]
    return cleaned, counts
