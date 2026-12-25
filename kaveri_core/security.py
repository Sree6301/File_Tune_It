import hashlib
import re

PATTERNS = [
    (r"hf_[a-zA-Z0-9]{30,}", "[HF_TOKEN]"),
    (r"Bearer\s+[a-zA-Z0-9\-._~+/]+=*", "Bearer [TOKEN]"),
    (r"KAGGLE_KEY[=:]\s*\S+", "KAGGLE_KEY=[REDACTED]"),
    (r"gsk_[a-zA-Z0-9]{20,}", "[GROQ_KEY]"),
    (r"sk-or-v1-[a-zA-Z0-9]{20,}", "[OPENROUTER_KEY]"),
    (r"sk-[a-zA-Z0-9\-_]{20,}", "[API_KEY]"),
    (r"KGAT_[a-zA-Z0-9_]{16,}", "[KAGGLE_TOKEN]"),
    (r"(KAVERI_ADMIN_TOKEN|JWT_SECRET_KEY|GROK_API_KEY|GROQ_API_KEY|OPENROUTER_API_KEY)[=:]\s*\S+", r"\1=[REDACTED]"),
]


def redact(text):
    for pat, repl in PATTERNS:
        text = re.sub(pat, repl, str(text))
    return text


def contains_secret(text):
    for pat, _ in PATTERNS:
        if re.search(pat, str(text)):
            return True
    return False


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
