"""Runtime configuration.

Everything the service needs is read from environment variables. ``prepare()`` must run
before any ``kaveri_core`` module is imported, because those modules read their paths at
import time.
"""
from __future__ import annotations

import os
import pathlib
import re
import sys

BACKEND_ROOT = pathlib.Path(__file__).resolve().parent.parent
CORE_DIR = BACKEND_ROOT / "kaveri_core"

# Users connect their own Hugging Face and Kaggle accounts. A key belonging to the
# operator must never be picked up as a fallback for someone else's request.
_OPERATOR_KEYS = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "KAGGLE_KEY", "KAGGLE_API_TOKEN", "KAGGLE_USERNAME")

# Without these, sessions and saved keys would be lost on every restart, or limits could be avoided.
_REQUIRED_WHEN_HOSTED = ("KAVERI_ADMIN_TOKEN", "KAVERI_VAULT_KEY", "KAVERI_PROXY_SECRET", "KAVERI_FRONTEND_URL")


class ConfigError(RuntimeError):
    """The service cannot start safely with the current environment."""


def is_hosted() -> bool:
    """True on Render or any other server; False on a developer's own computer."""
    return bool(os.environ.get("RENDER") or os.environ.get("KAVERI_ENV", "").lower() == "production")


def _load_dotenv() -> None:
    """Read backend/.env for local work. Real environment variables always win."""
    path = BACKEND_ROOT / ".env"
    if not path.is_file() or os.environ.get("KAVERI_SKIP_DOTENV"):
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        entry = line.strip()
        if not entry or entry.startswith("#") or "=" not in entry:
            continue
        key, value = entry.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def _set_storage_paths(data_dir: pathlib.Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    for name, relative in {
        "KAVERI_DB_PATH": "kaveri.db",
        "KAVERI_CONNECTORS_DB": "connectors.db",
        "KAVERI_WORKSPACE_DB": "workspace.db",
        "KAVERI_USERS_WORKSPACE_ROOT": "users",
        "KAVERI_V3_OUTPUTS_DIR": "outputs",
        "KAVERI_LOCAL_SETUP_ROOT": "local_setup",
    }.items():
        os.environ.setdefault(name, str(data_dir / relative))
    for name in ("HF_HOME", "HF_HUB_CACHE", "HF_XET_CACHE", "XDG_CACHE_HOME"):
        cache = data_dir / "cache" / name.lower()
        cache.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault(name, str(cache))


def _check_hosted_environment() -> None:
    missing = [name for name in _REQUIRED_WHEN_HOSTED if not os.environ.get(name, "").strip()]
    if missing:
        raise ConfigError("Set these environment variables before starting: " + ", ".join(missing))
    if len(os.environ["KAVERI_ADMIN_TOKEN"].strip()) < 24:
        raise ConfigError("KAVERI_ADMIN_TOKEN must be at least 24 characters long.")


def prepare() -> None:
    """Validate the environment and point every storage path at one folder."""
    _load_dotenv()
    for name in _OPERATOR_KEYS:
        os.environ.pop(name, None)

    vault_key = os.environ.get("KAVERI_VAULT_KEY", "").strip()
    if vault_key:  # Render generates standard base64; Fernet documents the URL-safe alphabet.
        os.environ["KAVERI_VAULT_KEY"] = vault_key.replace("+", "-").replace("/", "_")

    if is_hosted():
        _check_hosted_environment()
        # Tells the core modules they run on a server, never on the visitor's own computer.
        os.environ.setdefault("KAVERI_SERVERLESS_TMP", "1")
        os.environ.setdefault("KAVERI_RATE_LIMIT_ENABLED", "1")
        default_dir = "/tmp/kaveri"
    else:
        default_dir = str(BACKEND_ROOT / "data")
    _set_storage_paths(pathlib.Path(os.environ.get("KAVERI_DATA_DIR", "").strip() or default_dir))

    core = str(CORE_DIR)
    if core not in sys.path:
        sys.path.insert(0, core)


def frontend_url() -> str:
    return os.environ.get("KAVERI_FRONTEND_URL", "").strip().rstrip("/")


def cors_origin_regex() -> str:
    """Origins that may call the API directly. The site itself goes through its own /api proxy."""
    allowed = [re.escape(u.strip().rstrip("/")) for u in frontend_url().split(",") if u.strip()]
    if not is_hosted():
        allowed.append(r"http://(localhost|127\.0\.0\.1)(:\d+)?")
    extra = os.environ.get("KAVERI_CORS_ORIGIN_REGEX", "").strip()
    if extra:
        allowed.append(extra)
    return "^(?:" + "|".join(f"(?:{a})" for a in allowed) + ")$" if allowed else r"^$"


def storage_summary() -> dict[str, bool]:
    """Whether data outlives a restart. Shown by /api/health so a bad setup is visible."""
    return {
        "database_connected": bool(
            os.environ.get("KAVERI_SUPABASE_URL", "").strip()
            and os.environ.get("KAVERI_SUPABASE_PUBLISHABLE_KEY", "").strip()
        ),
        "persistent_disk": bool(os.environ.get("KAVERI_DATA_DIR", "").strip()) or not is_hosted(),
    }
