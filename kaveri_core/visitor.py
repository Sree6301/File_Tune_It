"""The visitor's network address, used only for rate limits.

Browsers reach this service through the website on Vercel. The website sends the address it
saw together with a shared secret. Anyone can also call this service directly and write any
header they like, so without that secret only the address added by our own host counts.
"""
from __future__ import annotations

import hmac
import os
from collections.abc import Mapping

ADDRESS_HEADER = "x-kaveri-visitor"
SECRET_HEADER = "x-kaveri-proxy-secret"


def came_through_website(headers: Mapping[str, str]) -> bool:
    secret = os.environ.get("KAVERI_PROXY_SECRET", "").strip()
    return bool(secret) and hmac.compare_digest(headers.get(SECRET_HEADER, "").encode(), secret.encode())


def address(headers: Mapping[str, str], peer: str | None) -> str:
    if came_through_website(headers) and headers.get(ADDRESS_HEADER, "").strip():
        return headers[ADDRESS_HEADER].strip()[:64]
    # Hosts append the address that connected to them, so only the last entry is theirs.
    appended = headers.get("x-forwarded-for", "").split(",")[-1].strip()
    return appended or peer or "unknown"
