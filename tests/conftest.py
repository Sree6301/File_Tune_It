"""Tests must never use the keys in a developer's own .env."""
import os

os.environ["KAVERI_SKIP_DOTENV"] = "1"
