# -*- coding: utf-8 -*-
"""
backend/model_signing.py
========================
Cryptographic Model File Integrity & Signing Module for Kaveri AI.
Provides SHA-256 streaming hashing and HMAC tamper-evident verification
for standalone model.safetensors weights.
"""

import os
import json
import time
import hmac
import hashlib
from typing import Dict, Any, Optional

DEFAULT_SECRET = "kaveri_sovereign_node_signing_key_2026_default"

def _get_signing_key() -> tuple[bytes, str]:
    env_key = (os.environ.get("KAVERI_SIGNING_SECRET") or "").strip()
    if env_key:
        return env_key.encode("utf-8"), "env_configured"
    if (os.environ.get("KAVERI_ENV") or "").strip().lower() == "production":
        raise RuntimeError("KAVERI_SIGNING_SECRET must be configured in production mode.")
    return DEFAULT_SECRET.encode("utf-8"), "default_dev_warning"

def compute_file_sha256(filepath: str, chunk_size: int = 65536) -> str:
    """Compute SHA-256 in chunks to handle multi-gigabyte models without RAM spikes."""
    if not os.path.isfile(filepath):
        raise FileNotFoundError(f"File not found: {filepath}")
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()

def sign_model_file(model_path: str, metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Compute cryptographic SHA-256 digest of model_path and sign it with HMAC-SHA256.
    Saves a companion `model_signature.json` alongside the model.
    """
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"Model file does not exist: {model_path}")
    
    file_bytes = os.path.getsize(model_path)
    file_sha256 = compute_file_sha256(model_path)
    ts = time.time()
    
    payload_to_sign = f"{file_sha256}:{file_bytes}:{ts}:{os.path.basename(model_path)}"
    key_bytes, signing_key_mode = _get_signing_key()
    signature = hmac.new(key_bytes, payload_to_sign.encode("utf-8"), hashlib.sha256).hexdigest()
    
    sig_data = {
        "file_name": os.path.basename(model_path),
        "file_size_bytes": file_bytes,
        "sha256": file_sha256,
        "signature": signature,
        "algorithm": "HMAC-SHA256",
        "signing_key_mode": signing_key_mode,
        "signed_at": ts,
        "signed_at_iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ts)),
        "metadata": metadata or {}
    }
    
    sig_path = os.path.join(os.path.dirname(model_path), "model_signature.json")
    with open(sig_path, "w", encoding="utf-8") as f:
        json.dump(sig_data, f, indent=2)
        
    return sig_data

def verify_model_signature(model_path: str, signature_dict: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Verify the cryptographic signature and SHA-256 hash of a model file.
    Detects if any byte in model.safetensors was tampered with or modified.
    """
    if not os.path.isfile(model_path):
        return {"valid": False, "error": f"File not found: {model_path}"}
        
    sig_data = signature_dict
    if sig_data is None:
        sig_path = os.path.join(os.path.dirname(model_path), "model_signature.json")
        if not os.path.isfile(sig_path):
            return {"valid": False, "error": f"Signature file not found: {sig_path}"}
        try:
            with open(sig_path, "r", encoding="utf-8") as f:
                sig_data = json.load(f)
        except Exception as e:
            return {"valid": False, "error": f"Corrupt signature file: {e}"}
            
    expected_hash = sig_data.get("sha256", "")
    expected_sig = sig_data.get("signature", "")
    file_bytes = sig_data.get("file_size_bytes", 0)
    ts = sig_data.get("signed_at", 0)
    
    current_hash = compute_file_sha256(model_path)
    if not hmac.compare_digest(current_hash, expected_hash):
        return {
            "valid": False,
            "error": "SHA-256 digest mismatch. File has been tampered with or corrupted.",
            "current_hash": current_hash,
            "expected_hash": expected_hash
        }
        
    payload_to_verify = f"{expected_hash}:{file_bytes}:{ts}:{os.path.basename(model_path)}"
    key_bytes, signing_key_mode = _get_signing_key()
    computed_sig = hmac.new(key_bytes, payload_to_verify.encode("utf-8"), hashlib.sha256).hexdigest()
    
    if not hmac.compare_digest(computed_sig, expected_sig):
        return {
            "valid": False,
            "error": "HMAC signature mismatch. Invalid signing authority.",
            "current_hash": current_hash
        }
        
    return {
        "valid": True,
        "sha256": current_hash,
        "file_size_bytes": os.path.getsize(model_path),
        "signed_at": ts,
        "signed_at_iso": sig_data.get("signed_at_iso"),
        "algorithm": sig_data.get("algorithm", "HMAC-SHA256"),
        "signing_key_mode": sig_data.get("signing_key_mode", signing_key_mode),
        "metadata": sig_data.get("metadata", {})
    }
