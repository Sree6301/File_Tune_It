"""Shared safetensors/adapter validation (kept identical to the copy in main.py; a test enforces that)."""
import json
import os

_ST_DTYPE_BYTES = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1,
                   "F8_E4M3": 1, "F8_E5M2": 1}


def validate_weight_dir(path):
    """Return (ok, reason, stats) for a folder about to be stored/published as model weights.

    Checks, per .safetensors file: header parses; tensor table is consistent with the file size;
    each tensor's byte length equals dtype size x product(shape); float tensors contain no NaN/Inf
    (full check when numpy is available, else reported as skipped). If adapter_config.json is
    present it must declare peft_type and r>0, and the file must hold matching lora_A/lora_B
    tensors with non-zero B (LoRA's untrained state is B == 0).
    """
    import struct
    try:
        if not path or not os.path.isdir(path):
            return False, "weights directory is missing", {}
        files = sorted(f for f in os.listdir(path) if f.endswith(".safetensors"))
        if not files:
            return False, "no .safetensors weight files found", {}
        try:
            import numpy as _np
        except Exception:
            _np = None
        adapter_cfg = os.path.join(path, "adapter_config.json")
        is_adapter = os.path.isfile(adapter_cfg)
        if is_adapter:
            try:
                with open(adapter_cfg, "r", encoding="utf-8") as fh:
                    ac = json.load(fh)
            except Exception:
                return False, "adapter_config.json is not valid JSON", {}
            if not ac.get("peft_type") or not isinstance(ac.get("r", 0), int) or ac.get("r", 0) <= 0:
                return False, "adapter_config.json must declare peft_type and r > 0", {}
        n_tensors = total = 0
        n_a = n_b = 0
        finite = "skipped_no_numpy" if _np is None else "checked"
        for fn in files:
            fp = os.path.join(path, fn)
            size = os.path.getsize(fp)
            if size < 16:
                return False, f"{fn} is empty or truncated", {}
            with open(fp, "rb") as fh:
                hlen = struct.unpack("<Q", fh.read(8))[0]
                if hlen <= 0 or hlen > 100 * 1024 * 1024 or 8 + hlen > size:
                    return False, f"{fn} has an invalid safetensors header", {}
                hdr = json.loads(fh.read(hlen).decode("utf-8"))
                tensors = {k: v for k, v in hdr.items() if k != "__metadata__"}
                if not tensors:
                    return False, f"{fn} contains no tensors", {}
                end = 0
                for k, v in tensors.items():
                    off = v.get("data_offsets") if isinstance(v, dict) else None
                    if not (isinstance(off, list) and len(off) == 2 and 0 <= off[0] <= off[1]):
                        return False, f"{fn} has a malformed tensor table", {}
                    end = max(end, off[1])
                    dt, shp = v.get("dtype"), v.get("shape")
                    if dt in _ST_DTYPE_BYTES and isinstance(shp, list):
                        cnt = 1
                        for d in shp:
                            cnt *= int(d)
                        if cnt * _ST_DTYPE_BYTES[dt] != off[1] - off[0]:
                            return False, f"tensor '{k}' in {fn} has a shape that does not match its data", {}
                if 8 + hlen + end != size:
                    return False, f"{fn} does not match its tensor table (truncated or corrupt)", {}
                lora_b_seen_nonzero = False
                for k, v in tensors.items():
                    a0, z0 = v["data_offsets"]
                    is_b = "lora_B" in k
                    n_a += 1 if "lora_A" in k else 0
                    n_b += 1 if is_b else 0
                    need_float = _np is not None and v.get("dtype") in ("F32", "F16", "BF16", "F64") and z0 > a0
                    if not (is_b or need_float):
                        continue
                    fh.seek(8 + hlen + a0)
                    blob = fh.read(min(z0 - a0, 256 * 1024 * 1024))
                    if is_b and blob.count(0) != len(blob):
                        lora_b_seen_nonzero = True
                    if need_float:
                        dt = v["dtype"]
                        if dt == "BF16":
                            arr = _np.frombuffer(blob, dtype=_np.uint16)
                            bad = bool((((arr >> 7) & 0xFF) == 0xFF).any())
                        else:
                            arr = _np.frombuffer(blob, dtype={"F32": _np.float32, "F16": _np.float16, "F64": _np.float64}[dt])
                            bad = not bool(_np.isfinite(arr).all())
                        if bad:
                            return False, f"tensor '{k}' in {fn} contains NaN or Inf values", {}
                if n_b and not lora_b_seen_nonzero and any("lora_B" in k for k in tensors):
                    return False, f"{fn} is an untrained adapter (all LoRA B matrices are zero)", {}
            n_tensors += len(tensors)
            total += size
        if is_adapter and (n_a == 0 or n_b == 0 or n_a != n_b):
            return False, f"adapter has missing or unpaired lora_A/lora_B tensors ({n_a} A, {n_b} B)", {}
        return True, "ok", {"files": len(files), "tensors": n_tensors, "bytes": total,
                            "adapter": is_adapter, "finite_check": finite}
    except Exception as exc:
        return False, f"weights could not be parsed: {str(exc)[:160]}", {}
