"""
backend/dataset_intelligence.py — Automated Dataset Quality, Leakage & Pre-Flight Intelligence
Audits training datasets for schema compliance, blank targets, exact/near duplicates,
train-validation data leakage, and sequence length truncation before fine-tuning ignition.
Provides one-click auto-repair capabilities to protect weights from degradation and overfitting.
"""

import hashlib
import math
import re
from typing import Any


class DatasetIntelligence:
    """Enterprise-grade dataset validator, leakage detector, and auto-repair engine."""

    SCHEMA_PATTERNS = {
        "alpaca": {"instruction", "output"},
        "sharegpt": {"messages"},
        "conversations": {"conversations"},
        "qa": {"question", "answer"},
        "prompt_response": {"prompt", "response"},
        "prompt_completion": {"prompt", "completion"},
        "input_output": {"input", "output"},
        "chatml": {"system", "user", "assistant"},
        "text": {"text"},
    }

    @classmethod
    def _extract_nested(cls, sample: dict[str, Any]) -> dict[str, Any]:
        """Unnest samples containing dictionaries with valid instructional/conversational schemas."""
        if not isinstance(sample, dict):
            return sample
        keys = set(sample.keys())
        for req in cls.SCHEMA_PATTERNS.values():
            if req.issubset(keys):
                return sample
        if any(k in keys for k in ("messages", "conversations", "instruction", "prompt", "text", "question")):
            return sample
        for v in sample.values():
            if isinstance(v, dict):
                sub = cls._extract_nested(v)
                if any(k in sub for k in ("messages", "conversations", "instruction", "output", "prompt", "completion", "response", "question", "answer", "text")):
                    return sub
        return sample

    @classmethod
    def detect_schema(cls, sample: dict[str, Any]) -> str:
        """Detect the conversational or instructional schema of a single sample dict."""
        if not isinstance(sample, dict):
            return "unknown"
        sample = cls._extract_nested(sample)
        keys = set(sample.keys())
        for schema_name, req_keys in cls.SCHEMA_PATTERNS.items():
            if req_keys.issubset(keys):
                return schema_name
        # Fallbacks
        if "messages" in keys or "conversations" in keys:
            return "sharegpt"
        if "instruction" in keys:
            return "alpaca"
        if "prompt" in keys and "completion" in keys:
            return "prompt_completion"
        if "prompt" in keys:
            return "prompt_response"
        if "input" in keys and "output" in keys:
            return "input_output"
        if "text" in keys:
            return "text"
        return "unknown"

    @classmethod
    def normalize_sample(cls, sample: dict[str, Any], schema: str | None = None) -> tuple[str, str]:
        """Normalize any sample format into (prompt, response) tuple."""
        if not isinstance(sample, dict):
            return "", ""

        sample = cls._extract_nested(sample)

        if not schema or schema == "unknown":
            schema = cls.detect_schema(sample)

        prompt = ""
        response = ""

        if schema == "alpaca":
            instr = str(sample.get("instruction") or "").strip()
            inp = str(sample.get("input") or "").strip()
            prompt = f"{instr}\n{inp}".strip() if inp else instr
            response = str(sample.get("output") or "").strip()

        elif schema in ("sharegpt", "conversations"):
            turns = sample.get("messages") or sample.get("conversations") or []
            if isinstance(turns, list):
                prompt_turns = []
                response_turns = []
                for t in turns:
                    if isinstance(t, dict):
                        role = (t.get("role") or t.get("from") or "").lower()
                        content = str(t.get("content") or t.get("value") or "").strip()
                        if role in ("user", "human"):
                            prompt_turns.append(content)
                        elif role in ("assistant", "gpt", "bot"):
                            response_turns.append(content)
                prompt = "\n".join(prompt_turns)
                response = "\n".join(response_turns)

        elif schema == "qa":
            prompt = str(sample.get("question") or "").strip()
            response = str(sample.get("answer") or "").strip()

        elif schema in ("prompt_response", "prompt_completion"):
            prompt = str(sample.get("prompt") or "").strip()
            response = str(sample.get("completion") or sample.get("response") or "").strip()

        elif schema == "input_output":
            prompt = str(sample.get("input") or sample.get("instruction") or "").strip()
            response = str(sample.get("output") or "").strip()

        elif schema == "text":
            raw = str(sample.get("text") or "").strip()
            # Try splitting on all standard Hugging Face chat/instruction turn delimiters
            for sep in (
                "### Response:",
                "### Assistant:",
                "<|im_start|>assistant\n",
                "<|im_start|>assistant",
                "<|start_header_id|>assistant<|end_header_id|>",
                "[/INST]",
                "\nAssistant:",
                "\nAnswer:",
                "### Output:",
            ):
                if sep in raw:
                    parts = raw.split(sep, 1)
                    prompt = (
                        parts[0]
                        .replace("### Instruction:", "")
                        .replace("### Human:", "")
                        .replace("<|im_start|>user", "")
                        .replace("[INST]", "")
                        .strip()
                    )
                    response = parts[1].replace("<|im_end|>", "").replace("</s>", "").strip()
                    break
            else:
                # Raw pretraining / causal LM text column: split at midpoint word boundary so both prompt & continuation are non-empty
                if len(raw) > 20:
                    half = len(raw) // 2
                    split_idx = raw.rfind(" ", 0, half + 20)
                    if split_idx <= 0:
                        split_idx = half
                    prompt = raw[:split_idx].strip()
                    response = raw[split_idx:].strip()
                else:
                    prompt = raw
                    response = raw

        else:
            # Generic first 2 string keys
            str_vals = [str(v).strip() for v in sample.values() if isinstance(v, (str, int, float))]
            if len(str_vals) >= 2:
                prompt = str_vals[0]
                response = str_vals[1]
            elif len(str_vals) == 1:
                prompt = str_vals[0]

        return prompt, response

    @classmethod
    def estimate_tokens(cls, text: str) -> int:
        """Estimate token count using fast whitespace + punctuation heuristics."""
        if not text:
            return 0
        # Average English LLM token is ~3.8-4 characters
        # Using word + punctuation heuristic
        words = len(text.split())
        chars = len(text)
        return max(1, int(0.7 * words + 0.3 * (chars / 4.0)))

    @classmethod
    def _compute_hash(cls, prompt: str, response: str) -> str:
        """Compute stable hash for exact deduplication."""
        norm = (prompt.strip().lower() + "\n---RESPONSE---\n" + response.strip().lower()).encode("utf-8")
        return hashlib.sha256(norm).hexdigest()

    @classmethod
    def _shingles(cls, text: str, k: int = 4) -> set[str]:
        """Generate character 4-grams for robust near-duplicate Jaccard similarity."""
        cleaned = re.sub(r"\s+", " ", text.lower().strip())
        if len(cleaned) < k:
            return {cleaned} if cleaned else set()
        return {cleaned[i:i+k] for i in range(len(cleaned) - k + 1)}

    @classmethod
    def jaccard_similarity(cls, s1: set[str], s2: set[str]) -> float:
        """Compute Jaccard similarity between two shingle sets."""
        if not s1 or not s2:
            return 0.0
        intersection = len(s1.intersection(s2))
        union = len(s1.union(s2))
        return intersection / float(union) if union > 0 else 0.0

    @classmethod
    def audit_samples(
        cls,
        train_samples: list[dict[str, Any]],
        val_samples: list[dict[str, Any]] | None = None,
        max_seq_len: int = 2048,
        near_duplicate_threshold: float = 0.88,
    ) -> dict[str, Any]:
        """
        Audit training samples for schema, empty targets, duplicates, leakage, and length bounds.
        """
        total = len(train_samples)
        if total == 0:
            return {
                "status": "FAIL",
                "quality_score": 0.0,
                "total_samples": 0,
                "valid_samples": 0,
                "empty_samples": 0,
                "duplicate_samples": 0,
                "near_duplicate_samples": 0,
                "leakage_samples": 0,
                "schema": "none",
                "token_p50": 0,
                "token_p90": 0,
                "token_p99": 0,
                "max_token_len": 0,
                "truncated_count": 0,
                "issues": [{"severity": "ERROR", "code": "EMPTY_DATASET", "message": "Dataset contains 0 rows.", "fix": "Upload at least 10 valid training pairs."}],
                "repair_suggestion": "Dataset is empty.",
            }

        schema_counts: dict[str, int] = {}
        empty_indices: list[int] = []
        exact_hashes: dict[str, int] = {}
        exact_duplicate_indices: list[int] = []
        token_lengths: list[int] = []
        sample_shingles: list[tuple[int, set[str]]] = []
        near_duplicate_pairs: list[tuple[int, int, float]] = []

        # 1. Inspect training samples
        for idx, s in enumerate(train_samples):
            sc = cls.detect_schema(s)
            schema_counts[sc] = schema_counts.get(sc, 0) + 1
            prompt, response = cls.normalize_sample(s, sc)

            # Check for empty instruction or output
            if not prompt or not response:
                empty_indices.append(idx)
                token_lengths.append(0)
                continue

            # Length estimation
            tokens = cls.estimate_tokens(prompt + " " + response)
            token_lengths.append(tokens)

            # Exact duplicate check
            h = cls._compute_hash(prompt, response)
            if h in exact_hashes:
                exact_duplicate_indices.append(idx)
            else:
                exact_hashes[h] = idx
                # Only compute shingles on non-exact duplicates (limit to first 500 for speed)
                if len(sample_shingles) < 500:
                    sh = cls._shingles(prompt + " " + response)
                    sample_shingles.append((idx, sh))

        # 2. Near-duplicate check (sample-bounded O(N^2) max 500)
        n_shingles = len(sample_shingles)
        for i in range(n_shingles):
            for j in range(i + 1, min(i + 50, n_shingles)):
                sim = cls.jaccard_similarity(sample_shingles[i][1], sample_shingles[j][1])
                if sim >= near_duplicate_threshold:
                    near_duplicate_pairs.append((sample_shingles[i][0], sample_shingles[j][0], round(sim, 3)))
                    if len(near_duplicate_pairs) >= 50:
                        break
            if len(near_duplicate_pairs) >= 50:
                break

        # 3. Train-Validation Data Leakage Check
        leakage_indices: list[int] = []
        if val_samples and len(val_samples) > 0:
            train_prompt_hashes = {
                hashlib.sha256(cls.normalize_sample(s)[0].strip().lower().encode()).hexdigest()
                for s in train_samples if isinstance(s, dict)
            }
            for v_idx, vs in enumerate(val_samples):
                v_prompt, _ = cls.normalize_sample(vs)
                if v_prompt:
                    vh = hashlib.sha256(v_prompt.strip().lower().encode()).hexdigest()
                    if vh in train_prompt_hashes:
                        leakage_indices.append(v_idx)

        # 4. Length distributions
        sorted_tokens = sorted(token_lengths)
        p50 = sorted_tokens[int(0.50 * total)] if total > 0 else 0
        p90 = sorted_tokens[int(0.90 * total)] if total > 0 else 0
        p99 = sorted_tokens[int(0.99 * total)] if total > 0 else 0
        max_tok = sorted_tokens[-1] if total > 0 else 0
        truncated = sum(1 for t in token_lengths if t > max_seq_len)

        # 5. Schema consensus
        detected_schema = max(schema_counts.items(), key=lambda x: x[1])[0] if schema_counts else "unknown"

        # 6. Quality Scoring (out of 100)
        score = 100.0
        issues: list[dict[str, Any]] = []

        # Empty row penalty
        if empty_indices:
            penalty = min(40.0, (len(empty_indices) / total) * 100.0)
            score -= penalty
            issues.append({
                "severity": "ERROR" if len(empty_indices) > 5 else "WARN",
                "code": "EMPTY_SAMPLES",
                "message": f"Found {len(empty_indices)} samples with missing instruction or response targets.",
                "sample_indices": empty_indices[:10],
                "fix": "Remove or fill blank target pairs before training."
            })

        # Exact duplicate penalty
        if exact_duplicate_indices:
            penalty = min(30.0, (len(exact_duplicate_indices) / total) * 60.0)
            score -= penalty
            issues.append({
                "severity": "WARN",
                "code": "DUPLICATE_SAMPLES",
                "message": f"Found {len(exact_duplicate_indices)} exact duplicate training pairs.",
                "sample_indices": exact_duplicate_indices[:10],
                "fix": "Deduplicate samples to prevent memorization and overfitting."
            })

        # Near duplicate warning
        if near_duplicate_pairs:
            score -= min(15.0, len(near_duplicate_pairs) * 1.5)
            issues.append({
                "severity": "INFO",
                "code": "NEAR_DUPLICATES",
                "message": f"Found {len(near_duplicate_pairs)} near-duplicate sample pairs (> {int(near_duplicate_threshold*100)}% similarity).",
                "sample_indices": [p[1] for p in near_duplicate_pairs[:5]],
                "fix": "Review near-duplicates to increase dataset diversity."
            })

        # Truncation risk penalty
        if truncated > 0:
            score -= min(20.0, (truncated / total) * 40.0)
            issues.append({
                "severity": "WARN",
                "code": "TOKEN_TRUNCATION",
                "message": f"{truncated} samples exceed max sequence length ({max_seq_len} tokens) and will be truncated.",
                "fix": f"Increase max_seq_len or condense prompts with >{max_seq_len} tokens."
            })

        # Data leakage penalty
        if leakage_indices:
            score -= 25.0
            issues.append({
                "severity": "ERROR",
                "code": "DATA_LEAKAGE",
                "message": f"{len(leakage_indices)} validation prompts appear in the training split.",
                "sample_indices": leakage_indices[:10],
                "fix": "Remove overlapping samples from training to ensure honest evaluation."
            })

        score = max(0.0, min(100.0, round(score, 1)))
        status = "PASS" if score >= 80 and not any(i["severity"] == "ERROR" for i in issues) else ("BLOCKED" if any(i["severity"] == "ERROR" for i in issues) else "WARNING")

        # Repair suggestions
        repair_actions = []
        if empty_indices:
            repair_actions.append(f"Strip {len(empty_indices)} empty rows")
        if exact_duplicate_indices:
            repair_actions.append(f"Deduplicate {len(exact_duplicate_indices)} redundant rows")
        if leakage_indices:
            repair_actions.append(f"Purge {len(leakage_indices)} leaked validation samples")

        repair_suggestion = "; ".join(repair_actions) if repair_actions else "Dataset is healthy and ready for fine-tuning."

        return {
            "status": status,
            "quality_score": score,
            "total_samples": total,
            "valid_samples": total - len(empty_indices) - len(exact_duplicate_indices),
            "empty_samples": len(empty_indices),
            "duplicate_samples": len(exact_duplicate_indices),
            "near_duplicate_samples": len(near_duplicate_pairs),
            "leakage_samples": len(leakage_indices),
            "schema": detected_schema,
            "token_p50": p50,
            "token_p90": p90,
            "token_p99": p99,
            "max_token_len": max_tok,
            "truncated_count": truncated,
            "issues": issues,
            "repair_suggestion": repair_suggestion,
        }

    @classmethod
    def auto_repair(
        cls,
        samples: list[dict[str, Any]],
        strip_empty: bool = True,
        deduplicate: bool = True,
        val_samples: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        """
        Produce a clean, sanitized copy of dataset samples.
        """
        repaired: list[dict[str, Any]] = []
        seen_hashes: set[str] = set()
        val_prompt_hashes: set[str] = set()

        if val_samples:
            for vs in val_samples:
                vp, _ = cls.normalize_sample(vs)
                if vp:
                    val_prompt_hashes.add(hashlib.sha256(vp.strip().lower().encode()).hexdigest())

        for s in samples:
            if not isinstance(s, dict):
                continue
            prompt, response = cls.normalize_sample(s)

            # 1. Strip empty
            if strip_empty and (not prompt.strip() or not response.strip()):
                continue

            # 2. Purge leakage
            if val_prompt_hashes:
                ph = hashlib.sha256(prompt.strip().lower().encode()).hexdigest()
                if ph in val_prompt_hashes:
                    continue

            # 3. Deduplicate
            if deduplicate:
                h = cls._compute_hash(prompt, response)
                if h in seen_hashes:
                    continue
                seen_hashes.add(h)

            repaired.append(s)

        return repaired

    _SECRET_PATTERNS = (
        ("hf_token", re.compile(r"\bhf_[A-Za-z0-9]{16,}\b")),
        ("openai_key", re.compile(r"\bsk-(?:proj-|svcacct-|admin-)?[A-Za-z0-9_-]{20,}\b")),
        ("kaggle_key", re.compile(r"\bKGAT_[A-Za-z0-9]{16,}\b")),
        ("github_token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b")),
        ("aws_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
        ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b")),
        ("private_key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----")),
    )

    _PLACEHOLDER_SET = frozenset({
        "test", "testing", "asdf", "asdfgh", "qwerty", "lorem ipsum", "foo", "bar",
        "foo bar", "baz", "na", "n/a", "null", "nan", "none", "todo", "tbd",
        "sample", "hello", "hello world", "dummy", "placeholder", "xxx", "zzz",
        "123", "1234", "12345", "123456",
    })

    _PROMO_SPAM_RE = re.compile(
        r"\b(buy\s+cheap|click\s+here|free\s+crypto|guaranteed\s+profit|online\s+casino|"
        r"whatsapp\s+me|telegram\s*@|subscribe\s+now|discount\s+code|earn\s+money\s+fast|"
        r"claim\s+your\s+prize|limited\s+time\s+offer|100%\s+guaranteed\s+returns|work\s+from\s+home\s+\$)\b",
        re.IGNORECASE,
    )

    _XSS_SQLI_RE = re.compile(
        r"(<\s*script\b|javascript\s*:|on(?:error|load|click|mouseover)\s*=|"
        r"\bunion\s+all\s+select\b|\bunion\s+select\b|\bdrop\s+table\b|\bdelete\s+from\b\s+\w+\s*;)",
        re.IGNORECASE,
    )

    _URL_RE = re.compile(r"https?://[^\s<>\"']+", re.IGNORECASE)
    _HTML_TAG_RE = re.compile(r"</?[a-zA-Z][a-zA-Z0-9]*(?:\s[^>]*)?>")
    _CHAR_REPEAT_RE = re.compile(r"(.)\1{7,}")
    _CONSONANT_SMASH_RE = re.compile(r"[bcdfghjklmnpqrstvwxyz]{9,}", re.IGNORECASE)

    @staticmethod
    def _shannon_entropy(text: str) -> float:
        """Compute Shannon character entropy in bits per character."""
        if not text:
            return 0.0
        counts: dict[str, int] = {}
        for ch in text:
            counts[ch] = counts.get(ch, 0) + 1
        n = float(len(text))
        return -sum((c / n) * math.log2(c / n) for c in counts.values())

    @classmethod
    def _scrub_secrets(cls, text: str) -> tuple[str, dict[str, int]]:
        """Redact exposed API keys, cloud tokens, and private key blocks."""
        out = text or ""
        counts: dict[str, int] = {}
        for name, rx in cls._SECRET_PATTERNS:
            out, n = rx.subn("[REDACTED_SECRET]", out)
            if n:
                counts[name] = counts.get(name, 0) + n
        return out, counts

    @classmethod
    def _detect_spam_or_wrong_data(
        cls,
        prompt: str,
        response: str,
        policy: dict[str, Any] | None = None,
    ) -> tuple[bool, str, str]:
        """Detect spam, gibberish, placeholders, XSS/SQLi payloads, and domain-mismatched rows."""
        p_cfg = policy or {}
        min_p = max(1, int(p_cfg.get("min_prompt_chars", 8)))
        min_r = max(1, int(p_cfg.get("min_output_chars", 12)))
        max_chars = max(500, int(p_cfg.get("max_chars", 16000)))
        block_xss = bool(p_cfg.get("block_html_xss", True))
        req_kws = [str(k).strip().lower() for k in (p_cfg.get("required_keywords") or []) if str(k).strip()]
        blk_kws = [str(k).strip().lower() for k in (p_cfg.get("blocked_keywords") or []) if str(k).strip()]

        p_clean = (prompt or "").strip()
        r_clean = (response or "").strip()
        combined = f"{p_clean}\n{r_clean}"
        combined_low = combined.lower()

        if len(p_clean) < min_p or len(r_clean) < min_r:
            return True, "wrong_data_too_short", f"Prompt ({len(p_clean)} chars) or output ({len(r_clean)} chars) below minimum length ({min_p}/{min_r})."
        if len(p_clean) > max_chars or len(r_clean) > max_chars:
            return True, "wrong_data_oversized", f"Row exceeds maximum {max_chars} character limit."

        # Placeholder / dummy text check
        for label, txt in (("prompt", p_clean), ("output", r_clean)):
            norm = re.sub(r"[^a-z0-9/\s]", "", txt.lower()).strip()
            if norm in cls._PLACEHOLDER_SET or (len(txt) < 200 and "lorem ipsum" in txt.lower()):
                return True, "spam_placeholder", f"Dummy placeholder text detected in {label}."

        # XSS / SQLi / heavy HTML dump check
        if block_xss:
            if cls._XSS_SQLI_RE.search(combined):
                return True, "xss_sqli_blocked", "XSS script or SQL injection pattern detected."
            html_hits = cls._HTML_TAG_RE.findall(combined)
            if len(html_hits) >= 4:
                tag_chars = sum(len(t) for t in html_hits)
                if tag_chars / max(1, len(combined)) > 0.25:
                    return True, "xss_html_dump", "Excessive HTML markup density (>25%) indicates scraped web boilerplate."

        # Promotional / crypto / phishing spam
        urls = cls._URL_RE.findall(combined)
        if cls._PROMO_SPAM_RE.search(combined) or (len(urls) >= 2 and len(combined) < 400) or (len(urls) >= 4):
            return True, "spam_promotional", "Promotional spam pattern or excessive URLs detected."

        # Character repeat, word-loop, entropy, and keyboard-smash gibberish
        no_urls = cls._URL_RE.sub(" ", combined)
        for label, txt in (("prompt", p_clean), ("output", r_clean)):
            if cls._CHAR_REPEAT_RE.search(txt):
                return True, "spam_char_repeat", f"Repeated character flooding detected in {label}."
            if cls._CONSONANT_SMASH_RE.search(cls._URL_RE.sub(" ", txt)):
                return True, "gibberish_keyboard_smash", f"Long unpronounceable consonant run detected in {label}."
            if len(txt) >= 20 and cls._shannon_entropy(txt) < 2.2:
                return True, "gibberish_low_entropy", f"Low Shannon entropy (<2.2 bits) detected in {label}."
            if len(txt) >= 16:
                alnum_ratio = sum(1 for c in txt if c.isalnum()) / float(len(txt))
                if alnum_ratio < 0.40:
                    return True, "gibberish_symbol_noise", f"Excessive non-alphanumeric symbol noise ({int((1-alnum_ratio)*100)}%) in {label}."
            words = re.findall(r"[a-zA-Z0-9']+", txt.lower())
            if len(words) >= 6:
                freq: dict[str, int] = {}
                for w in words:
                    freq[w] = freq.get(w, 0) + 1
                max_freq = max(freq.values()) / float(len(words))
                uniq_ratio = len(freq) / float(len(words))
                if max_freq > 0.45 or uniq_ratio < 0.30:
                    return True, "spam_word_repetition", f"Repetitive word flooding in {label} (unique ratio {uniq_ratio:.2f})."

        if not no_urls.strip():
            return True, "spam_url_only", "Row contains only URLs without training content."

        # User-configured blocked / required domain keywords (checked AFTER spam/gibberish so bad rows cannot hide behind keyword_filtered)
        for kw in blk_kws:
            if kw in combined_low:
                return True, "keyword_blocked", f"Blocked keyword '{kw}' matched."
        if req_kws and not any(kw in combined_low for kw in req_kws):
            return True, "keyword_missing_required", "Row does not match any required domain keyword."

        return False, "clean", ""

    @classmethod
    def auto_filter_samples(
        cls,
        samples: list[dict[str, Any]],
        strip_empty: bool = True,
        deduplicate: bool = True,
        near_deduplicate: bool = True,
        scrub_pii: bool = True,
        quarantine_injections: bool = True,
        max_seq_len: int = 2048,
        near_duplicate_threshold: float = 0.88,
        block_spam: bool = True,
        scrub_secrets: bool = True,
        block_html_xss: bool = True,
        min_prompt_chars: int = 8,
        min_output_chars: int = 12,
        min_clean_rows: int = 3,
        max_spam_ratio: float = 0.60,
        strictness: str = "standard",
        required_keywords: list[str] | None = None,
        blocked_keywords: list[str] | None = None,
    ) -> dict[str, Any]:
        """
        Comprehensive automated multi-filter firewall for manual/user uploaded datasets:
        1. Schema normalization (standardizes any format into instruction, input, output)
        2. Empty/corrupt target purging
        3. Prompt injection & adversarial token quarantine (BOTH prompt AND output)
        4. XSS / SQLi / HTML boilerplate dump blocking
        5. Anti-spam & wrong-data checks (promo/URLs, placeholders, gibberish, entropy, loops, custom keywords)
        6. Exact deduplication (SHA-256) & near-deduplication (Jaccard 4-grams)
        7. Secret token redaction + Indian DPDP Act 2025 PII redaction
        """
        try:
            from dpdp_scrub import scrub
        except ImportError:
            try:
                from backend.dpdp_scrub import scrub
            except ImportError:
                def scrub(t: str) -> tuple[str, dict[str, int]]:
                    return t, {}
        try:
            from prompt_injection_guard import PromptInjectionGuard
        except ImportError:
            try:
                from backend.prompt_injection_guard import PromptInjectionGuard
            except ImportError:
                PromptInjectionGuard = None

        mode = str(strictness or "standard").strip().lower()
        if mode == "strict":
            min_prompt_chars = max(min_prompt_chars, 12)
            min_output_chars = max(min_output_chars, 24)
            near_duplicate_threshold = min(near_duplicate_threshold, 0.80)
            max_spam_ratio = min(max_spam_ratio, 0.40)
            min_clean_rows = max(min_clean_rows, 5)
        elif mode == "lenient":
            min_prompt_chars = min(min_prompt_chars, 4)
            min_output_chars = min(min_output_chars, 6)
            near_duplicate_threshold = max(near_duplicate_threshold, 0.94)
            max_spam_ratio = max(max_spam_ratio, 0.75)

        total_input = len(samples)
        if total_input == 0:
            return {
                "status": "BLOCKED",
                "blocked_training": True,
                "block_reason": "Dataset contains 0 rows.",
                "clean_samples": [],
                "clean_count": 0,
                "rejected_count": 0,
                "original_count": 0,
                "stats": {
                    "empty_removed": 0,
                    "spam_blocked": 0,
                    "gibberish_blocked": 0,
                    "xss_sqli_blocked": 0,
                    "wrong_data_blocked": 0,
                    "keyword_filtered": 0,
                    "exact_duplicates_removed": 0,
                    "near_duplicates_removed": 0,
                    "pii_tokens_scrubbed": 0,
                    "secrets_scrubbed": 0,
                    "injections_quarantined": 0,
                    "truncated_count": 0,
                },
                "quality_score": 0.0,
                "detected_schema": "none",
                "preview_clean_samples": [],
                "rejected_rows": [],
            }

        schema_counts: dict[str, int] = {}
        for s in samples[:20]:
            if isinstance(s, dict):
                sc = cls.detect_schema(s)
                schema_counts[sc] = schema_counts.get(sc, 0) + 1
        detected_schema = max(schema_counts.items(), key=lambda x: x[1])[0] if schema_counts else "alpaca"

        clean_samples: list[dict[str, Any]] = []
        rejected_rows: list[dict[str, Any]] = []
        seen_exact_hashes: set[str] = set()
        kept_shingles: list[set[str]] = []

        empty_removed = 0
        spam_blocked = 0
        gibberish_blocked = 0
        xss_sqli_blocked = 0
        wrong_data_blocked = 0
        keyword_filtered = 0
        exact_duplicates_removed = 0
        near_duplicates_removed = 0
        injections_quarantined = 0
        truncated_count = 0
        total_pii_tokens = 0
        secrets_scrubbed = 0
        pii_breakdown: dict[str, int] = {}

        def _record_reject(idx: int, reason_code: str, detail: str, raw_snip: str) -> None:
            if len(rejected_rows) < 50:
                rejected_rows.append({
                    "row_index": idx,
                    "reason_code": reason_code,
                    "detail": detail,
                    "snippet": (raw_snip or "")[:120],
                })

        spam_policy = {
            "min_prompt_chars": min_prompt_chars,
            "min_output_chars": min_output_chars,
            "block_html_xss": block_html_xss,
            "required_keywords": required_keywords or [],
            "blocked_keywords": blocked_keywords or [],
        }

        for row_idx, s in enumerate(samples):
            if not isinstance(s, dict):
                empty_removed += 1
                _record_reject(row_idx, "empty_or_non_object", "Row is not a JSON object.", str(s))
                continue

            sample_schema = cls.detect_schema(s) or detected_schema
            prompt, response = cls.normalize_sample(s, sample_schema)
            prompt = (prompt or "").strip()
            response = (response or "").strip()

            # 1. Empty / Corrupt filter
            if strip_empty and (not prompt or not response):
                empty_removed += 1
                _record_reject(row_idx, "empty_target", "Missing prompt/instruction or output/response.", prompt or response)
                continue

            # 2. Prompt Injection & Output Poisoning Quarantine (BOTH prompt AND response!)
            if quarantine_injections and PromptInjectionGuard:
                is_inj_p, cat_p, _ = PromptInjectionGuard.detect_injection(prompt)
                is_inj_r, cat_r, _ = PromptInjectionGuard.detect_injection(response)
                if is_inj_p or is_inj_r:
                    injections_quarantined += 1
                    which = "prompt" if is_inj_p else "output"
                    cat = cat_p if is_inj_p else cat_r
                    _record_reject(row_idx, f"injection_{cat}", f"Adversarial/poison pattern in {which}: {cat}", f"{prompt} | {response}")
                    continue

            # 3. Anti-Spam, Gibberish, XSS/SQLi & Wrong-Data Guard
            if block_spam:
                is_bad, bad_code, bad_detail = cls._detect_spam_or_wrong_data(prompt, response, spam_policy)
                if is_bad:
                    if bad_code.startswith("xss_"):
                        xss_sqli_blocked += 1
                    elif bad_code.startswith("gibberish_"):
                        gibberish_blocked += 1
                    elif bad_code.startswith("keyword_"):
                        keyword_filtered += 1
                    elif bad_code.startswith("wrong_data_"):
                        wrong_data_blocked += 1
                    else:
                        spam_blocked += 1
                    _record_reject(row_idx, bad_code, bad_detail, f"{prompt} | {response}")
                    continue

            # 4. Length check & safe truncation cap
            tok_est = cls.estimate_tokens(prompt + " " + response)
            if tok_est > max_seq_len:
                truncated_count += 1
                char_limit = max_seq_len * 4
                response = response[:char_limit]

            # 5. Exact deduplication
            if deduplicate:
                h = cls._compute_hash(prompt, response)
                if h in seen_exact_hashes:
                    exact_duplicates_removed += 1
                    _record_reject(row_idx, "exact_duplicate", "Exact duplicate of an earlier row.", prompt)
                    continue
                seen_exact_hashes.add(h)

            # 6. Near-deduplication
            if near_deduplicate:
                sh = cls._shingles(prompt + " " + response)
                is_near_dup = False
                for prev_sh in kept_shingles[-150:]:
                    if cls.jaccard_similarity(sh, prev_sh) >= near_duplicate_threshold:
                        is_near_dup = True
                        break
                if is_near_dup:
                    near_duplicates_removed += 1
                    _record_reject(row_idx, "near_duplicate", f"Near-duplicate (>={int(near_duplicate_threshold*100)}% 4-gram Jaccard similarity).", prompt)
                    continue
                kept_shingles.append(sh)

            # 7. Secret Token Redaction
            if scrub_secrets:
                prompt, sec_p = cls._scrub_secrets(prompt)
                response, sec_r = cls._scrub_secrets(response)
                secrets_scrubbed += sum(sec_p.values()) + sum(sec_r.values())

            # 8. DPDP 2025 PII Redaction
            if scrub_pii:
                scrubbed_p, counts_p = scrub(prompt)
                scrubbed_r, counts_r = scrub(response)
                prompt = scrubbed_p
                response = scrubbed_r
                for k, v in counts_p.items():
                    pii_breakdown[k] = pii_breakdown.get(k, 0) + v
                    total_pii_tokens += v
                for k, v in counts_r.items():
                    pii_breakdown[k] = pii_breakdown.get(k, 0) + v
                    total_pii_tokens += v

            # 9. Normalized clean SFT record
            clean_samples.append({
                "instruction": prompt,
                "input": "",
                "output": response
            })

        clean_count = len(clean_samples)
        rejected_count = total_input - clean_count
        malicious_or_bad = max(0, rejected_count - keyword_filtered)
        rejected_ratio = (malicious_or_bad / float(total_input)) if total_input > 0 else 1.0
        quality_score = round(max(0.0, min(100.0, (clean_count / total_input) * 100.0)), 1) if total_input > 0 else 0.0

        has_kw_scope = bool(required_keywords) or bool(blocked_keywords)
        effective_min_clean = 1 if (has_kw_scope and clean_count >= 1) else min_clean_rows

        blocked_training = False
        block_reason = ""
        if clean_count < effective_min_clean:
            blocked_training = True
            block_reason = f"Only {clean_count} clean rows survived filtering (minimum {effective_min_clean} clean rows required)."
        elif total_input >= 5 and rejected_ratio > max_spam_ratio:
            blocked_training = True
            block_reason = f"Dataset rejected: {int(rejected_ratio * 100)}% of rows flagged as spam/wrong/poisoned (limit {int(max_spam_ratio * 100)}%)."

        return {
            "status": "BLOCKED" if blocked_training else "PASS",
            "blocked_training": blocked_training,
            "block_reason": block_reason,
            "strictness": mode,
            "clean_count": clean_count,
            "rejected_count": rejected_count,
            "original_count": total_input,
            "quality_score": quality_score,
            "detected_schema": detected_schema,
            "stats": {
                "empty_removed": empty_removed,
                "spam_blocked": spam_blocked,
                "gibberish_blocked": gibberish_blocked,
                "xss_sqli_blocked": xss_sqli_blocked,
                "wrong_data_blocked": wrong_data_blocked,
                "keyword_filtered": keyword_filtered,
                "exact_duplicates_removed": exact_duplicates_removed,
                "near_duplicates_removed": near_duplicates_removed,
                "pii_tokens_scrubbed": total_pii_tokens,
                "secrets_scrubbed": secrets_scrubbed,
                "pii_breakdown": pii_breakdown,
                "injections_quarantined": injections_quarantined,
                "truncated_count": truncated_count,
            },
            "rejected_rows": rejected_rows,
            "preview_clean_samples": clean_samples[:5],
            "clean_samples": clean_samples,
        }

