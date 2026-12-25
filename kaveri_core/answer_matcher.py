"""Deterministic, zero-token line matcher and grounding check for document answers.

Finds the one row or sentence that really answers a question, so that:
  * the built-in engine returns the right row instead of a similar one,
  * a language model cannot refuse a question the document clearly answers,
  * a language model cannot return a figure the document does not contain.
"""
from __future__ import annotations

import difflib
import functools
import math
import re
from typing import Any

_WORD_RE = re.compile(r"[^\W_]+(?:-[^\W_]+)*", re.UNICODE)
_STOP = set(
    "a an the and or for of to in on at by as is are was were be been do does did you your yours our we us it its i me my "
    "can could will would should may have has had there here this that these those with from into about what which who whom "
    "how when where why if not no yes please tell give gives given get gets want need know say one any some per before after "
    "during offer offers provide provides available availability details detail info information much many long take takes "
    "included include includes required require requires "
    "kya hai hain ka ki ke ko mein se aur batao bataiye chahiye hota hoti milega milta "
    "test tests package item bring come buy use using make allow".split()
)
_PRICE = set("price prices pricing cost costs costing fee fees rate rates charge charges amount rupees rs inr kitna kitni kitne daam paisa".split())
_TIME = set("time times timing timings open opens opening close closes closing closed hour hours kab baje schedule".split())
_PRICE_COL = re.compile(r"\b(price|cost|fee|fees|rate|mrp|amount|charge|charges|tariff)\b", re.I)
_MONEY = re.compile(r"(?:₹|\brs\.?|\binr\b|\$|€|£)\s*\d|\d[\d,]*\s*(?:rupees|inr)\b", re.I)
_CLOCK = re.compile(r"\b\d{1,2}(?::\d{2})?\s*(?:am|pm)\b", re.I)
_NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")
_VALUE_Q = set("maximum max minimum min limit threshold rate percentage percent penalty fine compensation deduction amount population".split())
_SOFT = set("maximum max minimum min limit threshold allowed total required person people".split())
_VALUE = re.compile(r"\d|\b(?:lakhs?|crores?|per\s*cent|percent|hundred|thousand|million|(?:one|two|three|six|twelve|thirty|sixty|ninety)\s+(?:days?|months?|years?))\b", re.I)
_QUANTITY = re.compile(
    r"\d\s*(?:%|per\s*cent|percent|days?\b|months?\b|years?\b|lakhs?\b|crores?\b)|"
    r"\b(?:[a-z]+\s+(?:lakh|crore|thousand|hundred)|[a-z-]+\s+(?:rupees|per\s*cent|percent|months))\b", re.I)
_DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
_DAY_RANGE = re.compile(r"\b(" + "|".join(_DAYS) + r")\s*(?:to|-|–|till|until)\s*(" + "|".join(_DAYS) + r")\b", re.I)
_HEADER = re.compile(r"^\[(?:Sheet|Table|Page)\b.*\]$")
_OVERVIEW_RE = re.compile(
    r"\b(?:list\s+all|all\s+(?:packages?|courses?|batches?|plans?|tests?|items?|prices?|services?|options?)|"
    r"what\s+(?:packages?|courses?|batches?|plans?|tests?|services?|options?)\s+(?:do\s+you\s+offer|are\s+(?:available|offered|listed|there))|"
    r"what\s+do\s+you\s+offer|summari[sz]e|summary|overview|what\s+is\s+in\s+this)\b",
    re.I,
)
_SYNONYM_GROUPS: tuple[frozenset[str], ...] = (
    frozenset({"receive", "received", "deliver", "delivered", "delivery", "send", "sent", "dispatch"}),
    frozenset({"turnaround", "duration", "hours", "hour"}),
    frozenset({"time", "timing", "timings", "schedule", "open", "opens", "opening", "close", "closing"}),
    frozenset({"cancel", "cancelled", "cancellation", "refund", "refunds"}),
    frozenset({"waiver", "discount", "scholarship"}),
    frozenset({"doorstep", "pickup", "home", "collection"}),
    frozenset({"kid", "kids", "child", "children"}),
)
_COSTS_SENTENCE = re.compile(r"^((?:a|an|the)\s+)?(.{3,60}?)\s+(costs?|starts?\s+(?:at|from))\s", re.I)
_CONTACT_WORDS = frozenset({"contact", "phone", "mobile", "number", "email", "reception", "desk", "helpline", "call", "pan"})
_ABBREV_END = re.compile(r"(?:\b(?:rs|dr|mr|mrs|ms|no|sr|jr|prof|st|vs|etc|sec|cent|e\.g|i\.e)|^\d+|\s\d+)\.$", re.I)
_REDACTED_ONLY_RE = re.compile(r"\[REDACTED_[A-Z0-9_]+\]")


def is_overview_query(question: str) -> bool:
    return bool(_OVERVIEW_RE.search(str(question or "")))


def _wants_contact(question: str) -> bool:
    return bool(set(_words(question)) & _CONTACT_WORDS)


def _split_sentences(line: str) -> list[str]:
    if " | " in line or (len(line) <= 400 and re.match(r"(?:[-*•]|\d+[.)])\s", line)):
        return [line]  # a table row or list item is one fact: keep its price and timing together
    parts = re.split(r"(?<=[.!?])\s+", line)
    merged: list[str] = []
    for part in parts:
        p = part.strip()
        if not p:
            continue
        if merged and _ABBREV_END.search(merged[-1]):
            merged[-1] = merged[-1] + " " + p
        else:
            merged.append(p)
    return merged


def _is_redacted_only(val: str) -> bool:
    cleaned = _REDACTED_ONLY_RE.sub("", str(val or ""))
    return not re.sub(r"[\s,;:|/+-]+", "", cleaned)


@functools.lru_cache(maxsize=50_000)
def _stem(w: str) -> str:
    for suf in ("ations", "ation", "ions", "ion", "ings", "ing", "ers", "er", "ies", "es", "ed", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            w = w[: -len(suf)]
            return w[:-1] if len(w) > 4 and w[-1] == w[-2] else w  # cancelled -> cancel
    return w[:-1] if len(w) >= 4 and w.endswith("s") and not w.endswith("ss") else w


def _words(text: str) -> list[str]:
    out: list[str] = []
    for w in _WORD_RE.findall((text or "").lower()):
        out.append(w)
        if "-" in w:
            out.extend(p for p in w.split("-") if p)
            out.append(w.replace("-", ""))  # Wi-Fi -> wifi
    return out


def _same(q: str, w: str) -> bool:
    sq, sw = _stem(q), _stem(w)
    if q == w or sq == sw:
        return True
    for grp in _SYNONYM_GROUPS:
        if (q in grp or sq in grp) and (w in grp or sw in grp):
            return True
    if q.isdigit() or w.isdigit() or q[0] != w[0]:
        return False
    # Tolerate small typing mistakes only in longer words ("tyroid" -> "thyroid").
    return min(len(q), len(w)) >= 5 and abs(len(q) - len(w)) <= 2 and difflib.SequenceMatcher(None, q, w).ratio() >= 0.83


def _line_words(line: str) -> set[str]:
    words = set(_words(line))
    for a, b in _DAY_RANGE.findall(line):
        i, j = _DAYS.index(a.lower()), _DAYS.index(b.lower())
        words.update(_DAYS[i:j + 1] if i <= j else _DAYS[i:] + _DAYS[:j + 1])
    return words


def _cells(line: str) -> list[tuple[str, str]]:
    if " | " not in line:
        return []
    return [(h.strip(), v.strip()) for h, sep, v in (c.partition(": ") for c in line.split(" | ")) if sep]


def _unwrap(text: str) -> str:
    """Rejoin sentences that a PDF wrapped onto the next line."""
    out: list[str] = []
    for ln in text.splitlines():
        s = ln.strip()
        prev = out[-1] if out else ""
        wrapped = (
            len(prev) >= 60 and " | " not in prev and " | " not in s and not _HEADER.match(prev)
            and prev[-1] not in ".!?:;" and s and not re.match(r"(?:[-*•\[]|\d+[.)]\s)", s)
        )
        if wrapped:
            out[-1] = f"{prev} {s}"
        else:
            out.append(s)
    return "\n".join(out)


def _lines(passages: list[dict[str, Any]]) -> list[tuple[int, str]]:
    out: list[tuple[int, str]] = []
    seen: set[str] = set()
    for p in passages:
        for block in re.split(r"(?:\r?\n)+", _unwrap(str(p.get("text") or ""))):
            b = block.strip()
            if not b:
                continue
            for raw in _split_sentences(b):
                ln = raw.strip()
                if len(ln) < 4 or _HEADER.match(ln) or ln.lower() in seen:
                    continue
                seen.add(ln.lower())
                out.append((int(p["n"]), ln))
    # Overlapping chunks can hold a cut copy of the same sentence; keep only the full one.
    out = [
        x for x in out
        if not any(
            len(y[1]) > len(x[1])
            and (y[1].startswith(x[1]) or (len(x[1]) >= 18 and x[1] in y[1]))
            for y in out
        )
    ]
    return out


def _best_lines_single(question: str, passages: list[dict[str, Any]]) -> list[tuple[int, str]]:
    """Return the best supporting lines as (passage number, line), or [] when nothing supports an answer."""
    q_words = list(dict.fromkeys(_words(question)))
    wants_price = any(w in _PRICE for w in q_words) or "how much" in question.lower()
    wants_time = any(w in _TIME for w in q_words)
    lines = _lines(passages)
    if not lines:
        return []
    # Column names repeat on every row, so only cell values may identify a row.
    values = [" ".join(v for _, v in _cells(ln)) or ln for _, ln in lines]
    vocab = [_line_words(v) for v in values]
    known = set().union(*vocab)
    heads = {w for _, ln in lines for h, _ in _cells(ln) for w in _words(h)}
    if heads:
        # The table title and file name describe every row ("population.csv"), so they never pick one.
        for p in passages:
            first = str(p.get("text") or "").split("\n", 1)[0]
            heads.update(_words(str(p.get("doc") or "").replace("_", " ")))
            if _HEADER.match(first):
                heads.update(_words(first.replace("_", " ")))
    # "make up" written as two words still means "makeup" in the document.
    for a, b in zip(q_words, q_words[1:]):
        if a + b in known and a in q_words and b in q_words:
            q_words = [a + b if w == a else w for w in q_words if w != b]
    subject = [
        w for w in q_words
        if (len(w) >= 2 or w.isdigit()) and w not in _STOP and w not in _PRICE and w not in _TIME
        and (any(_same(w, k) for k in known) or not any(_same(w, h) for h in heads))
    ]
    if not subject:
        rx = _MONEY if wants_price else (_CLOCK if wants_time else None)
        return [x for x in lines if rx and rx.search(x[1])][:4]

    def _strength(q: str, ws: set[str]) -> float:
        # An exact word beats a near one, so "India" does not tie with "Indian Ocean".
        return 1.0 if q in ws else (0.85 if any(_same(q, w) for w in ws) else 0.0)

    hits = [{q: s for q in subject if (s := _strength(q, ws))} for ws in vocab]
    n = len(lines)
    weight = {
        q: math.log(1.0 + n / (0.5 + sum(q in h for h in hits))) * (0.4 if q in _SOFT else 1.0) for q in subject
    }
    total = sum(weight.values())
    asked = set(q_words)
    wants_value = wants_price or bool(asked & _VALUE_Q) or bool(re.search(r"\bhow (?:many|much|long)\b", question, re.I))
    scored: list[tuple[float, int]] = []
    for i, (num, ln) in enumerate(lines):
        direct = sum(weight[q] * s for q, s in hits[i].items()) / total
        cells = _cells(ln)
        if cells:
            if direct < 0.5:
                continue
            score = direct
            label = set(_words(cells[0][1]))
            score += 0.25 * sum(weight[q] for q in hits[i] if any(_same(q, w) for w in label)) / total
        else:
            # A sentence is read with its heading and neighbours, as a person would read it.
            near: set[str] = set()
            for k in (i - 2, i - 1, i + 1):
                if 0 <= k < n and lines[k][0] == num and not _cells(lines[k][1]):
                    near.update(hits[k])
            context = sum(weight[q] for q in near if q not in hits[i]) / total
            score = direct + 0.6 * context
            if direct < 0.25 or score < 0.5:
                continue
            if not {w for w in vocab[i] if w not in _STOP and len(w) > 2 and not any(_same(w, q) for q in asked)}:
                continue  # a bare heading only repeats the question
            if wants_value:
                # A real quantity ("$6,000", "18%", "72 months") answers better than any stray digit ("age 65").
                score += 0.2 if _MONEY.search(ln) or _QUANTITY.search(ln) else (0.0 if _VALUE.search(ln) else -0.25)
                if score < 0.5:
                    continue
        if wants_price and _MONEY.search(ln):
            score += 0.15
        if wants_time and _CLOCK.search(ln):
            score += 0.15
        scored.append((score, i))
    if not scored:
        return []
    top = max(s for s, _ in scored)
    return [lines[i] for s, i in sorted(scored, key=lambda x: (-x[0], x[1])) if s >= top - 0.02][:3]


def best_lines(question: str, passages: list[dict[str, Any]]) -> list[tuple[int, str]]:
    whole = _best_lines_single(question, passages)
    if re.search(r"\band\b", str(question or ""), re.I):
        halves = [h.strip() for h in re.split(r"\band\b", str(question or ""), maxsplit=1, flags=re.I) if h.strip()]
        if len(halves) == 2 and all(len(_words(h)) >= 2 for h in halves):
            if whole:
                h2_terms = [w for w in _words(halves[1]) if len(w) >= 2 and w not in _STOP and w not in _PRICE and w not in _TIME]
                top_words = _line_words(whole[0][1])
                if h2_terms and all(any(_same(t, w) for w in top_words) for t in h2_terms):
                    return whole
            m1 = _best_lines_single(halves[0], passages)
            m2 = _best_lines_single(halves[1], passages)
            if m1 and m2 and m1[0][1].lower() != m2[0][1].lower():
                merged: list[tuple[int, str]] = []
                seen: set[str] = set()
                for item in (m1[:2] + m2[:2]):
                    k = item[1].lower()
                    if k not in seen:
                        seen.add(k)
                        merged.append(item)
                    if len(merged) >= 3:
                        break
                return merged
    return whole


def phrase(question: str, line: str) -> str:
    """Word a table row cleanly; strip redacted-only contact columns unless asked."""
    cells = _cells(line)
    if len(cells) < 2:
        return line
    # A question/answer row already holds the wording the owner wrote: reply with that, not with the question again.
    if cells[0][0].lower() in ("question", "q", "faq"):
        written = next((v for h, v in cells[1:] if h.lower() in ("answer", "a", "reply", "response")), "")
        if written:
            return written
    wants_contact = _wants_contact(question)
    clean_cells = [cells[0]] + [
        (h, v) for h, v in cells[1:]
        if wants_contact or not _is_redacted_only(v)
    ]
    if len(clean_cells) < 2:
        clean_cells = cells
    name = clean_cells[0][1]
    asked = _words(question)
    wants_price = any(w in _PRICE for w in asked) or "how much" in question.lower()
    if is_overview_query(question):
        return f"{name} — " + " · ".join(f"{h}: {v}" for h, v in clean_cells[1:])
    named_cols: list[tuple[str, str]] = [
        (h, v) for h, v in clean_cells[1:]
        if any(_same(q, w) for q in asked for w in _words(h))
    ]
    selected: list[tuple[str, str]] = []
    if wants_price:
        for h, v in clean_cells[1:]:
            if _PRICE_COL.search(h):
                selected.append((h, v))
                break
    for item in named_cols:
        if item not in selected:
            selected.append(item)
    if len(selected) >= 2:
        return f"{name} — " + " · ".join(f"{h}: {v}" for h, v in selected)
    if len(selected) == 1:
        head, val = selected[0]
        if named_cols and selected[0] in named_cols:
            return f"{name} — {head}: {val}"
        if wants_price and _PRICE_COL.search(head):
            unit = f" ({head})" if not _MONEY.search(val) else ""
            return f"The price of {name} is {val}{unit}."
        return f"{name} — {head}: {val}"
    return f"{name} — " + "; ".join(f"{h}: {v}" for h, v in clean_cells[1:])


def answer(question: str, passages: list[dict[str, Any]]) -> tuple[str, list[int]] | None:
    if is_overview_query(question):
        lines = _lines(passages)
        if not lines:
            return None
        q_words = _words(question)
        if any(w in _PRICE for w in q_words):
            price_col_rows = [x for x in lines if any(_PRICE_COL.search(h) for h, _ in _cells(x[1]))]
            priced = price_col_rows or [x for x in lines if _MONEY.search(x[1])]
            picked = (priced or lines)[:8]
        else:
            picked = lines[:6]
        return "\n".join(f"{phrase(question, ln)} [{n}]" for n, ln in picked), sorted({n for n, _ in picked})
    found = best_lines(question, passages)
    if not found:
        return None
    return "\n".join(f"{phrase(question, ln)} [{n}]" for n, ln in found), sorted({n for n, _ in found})


def suggest_questions(chunks: list[str]) -> list[dict[str, str]]:
    """Derive up to 3 real suggested questions strictly from indexed document chunks."""
    passages = [{"n": i + 1, "text": str(c or "")} for i, c in enumerate((chunks or [])[:4]) if str(c or "").strip()]
    lines = _lines(passages)
    if not lines:
        return []
    out: list[dict[str, str]] = []
    table_rows = [(n, ln, _cells(ln)) for n, ln in lines]
    structured = [r for r in table_rows if len(r[2]) >= 2]
    if structured:
        priced_row = next((r for r in structured if any(_PRICE_COL.search(h) for h, _ in r[2][1:])), None)
        first = priced_row or structured[0]
        row_name = re.sub(r"\s+", " ", first[2][0][1]).strip()
        if row_name and not _is_redacted_only(row_name):
            short = row_name if len(row_name) <= 34 else row_name[:31].rstrip() + "..."
            if priced_row is not None:
                out.append({"q": f"How much is {row_name}?", "label": f"Ask price: {short}"})
            else:
                out.append({"q": f"Tell me about {row_name}", "label": f"Ask about {short}"})
        if priced_row is not None:
            out.append({"q": "List all items and prices", "label": "List all items & prices"})
        else:
            out.append({"q": "Summarize all items in this document", "label": "Summarize all items"})
    else:
        priced = next((m for _, ln in lines if _MONEY.search(ln) and (m := _COSTS_SENTENCE.match(ln))), None)
        headed = next((ln for _, ln in lines if len(ln) >= 16 and ":" in ln and not _is_redacted_only(ln)), "")
        head = re.sub(r"^(?:[-*•]|\d+[.)])\s*", "", headed.split(":", 1)[0].strip()).strip()
        if priced:
            article, thing = (priced[1] or "").lower(), priced[2]
            out.append({"q": f"How much is {article}{thing[0].lower() + thing[1:]}?", "label": f"Ask price: {thing[:34]}"})
        elif 4 <= len(head) <= 48 and not _is_redacted_only(head):
            question = f"How much is {head}?" if _MONEY.search(headed) else f"Tell me about {head}"
            out.append({"q": question, "label": f"Ask about {head[:34]}"})
        out.append({"q": "Summarize the key policies and details", "label": "Summarize key details"})
    out.append({"q": "Do you accept Bitcoin or cryptocurrency payments?", "label": "Test zero-hallucination refusal"})
    return out[:3]


def _numbers(text: str) -> set[str]:
    return {m.replace(",", "").rstrip(".") for m in _NUM.findall(re.sub(r"\[\d+\]", " ", text or ""))}


def is_supported(question: str, reply: str, passages: list[dict[str, Any]]) -> bool:
    """False when a reply contains a figure or currency that the document does not support."""
    source = "\n".join(str(p.get("text") or "") for p in passages)
    said = _numbers(reply) - _numbers(question)
    if said - _numbers(source):
        return False
    if any(sym in reply and sym not in source for sym in "$€£"):
        return False
    # For a price question the figure must come from the matching row, not a neighbouring one.
    if any(w in _PRICE for w in _words(question)) or "how much" in question.lower():
        rows = [ln for _, ln in best_lines(question, passages)]
        if rows and said and not said & set().union(*(_numbers(r) for r in rows)):
            return False
    return True
