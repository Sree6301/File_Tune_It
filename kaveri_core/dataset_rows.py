"""Reads training data from almost any file and finds the questions and answers in it.

Rows keep the columns they had in the file, so the user can correct the choice of columns later.
Nothing is invented: a row without an answer is left out, never filled with a copy of the question.
"""
from __future__ import annotations

import bz2
import csv
import gzip
import io
import json
import lzma
import pathlib
import re
import xml.etree.ElementTree as ElementTree
import zipfile
from dataclasses import dataclass, field
from html.parser import HTMLParser
from typing import Any, Callable

MAX_ROWS = 20_000
MAX_UNPACKED_BYTES = 80 * 1024 * 1024
MAX_FILES_IN_ARCHIVE = 200
MAX_COLUMNS = 60
TEXT_PIECE_CHARS = 1200
MIN_PIECE_CHARS = 20

QUESTION_NAMES = (
    "instruction", "question", "questions", "prompt", "query", "user", "input", "human", "problem", "ask", "request",
    "customer", "message", "title", "subject", "source", "context", "q", "text",
)
ANSWER_NAMES = (
    "output", "answer", "answers", "response", "completion", "reply", "assistant", "chosen", "solution", "target",
    "gpt", "bot", "agent", "resolution", "summary", "label", "description", "content", "a",
)
CHAT_NAMES = ("messages", "conversations", "conversation", "dialogue", "dialog", "chat", "turns")
TEXT_NAMES = ("text", "content", "body", "document", "article", "passage", "paragraph", "story")
_ASKS = {"user", "human", "customer", "prompter", "question"}
_REPLIES = {"assistant", "gpt", "bot", "agent", "model", "answer"}

Row = dict[str, Any]


class UnreadableFile(ValueError):
    """The message is written for the user."""


@dataclass(frozen=True)
class Layout:
    """How to read one example out of a row."""
    kind: str  # pairs, chat or text
    question: str = ""
    answer: str = ""
    extra: str = ""  # a second question column, such as "input" next to "instruction"

    def as_dict(self) -> dict[str, str]:
        return {"kind": self.kind, "question": self.question, "answer": self.answer, "extra": self.extra}


@dataclass(frozen=True)
class Parsed:
    rows: list[Row]
    layout: Layout
    columns: list[str] = field(default_factory=list)


# ── text helpers ────────────────────────────────────────────────────────────
def _decode(data: bytes) -> str:
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return data.decode("utf-16", "replace")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1252", "replace")


def text_of(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return "" if value != value else (str(int(value)) if value.is_integer() else str(value))
    if isinstance(value, dict):
        for key in ("text", "content", "value"):
            if value.get(key):
                return text_of(value[key])
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, (list, tuple)):
        return "\n".join(t for t in (text_of(v) for v in value) if t)
    if isinstance(value, (bytes, bytearray)):
        return ""
    return str(value).strip()


_ASK_LINE = re.compile(r"(?i)(?:\d+[.)]\s*)?(?:q|question|user|customer|human)\s*\d*\s*[:.)-]\s*")
_REPLY_LINE = re.compile(r"(?i)(?:a|answer|assistant|agent|bot|reply)\s*\d*\s*[:.)-]\s*")
_MARK_CHARS = 60  # looking for a mark further into a line would make long lines very slow


def _written_pairs(text: str) -> list[Row]:
    """Pairs written as "Q: ... A: ...". Goes through the lines once, whatever the file contains."""
    pairs: list[Row] = []
    ask: list[str] = []
    reply: list[str] | None = None

    def close() -> None:
        question, answer = " ".join(" ".join(ask).split()), "\n".join(reply or []).strip()
        if question and answer:
            pairs.append({"question": question, "answer": answer})

    for raw in text.splitlines():
        line = raw.strip()
        if mark := _ASK_LINE.match(line[:_MARK_CHARS]):
            close()
            ask, reply = [line[mark.end():]], None
        elif ask and reply is None and (mark := _REPLY_LINE.match(line[:_MARK_CHARS])):
            reply = [line[mark.end():]]
        elif reply is not None:
            reply.append(line)
        elif ask:
            ask.append(line)
    close()
    return pairs


def _pieces(text: str) -> list[Row]:
    """Written questions and answers if the text has them, otherwise passages of a useful length."""
    pairs = _written_pairs(text)
    if len(pairs) >= 2:
        return pairs
    out: list[Row] = []
    current = ""
    for part in re.split(r"\n\s*\n", text.replace("\r\n", "\n")):
        part = part.strip()
        while len(part) > TEXT_PIECE_CHARS:
            cut = max(part.rfind(". ", 0, TEXT_PIECE_CHARS) + 1, part.rfind("\n", 0, TEXT_PIECE_CHARS), 0) or TEXT_PIECE_CHARS
            if current:
                out.append({"text": current})
                current = ""
            out.append({"text": part[:cut].strip()})
            part = part[cut:].strip()
        if current and len(current) + len(part) > TEXT_PIECE_CHARS:
            out.append({"text": current})
            current = part
        else:
            current = f"{current}\n\n{part}".strip()
    if current:
        out.append({"text": current})
    return [r for r in out if len(r["text"]) >= MIN_PIECE_CHARS]


def _table(lines: list[list[Any]]) -> list[Row]:
    lines = [ln for ln in lines if any(text_of(c) for c in ln)]
    if not lines:
        return []
    width = min(max(len(ln) for ln in lines), MAX_COLUMNS)
    head = [text_of(c) for c in lines[0]] + [""] * width
    known = {*QUESTION_NAMES, *ANSWER_NAMES, *CHAT_NAMES, *TEXT_NAMES}
    # The first line is a heading if it uses a usual name, or if it is much shorter than the lines below it.
    filled = [h for h in head[:width] if h]
    below = [text_of(c) for ln in lines[1:20] for c in ln[:width] if text_of(c)]
    average = sum(map(len, below)) / len(below) if below else 0
    if len(lines) == 1 and filled and all(_norm(h) in known for h in filled):
        return []  # a heading with nothing below it
    is_heading = len(lines) > 1 and len(filled) == len(set(filled)) and (
        any(_norm(h) in known or _names_a_column(h) for h in filled) or (max(map(len, filled), default=99) <= 40 and average > 1.5 * sum(map(len, filled)) / len(filled)))
    names = [h or f"column {i + 1}" for i, h in enumerate(head[:width])] if is_heading else [f"column {i + 1}" for i in range(width)]
    return [{names[i]: ln[i] for i in range(min(width, len(ln)))} for ln in lines[1 if is_heading else 0:][:MAX_ROWS]]


def _names_a_column(text: str) -> bool:
    """True for "Customer query" and "final_answer", false for a real question."""
    return len(text.split()) <= 3 and "?" not in text and any(len(n) > 3 and n in _norm(text) for n in (*QUESTION_NAMES, *ANSWER_NAMES))


def _flatten(value: Any) -> list[Row]:
    """Rows from any JSON or YAML value: a list, a list inside an object, or columns side by side."""
    if isinstance(value, list):
        if value and all(isinstance(v, dict) and ("role" in v or "from" in v) for v in value):
            return [{"messages": value}]
        if value and all(isinstance(v, list) for v in value):
            if all(v and all(isinstance(m, dict) and ("role" in m or "from" in m) for m in v) for v in value):
                return [{"messages": v} for v in value]
            return _table(value)
        out: list[Row] = []
        for v in value:
            if isinstance(v, dict):
                inner = v.get("row") if isinstance(v.get("row"), dict) else v
                if isinstance(inner.get("paragraphs"), list):  # SQuAD
                    out.extend(_squad(inner))
                else:
                    out.append(inner)
            elif text_of(v):
                out.append({"text": text_of(v)})
        return out
    if isinstance(value, dict):
        lists = {k: v for k, v in value.items() if isinstance(v, list) and v}
        if lists and any(_norm(k) in CHAT_NAMES for k in lists):
            return [value]
        columns = {k: v for k, v in lists.items() if not isinstance(v[0], (dict, list))}
        if len(columns) > 1 and len({len(v) for v in columns.values()}) == 1:
            return [dict(zip(columns, items)) for items in zip(*columns.values())]
        for key in ("data", "rows", "examples", "items", "records", "train", "results", "questions"):
            if isinstance(value.get(key), (list, dict)):
                return _flatten(value[key])
        if lists:
            return _flatten(max(lists.values(), key=len))
        inner = [v for v in value.values() if isinstance(v, dict)]
        if inner and len(inner) == len(value):
            return _flatten(inner)
        if len(value) > 2 and all(isinstance(v, str) for v in value.values()) and not any(_norm(k) in {*QUESTION_NAMES, *ANSWER_NAMES} for k in value):
            return [{"question": k, "answer": v} for k, v in value.items()]  # {"question text": "answer text"}
        return [value]
    return [{"text": text_of(value)}] if text_of(value) else []


def _squad(article: Row) -> list[Row]:
    return [
        {"context": p.get("context"), "question": q.get("question"), "answer": text_of((q.get("answers") or [{}])[0])}
        for p in article["paragraphs"] if isinstance(p, dict) for q in p.get("qas") or [] if isinstance(q, dict)
    ]


# ── one reader for each format ──────────────────────────────────────────────
def _read_delimited(data: bytes, delimiter: str = "") -> list[Row]:
    text = _decode(data)
    if not delimiter:
        try:
            delimiter = csv.Sniffer().sniff(text[:20_000], ",;\t|").delimiter
        except csv.Error:
            delimiter = ","
    csv.field_size_limit(10_000_000)
    return _table(list(csv.reader(io.StringIO(text), delimiter=delimiter)))


def _read_json(data: bytes) -> list[Row]:
    text = _decode(data).strip()
    try:
        return _flatten(json.loads(text))
    except ValueError:
        return _read_json_lines(data)


def _read_json_lines(data: bytes) -> list[Row]:
    out: list[Any] = []
    bad = 0
    for line in _decode(data).splitlines():
        line = line.strip().rstrip(",")
        if not line or line in "[]":
            continue
        try:
            out.append(json.loads(line))
        except ValueError:
            bad += 1
    if bad > len(out):
        raise UnreadableFile("This JSON file has mistakes in it, so it could not be read. Save it again from the program that made it.")
    return _flatten(out)


def _read_yaml(data: bytes) -> list[Row]:
    import yaml
    text = _decode(data)
    try:
        # A few nested references can stand for billions of rows, and data files do not need them.
        if any(isinstance(token, yaml.AliasToken) for token in yaml.scan(text)):
            raise UnreadableFile("This YAML file uses references (*name), which Kaveri does not open. Save it as JSON or CSV.")
        docs = [d for d in yaml.safe_load_all(text) if d is not None]
    except yaml.YAMLError as exc:
        raise UnreadableFile("This YAML file has mistakes in it, so it could not be read.") from exc
    return _flatten(docs[0] if len(docs) == 1 else docs)


def _read_xlsx(data: bytes) -> list[Row]:
    import openpyxl
    book = openpyxl.load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    try:
        return [row for sheet in book.worksheets for row in _table([list(r) for _, r in zip(range(MAX_ROWS), sheet.iter_rows(values_only=True))])]
    finally:
        book.close()


def _read_xls(data: bytes) -> list[Row]:
    import xlrd
    book = xlrd.open_workbook(file_contents=data)
    return [row for s in book.sheets() for row in _table([s.row_values(i) for i in range(min(s.nrows, MAX_ROWS))])]


def _xml_root(data: bytes) -> ElementTree.Element:
    # Entity definitions are how a small XML file is made to fill the memory. Data files never need them.
    if b"<!ENTITY" in data or b"<!DOCTYPE" in data[:2000] and b"[" in data[:2000].split(b"<!DOCTYPE", 1)[1].split(b">", 1)[0]:
        raise UnreadableFile("This XML file defines its own entities, which Kaveri does not open.")
    return ElementTree.fromstring(data)


def _read_ods(data: bytes) -> list[Row]:
    ns = "{urn:oasis:names:tc:opendocument:xmlns:table:1.0}"
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        root = _xml_root(_unzip_one(zf, zf.getinfo("content.xml")))
    out: list[Row] = []
    for table in root.iter(f"{ns}table"):
        lines = []
        for row in table.iter(f"{ns}table-row"):
            cells: list[str] = []
            for cell in row.iter(f"{ns}table-cell"):
                value = "\n".join("".join(p.itertext()) for p in cell if p.tag.endswith("}p"))
                cells.extend([value] * min(int(cell.get(f"{ns}number-columns-repeated") or 1), MAX_COLUMNS))
            lines.append(cells[:MAX_COLUMNS])
            if len(lines) >= MAX_ROWS:
                break
        out.extend(_table(lines))
    return out


def _read_xml(data: bytes) -> list[Row]:
    root = _xml_root(data)
    rows = []
    for item in root.iter():
        kids = list(item)
        if len(kids) > 1 and all(len(k) == 0 for k in kids) and len({k.tag for k in kids}) > 1:
            rows.append({k.tag.rsplit("}", 1)[-1]: "".join(k.itertext()).strip() for k in kids})
    return rows or _pieces("\n\n".join(t.strip() for t in root.itertext() if t.strip()))


class _Html(HTMLParser):
    BLOCKS = {"p", "div", "li", "h1", "h2", "h3", "h4", "h5", "h6", "br", "section", "article", "dt", "dd", "blockquote"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.text: list[str] = []
        self.tables: list[list[list[str]]] = []
        self.skip = 0
        self.cell: list[str] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in ("script", "style", "noscript"):
            self.skip += 1
        elif tag == "table":
            self.tables.append([])
        elif tag == "tr" and self.tables:
            self.tables[-1].append([])
        elif tag in ("td", "th") and self.tables and self.tables[-1]:
            self.cell = []
        elif tag in self.BLOCKS:
            self.text.append("\n\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in ("script", "style", "noscript"):
            self.skip = max(0, self.skip - 1)
        elif tag in ("td", "th") and self.cell is not None:
            self.tables[-1][-1].append(" ".join("".join(self.cell).split()))
            self.cell = None

    def handle_data(self, data: str) -> None:
        if not self.skip:
            (self.text if self.cell is None else self.cell).append(data)


def _read_html(data: bytes) -> list[Row]:
    page = _Html()
    page.feed(_decode(data))
    tables = [row for t in page.tables if len(t) > 2 for row in _table(t)]
    return tables or _pieces("".join(page.text))


def _read_pdf(data: bytes) -> list[Row]:
    import pypdf
    reader = pypdf.PdfReader(io.BytesIO(data))
    if reader.is_encrypted and not reader.decrypt(""):
        raise UnreadableFile("This PDF has a password. Save a copy without one.")
    rows = _pieces("\n\n".join(p.extract_text() or "" for p in reader.pages[:2000]))
    if not rows:
        raise UnreadableFile("This PDF has no text in it. It is probably a scan, so it has to be converted to text first.")
    return rows


def _read_docx(data: bytes) -> list[Row]:
    import docx
    document = docx.Document(io.BytesIO(data))
    tables = [row for t in document.tables if len(t.rows) > 2 for row in _table([[c.text for c in r.cells] for r in t.rows])]
    return tables or _pieces("\n\n".join(p.text for p in document.paragraphs))


def _arrow_rows(table: Any) -> list[Row]:
    names = table.column_names[:MAX_COLUMNS]
    return table.select(names).slice(0, MAX_ROWS).to_pylist()


def _read_parquet(data: bytes) -> list[Row]:
    import pyarrow.parquet as pq
    source = pq.ParquetFile(io.BytesIO(data))
    if sum(source.metadata.row_group(i).total_byte_size for i in range(source.metadata.num_row_groups)) > 5 * MAX_UNPACKED_BYTES:
        raise UnreadableFile("This file is too large once unpacked. Use a smaller part of it.")
    rows: list[Row] = []
    for batch in source.iter_batches(batch_size=1000):
        rows.extend(batch.to_pylist())
        if len(rows) >= MAX_ROWS:
            break
    return rows


def _read_arrow(data: bytes) -> list[Row]:
    import pyarrow as pa
    try:
        return _arrow_rows(pa.ipc.open_file(io.BytesIO(data)).read_all())
    except pa.ArrowInvalid:
        return _arrow_rows(pa.ipc.open_stream(io.BytesIO(data)).read_all())


def _read_rtf(data: bytes) -> list[Row]:
    text = re.sub(r"\\par[d]?\b", "\n\n", _decode(data))
    text = re.sub(r"\\'([0-9a-fA-F]{2})", lambda m: bytes.fromhex(m[1]).decode("cp1252", "replace"), text)
    text = re.sub(r"\{\\\*?[^{}]*\}|\\[a-zA-Z]+-?\d* ?|[{}]", "", text)
    return _pieces(text)


def _read_text(data: bytes) -> list[Row]:
    text = _decode(data)
    head = text.lstrip()[:1]
    if head in "[{" and head:
        try:
            return _read_json(data)
        except UnreadableFile:
            pass
    if text.count("\t") >= max(2, text.count("\n") * 0.8):
        return _read_delimited(data, "\t")
    return _pieces(text)


READERS: dict[str, Callable[[bytes], list[Row]]] = {
    ".csv": _read_delimited, ".psv": lambda d: _read_delimited(d, "|"), ".tsv": lambda d: _read_delimited(d, "\t"), ".tab": lambda d: _read_delimited(d, "\t"),
    ".json": _read_json, ".geojson": _read_json, ".jsonl": _read_json_lines, ".ndjson": _read_json_lines, ".jsonlines": _read_json_lines,
    ".yaml": _read_yaml, ".yml": _read_yaml, ".xml": _read_xml, ".html": _read_html, ".htm": _read_html,
    ".xlsx": _read_xlsx, ".xlsm": _read_xlsx, ".xls": _read_xls, ".ods": _read_ods,
    ".parquet": _read_parquet, ".pq": _read_parquet, ".arrow": _read_arrow, ".feather": _read_arrow,
    ".pdf": _read_pdf, ".docx": _read_docx, ".rtf": _read_rtf,
}
UNPACKERS = {".gz": gzip.open, ".bz2": bz2.open, ".xz": lzma.open}
NOT_DATA = {
    ".doc": "This is an old Word file. Open it in Word and save it as .docx.",
    ".numbers": "Export this Numbers file as CSV or Excel.", ".pages": "Export this Pages file as Word or PDF.",
    ".rar": "Kaveri opens .zip archives, not .rar.", ".7z": "Kaveri opens .zip archives, not .7z.",
}


def _unzip_one(zf: zipfile.ZipFile, info: zipfile.ZipInfo) -> bytes:
    with zf.open(info) as handle:  # the size written in the archive is not to be trusted
        data = handle.read(MAX_UNPACKED_BYTES + 1)
    if len(data) > MAX_UNPACKED_BYTES:
        raise UnreadableFile("This file is too large once unpacked. Use a smaller part of it.")
    return data


def _check_office_size(data: bytes) -> None:
    """Excel, Word and OpenDocument files are zip archives, so a tiny one can unpack to gigabytes."""
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        if sum(i.file_size for i in zf.infolist()) > MAX_UNPACKED_BYTES:
            raise UnreadableFile("This file is too large once unpacked. Use a smaller part of it.")


def _read_archive(data: bytes) -> list[Row]:
    rows: list[Row] = []
    left = MAX_UNPACKED_BYTES
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        files = [i for i in zf.infolist() if not i.is_dir() and not i.filename.startswith("__MACOSX") and not pathlib.PurePosixPath(i.filename).name.startswith(".")]
        if len(files) > MAX_FILES_IN_ARCHIVE:
            raise UnreadableFile(f"This archive has more than {MAX_FILES_IN_ARCHIVE} files. Put the training data in one file.")
        # The biggest file is the data; the rest are usually a licence or notes. Files with the same columns are joined.
        for info in sorted(files, key=lambda i: -i.file_size):
            suffix = pathlib.PurePosixPath(info.filename).suffix.lower()
            if suffix not in READERS and suffix not in (".txt", ".md"):
                continue
            content = _unzip_one(zf, info)
            left -= len(content)
            if left < 0:
                raise UnreadableFile("This archive is too large once unpacked. Use a smaller part of it.")
            found = _read(info.filename, content, nested=True)
            if not rows:
                rows = found
            elif found and set(found[0]) == set(rows[0]):
                rows.extend(found)
            if len(rows) >= MAX_ROWS:
                break
    if not rows:
        raise UnreadableFile("No data file was found in this archive.")
    return rows


def _read(filename: str, data: bytes, nested: bool = False) -> list[Row]:
    name = pathlib.PurePath(filename)
    suffix = name.suffix.lower()
    if suffix in NOT_DATA:
        raise UnreadableFile(NOT_DATA[suffix])
    if suffix in UNPACKERS and not nested:
        with UNPACKERS[suffix](io.BytesIO(data), "rb") as handle:
            data = handle.read(MAX_UNPACKED_BYTES + 1)
        if len(data) > MAX_UNPACKED_BYTES:
            raise UnreadableFile("This file is too large once unpacked. Use a smaller part of it.")
        return _read(name.stem, data, nested=True)
    if suffix == ".zip" or (suffix not in READERS and data[:4] == b"PK\x03\x04"):
        if nested:
            raise UnreadableFile("This archive contains another archive. Unpack it first.")
        return _read_archive(data)
    if suffix in (".xlsx", ".xlsm", ".docx", ".ods"):
        _check_office_size(data)
    if suffix in READERS:
        return READERS[suffix](data)
    # Any other extension is read as text if it is text.
    if data[:4] == b"PAR1":
        return _read_parquet(data)
    if data[:5] == b"%PDF-":
        return _read_pdf(data)
    if data[:2] not in (b"\xff\xfe", b"\xfe\xff") and b"\x00" in data[:8000]:
        raise UnreadableFile(f"{suffix or 'This kind of'} files hold no text that a model could learn from. Use a table, a document or a text file.")
    return _read_text(data)


# ── finding the question and the answer ─────────────────────────────────────
def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(name).lower())


def _pick(columns: list[str], names: tuple[str, ...], skip: tuple[str, ...] = ()) -> str:
    free = [c for c in columns if c not in skip]
    by_norm = {_norm(c): c for c in reversed(free)}
    for n in names:
        if n in by_norm:
            return by_norm[n]
    for n in names:  # "customer_question", "final answer"
        if len(n) > 3:
            for c in free:
                if n in _norm(c):
                    return c
    return ""


def _is_chat(value: Any) -> bool:
    return isinstance(value, list) and bool(value) and isinstance(value[0], dict) and any(k in value[0] for k in ("role", "from", "speaker"))


def columns_of(rows: list[Row]) -> list[str]:
    seen: dict[str, None] = {}
    for row in rows[:200]:
        for key in row:
            seen.setdefault(str(key), None)
    return list(seen)[:MAX_COLUMNS]


def find_layout(rows: list[Row]) -> Layout:
    columns = columns_of(rows)
    sample = rows[:200]
    for c in columns:
        if sum(_is_chat(r.get(c)) for r in sample) > len(sample) / 2:
            return Layout("chat", question=c)
    exact = {_norm(c): c for c in reversed(columns)}
    named = next((exact[n] for n in QUESTION_NAMES if n in exact), ""), next((exact[n] for n in ANSWER_NAMES[:11] if n in exact), "")
    if all(named) and named[0] != named[1] and not any(text_of(r.get(named[1])) for r in sample):
        return Layout("pairs", *named)  # an empty answer column is a mistake to report, not a reason to use another one
    used = [c for c in columns if any(text_of(r.get(c)) for r in sample)]
    question = _pick(used, QUESTION_NAMES)
    answer = _pick(used, ANSWER_NAMES, (question,))
    if question and answer:
        extra = next((c for c in used if _norm(c) in ("input", "context") and c not in (question, answer)), "")
        return Layout("pairs", question, answer, extra if _norm(question) in ("instruction", "question") else "")
    if len(used) == 1:
        return Layout("text", answer=used[0])
    if question or answer:
        # One half is named; the other is the column with the most writing in it.
        known = question or answer
        other = _longest([c for c in used if c != known], sample)
        if other:
            return Layout("pairs", question or other, answer or other)
    text = _pick(used, TEXT_NAMES)
    if text:
        return Layout("text", answer=text)
    wordy = sorted((c for c in used if _average(c, sample) >= 8), key=used.index)
    if len(wordy) >= 2:
        best = sorted(sorted(wordy, key=lambda c: -_average(c, sample))[:2], key=used.index)
        return Layout("pairs", best[0], best[1])
    if len(used) >= 2:
        return Layout("pairs", used[0], used[1])
    return Layout("text", answer=used[0] if used else "")


def _average(column: str, rows: list[Row]) -> float:
    return sum(len(text_of(r.get(column))) for r in rows) / max(1, len(rows))


def _longest(columns: list[str], rows: list[Row]) -> str:
    return max(columns, key=lambda c: _average(c, rows), default="")


def _chat_examples(turns: Any) -> list[Row]:
    out: list[Row] = []
    earlier: list[str] = []
    asked = ""
    for turn in turns if isinstance(turns, list) else []:
        if not isinstance(turn, dict):
            continue
        who = str(turn.get("role") or turn.get("from") or turn.get("speaker") or "").lower()
        said = text_of(turn.get("content") if turn.get("content") is not None else turn.get("value") or turn.get("text"))
        if not said:
            continue
        if who in _ASKS:
            asked = f"{asked}\n{said}".strip()
        elif who in _REPLIES and asked:
            before = "\n".join(earlier[-6:])
            out.append({"instruction": f"{before}\nUser: {asked}" if before else asked, "input": "", "output": said})
            earlier += [f"User: {asked}", f"Assistant: {said}"]
            asked = ""
    return out


def examples(row: Row, layout: Layout) -> list[Row]:
    """The training examples in one row: none if it is incomplete, several if it is a long conversation."""
    if layout.kind == "chat":
        return _chat_examples(row.get(layout.question))
    answer = row.get(layout.answer)
    if _is_chat(answer):  # preference data keeps the chosen reply as a conversation
        return _chat_examples(answer)
    reply = text_of(answer)
    if not reply:
        return []
    if layout.kind == "text":
        return [{"instruction": "", "input": "", "output": reply}]
    ask = text_of(row.get(layout.question))
    if not ask:
        return []
    return [{"instruction": ask, "input": text_of(row.get(layout.extra)) if layout.extra else "", "output": reply}]


def layout_from(choice: dict[str, Any], columns: list[str]) -> Layout:
    """The user's own choice of columns."""
    kind = str(choice.get("kind") or "pairs")
    question, answer = str(choice.get("question") or ""), str(choice.get("answer") or "")
    if kind == "text" and answer in columns:
        return Layout("text", answer=answer)
    if kind == "chat" and question in columns:
        return Layout("chat", question=question)
    if kind == "pairs" and question in columns and answer in columns and question != answer:
        return Layout("pairs", question, answer)
    raise UnreadableFile("Choose one column for the question and a different one for the answer.")


def parse(filename: str, data: bytes) -> Parsed:
    if not data:
        raise UnreadableFile("This file is empty.")
    try:
        rows = _read(filename, data)
    except UnreadableFile:
        raise
    except Exception as exc:  # noqa: BLE001 - each library has its own errors for a damaged file
        raise UnreadableFile("This file could not be opened. It may be damaged, or its name may not match what is inside.") from exc
    clean = [{str(k)[:120]: v for k, v in r.items() if k is not None} for r in rows[:MAX_ROWS]]
    clean = [r for r in clean if any(text_of(v) for v in r.values())]
    if not clean:
        raise UnreadableFile("No text was found in this file.")
    layout = find_layout(clean)
    return Parsed(clean, layout, columns_of(clean))
