"""Training data in any format: the questions and answers are found, and nothing is invented."""
import bz2
import gzip
import io
import json
import pathlib
import sys
import zipfile

import openpyxl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "kaveri_core"))
import dataset_rows as dr  # noqa: E402

PAIR = [("a?", "b"), ("c?", "d")]


def pairs(name, data):
    parsed = dr.parse(name, data if isinstance(data, bytes) else data.encode("utf-8"))
    return [(e["instruction"], e["output"]) for r in parsed.rows for e in dr.examples(r, parsed.layout)]


def xlsx(rows):
    book, out = openpyxl.Workbook(), io.BytesIO()
    for r in rows:
        book.active.append(r)
    book.save(out)
    return out.getvalue()


def zipped(files):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in files.items():
            z.writestr(name, data)
    return out.getvalue()


def parquet(columns):
    out = io.BytesIO()
    pq.write_table(pa.table(columns), out)
    return out.getvalue()


CSV = "question,answer\na?,b\nc?,d\n"


@pytest.mark.parametrize("name,data", [
    ("x.csv", CSV), ("x.csv", CSV.replace(",", ";")), ("x.tsv", CSV.replace(",", "\t")), ("x.psv", CSV.replace(",", "|")),
    ("x.csv", CSV.encode("utf-16")), ("x.dat", CSV.replace(",", "\t")),
    ("x.json", json.dumps([{"prompt": q, "completion": a} for q, a in PAIR])),
    ("x.json", json.dumps({"data": [{"instruction": q, "output": a} for q, a in PAIR]})),
    ("x.json", json.dumps({"question": ["a?", "c?"], "answer": ["b", "d"]})),
    ("x.jsonl", "\n".join(json.dumps({"input": q, "target": a}) for q, a in PAIR)),
    ("x.jsonl", "\n".join(json.dumps({"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}]}) for q, a in PAIR)),
    ("x.jsonl", "\n".join(json.dumps({"conversations": [{"from": "human", "value": q}, {"from": "gpt", "value": a}]}) for q, a in PAIR)),
    ("x.yaml", "- question: a?\n  answer: b\n- question: c?\n  answer: d\n"),
    ("x.xml", "<r><i><question>a?</question><answer>b</answer></i><i><question>c?</question><answer>d</answer></i></r>"),
    ("x.html", "<table><tr><th>Question</th><th>Answer</th></tr><tr><td>a?</td><td>b</td></tr><tr><td>c?</td><td>d</td></tr></table>"),
    ("x.txt", "Q: a?\nA: b\n\nQ: c?\nA: d\n"),
    ("x.xlsx", xlsx([["Q", "A"], *PAIR])),
    ("x.parquet", parquet({"question": ["a?", "c?"], "answer": ["b", "d"]})),
    ("x.csv.gz", gzip.compress(CSV.encode())), ("x.jsonl.bz2", bz2.compress(b'{"q":"a?","a":"b"}\n{"q":"c?","a":"d"}\n')),
    ("x.zip", zipped({"data/train.csv": CSV, "LICENSE.txt": "x"})),
])
def test_every_format_gives_the_same_pairs(name, data):
    assert pairs(name, data) == PAIR


@pytest.mark.parametrize("head,question,answer", [
    ("Customer Query,Agent Reply", "Customer Query", "Agent Reply"), ("id,Kannada,English", "Kannada", "English"), ("ticket_question,date,final_answer", "ticket_question", "final_answer"),
])
def test_unusual_column_names_are_understood(head, question, answer):
    row = ",".join(["How long does delivery take to Mysuru?"] * head.count(",") + ["It takes two working days to arrive."])
    if head.startswith("id"):
        row = "1,hegiddira neevu ellaru,how are all of you"
    parsed = dr.parse("x.csv", f"{head}\n{row}\n{row}x\n".encode())
    assert (parsed.layout.question, parsed.layout.answer) == (question, answer)


def test_a_file_without_a_heading_keeps_its_first_row():
    assert len(pairs("x.csv", "What time do you open in the morning?,We open at nine\nDo you deliver to Mysuru?,Within two days\n")) == 2


def test_missing_answers_are_left_out_and_never_invented():
    assert pairs("x.csv", "question,answer\na?,b\nno answer here,\n,only an answer\n") == [("a?", "b")]
    assert pairs("x.csv", "question,answer\na?,\nb?,\n") == []


def test_long_conversations_become_one_example_per_reply():
    turns = [{"role": "system", "content": "s"}, {"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}, {"role": "user", "content": "price?"}, {"role": "assistant", "content": "ten"}]
    got = pairs("x.json", json.dumps([{"messages": turns}]))
    assert got == [("hi", "hello"), ("User: hi\nAssistant: hello\nUser: price?", "ten")]


def test_plain_text_is_kept_as_text():
    parsed = dr.parse("x.md", ("A long paragraph about our shop and its history. " * 60).encode())
    assert parsed.layout.kind == "text" and len(parsed.rows) > 1 and all(len(r["text"]) <= dr.TEXT_PIECE_CHARS for r in parsed.rows)


@pytest.mark.parametrize("name,data,words", [
    ("x.csv", b"", "empty"), ("x.csv", b"question,answer\n", "No text"), ("x.png", b"\x89PNG\x00\x00", "no text"), ("x.doc", b"abc", ".docx"),
    ("x.xlsx", b"not excel", "could not be opened"), ("x.json", b"{oops", "mistakes"), ("x.xml", b'<!DOCTYPE a [<!ENTITY b "x">]><a>&b;</a>', "entities"),
    ("x.zip", zipped({"a.zip": zipped({"b.csv": CSV})}), "No data file"),
])
def test_problems_are_explained(name, data, words):
    with pytest.raises(dr.UnreadableFile, match=words):
        dr.parse(name, data)


def test_an_archive_that_unpacks_to_a_huge_file_is_refused(monkeypatch):
    monkeypatch.setattr(dr, "MAX_UNPACKED_BYTES", 100_000)
    for name, data in {"x.zip": zipped({"a.csv": "a,b\n" * 100_000}), "x.csv.gz": gzip.compress(b"a,b\n" * 100_000), "x.xlsx": zipped({"xl/a.xml": "x" * 900_000})}.items():
        with pytest.raises(dr.UnreadableFile, match="too large"):
            dr.parse(name, data)


def test_the_user_can_choose_other_columns():
    columns = ["id", "kn", "en"]
    assert dr.layout_from({"kind": "pairs", "question": "en", "answer": "kn"}, columns).question == "en"
    for bad in ({"kind": "pairs", "question": "en", "answer": "en"}, {"kind": "pairs", "question": "zz", "answer": "en"}, {}):
        with pytest.raises(dr.UnreadableFile):
            dr.layout_from(bad, columns)
