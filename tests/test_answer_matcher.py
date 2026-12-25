"""Document answers must be right, complete and never invented (alpha bug: Thyroid Panel refused)."""
import importlib.util
import pathlib

import pytest

_SRC = pathlib.Path(__file__).resolve().parents[1] / "kaveri_core" / "answer_matcher.py"
_spec = importlib.util.spec_from_file_location("answer_matcher_under_test", _SRC)
am = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(am)

TEXT = """[Table: clinic_tariff.csv | Columns: Test, Price, Includes]
Test: Basic Health Check | Price: ₹1,499 | Includes: CBC and fasting blood sugar
Test: Full Body Checkup | Price: ₹2,499 | Includes: CBC thyroid liver and kidney panels
Test: Thyroid Panel | Price: ₹699 | Includes: T3 T4 and TSH
The clinic is open Monday to Saturday from 7 am to 9 pm.
Wi-Fi is free for patients."""
P = [{"n": 1, "text": TEXT}]


@pytest.mark.parametrize("question,expected", [
    ("How much is a Thyroid Panel?", "₹699"),
    ("tyroid test kitna hai", "₹699"),
    ("How much is a Full Body Checkup?", "₹2,499"),
    ("what time do you open on wednesday", "7 am"),
    ("do you have wifi", "Wi-Fi is free"),
])
def test_answers_the_exact_row(question, expected):
    reply, cited = am.answer(question, P)
    assert expected in reply.splitlines()[0] and cited == [1]
    assert len(reply.splitlines()) == 1


@pytest.mark.parametrize("question", [
    "Do you accept insurance?", "How much is an MRI scan?", "what is the price of a covid test",
    "who is the prime minister of india", "Do you offer UPSC coaching?",
])
def test_refuses_what_the_document_does_not_say(question):
    assert am.answer(question, P) is None


def test_model_figures_must_come_from_the_matching_row():
    q = "How much is a Thyroid Panel?"
    assert am.is_supported(q, "It costs ₹699. [1]", P)
    assert not am.is_supported(q, "It costs $699. [1]", P)
    assert not am.is_supported(q, "It costs ₹2,499. [1]", P)
    assert not am.is_supported(q, "It costs ₹750. [1]", P)


def test_wrapped_pdf_sentence_keeps_its_ending():
    text = ("1. JEE Main & Advanced 2-Year Foundation: Rs. 92,000 per year. Schedule: Mon-Fri 4:00 PM\n"
            "to 7:30 PM with weekly mock tests.\n2. Class 10 Board Batch: Rs. 38,000 per year.")
    assert "4:00 PM to 7:30 PM" in am._unwrap(text) and "\n2. Class 10" in am._unwrap(text)


def test_table_chunks_never_cut_a_row(monkeypatch):
    src = _SRC.with_name("workspace_router.py").read_text(encoding="utf-8")
    start, end = src.index("def _split_plain_chunk"), src.index("# ── document extraction")
    ns = {"re": __import__("re")}
    exec("from __future__ import annotations\n" + src[start:end], ns)
    rows = [f"Test: Item {i} | Price: ₹{i}00 | Details: {'x' * 120}" for i in range(20)]
    chunks = ns["_chunk_text"]("[Table: t.csv | Columns: Test, Price, Details]\n" + "\n".join(rows))
    got = [ln for c in chunks for ln in c.splitlines()[1:]]
    assert len(chunks) > 1 and got == rows


def test_question_and_answer_rows_reply_with_the_written_answer():
    row = "Question: Can I return a silk saree? | Answer: Yes. Bring the bill within 7 days."
    assert am.phrase("Can I return a silk saree?", row) == "Yes. Bring the bill within 7 days."


def test_suggested_question_from_a_price_sentence_reads_naturally():
    text = "Lotus Salon\nA haircut for adults costs Rs 350.\nHair colour starts at Rs 1,400."
    assert am.suggest_questions([text])[0]["q"] == "How much is a haircut for adults?"


def test_kids_matches_children():
    lines = "A haircut for adults costs Rs 350.\nA haircut for children under 12 costs Rs 200."
    found = am.best_lines("how much for kids haircut", [{"n": 1, "text": lines}])
    assert "200" in found[0][1]
