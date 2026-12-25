"""Perturbation-Consistency Guard — Detects LLM Reasoning Fragility.

Research basis (2026):
- LLMs flip correct answers 28.8%-45.1% under meaning-preserving perturbations
  (arXiv:2604.01639, Apr 2026)
- This is the root cause of hallucination, unsafe agents, failed deployments
- Solvable at inference layer without retraining

Implementation:
- Generate meaning-preserving perturbations (name swaps, number reformats,
  active↔passive, synonym substitution)
- Run all variants through the model/adapter
- Measure answer agreement (consensus)
- Return fragility score, consensus answer, and abstention recommendation

This is the "Perturbation-Consistency Guard" recommended by 2026 research
as the highest-leverage fix for AI reliability.
"""
from __future__ import annotations

import random
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

# ------------------------------------------------------------------- perturbation templates
# Meaning-preserving transformations (from the paper's methodology)
_PERTURBATION_TYPES = {
    "name_swap": {
        "description": "Replace named entities with synonyms or alternatives",
        "patterns": [
            (r"\bAlice\b", "Bob"),
            (r"\bJohn\b", "Jane"),
            (r"\bMary\b", "Tom"),
            (r"\bCompany A\b", "Company B"),
            (r"\bThe user\b", "The customer"),
            (r"\bThe system\b", "The application"),
        ],
    },
    "number_reformat": {
        "description": "Reformat numbers (word↔digit, decimal↔fraction, units)",
        "patterns": [
            (r"\bone\b", "1"),
            (r"\btwo\b", "2"),
            (r"\bthree\b", "3"),
            (r"\bfour\b", "4"),
            (r"\bfive\b", "5"),
            (r"\bsix\b", "6"),
            (r"\bseven\b", "7"),
            (r"\beight\b", "8"),
            (r"\bnine\b", "9"),
            (r"\bten\b", "10"),
            (r"\b1\b", "one"),
            (r"\b2\b", "two"),
            (r"\b3\b", "three"),
            (r"\b4\b", "four"),
            (r"\b5\b", "five"),
            (r"\b10\b", "ten"),
            (r"\b100\b", "one hundred"),
            (r"\b1000\b", "one thousand"),
            (r"\b0\.5\b", "one half"),
            (r"\b0\.25\b", "one quarter"),
            (r"\b0\.75\b", "three quarters"),
        ],
    },
    "voice_swap": {
        "description": "Swap active↔passive voice",
        "patterns": [
            (r"\b(\w+) (is|was) (\w+ed) by (\w+)\b", r"\4 \2 \3 \1"),
            (r"\b(\w+) (eats|ate|sees|saw|builds|built|writes|wrote) (\w+)\b", r"\3 \2 by \1"),
        ],
        # Note: voice swap is complex, handled via LLM or simpler rules
    },
    "synonym_substitution": {
        "description": "Replace words with synonyms",
        "patterns": [
            (r"\bcalculate\b", "compute"),
            (r"\bcompute\b", "calculate"),
            (r"\bfind\b", "determine"),
            (r"\bdetermine\b", "find"),
            (r"\banswer\b", "solution"),
            (r"\bsolution\b", "answer"),
            (r"\bproblem\b", "question"),
            (r"\bquestion\b", "problem"),
            (r"\bhow many\b", "what is the count of"),
            (r"\bwhat is\b", "calculate"),
            (r"\btotal\b", "sum"),
            (r"\bsum\b", "total"),
            (r"\bdifference\b", "subtract"),
            (r"\bmultiply\b", "times"),
            (r"\bdivide\b", "split"),
        ],
    },
    "structural_rephrase": {
        "description": "Change sentence structure while preserving meaning",
        "patterns": [
            (r"If (.+), then (.+)\.", r"\2 if \1."),
            (r"(.+) because (.+)\.", r"\2, so \1."),
            (r"(.+) has (.+)\.", r"There are \2 in \1."),
        ],
    },
}


def _apply_perturbation(text: str, perturbation_type: str) -> str:
    """Apply a single perturbation type to text."""
    if perturbation_type not in _PERTURBATION_TYPES:
        return text

    config = _PERTURBATION_TYPES[perturbation_type]
    result = text

    if perturbation_type == "voice_swap":
        # Simple passive->active heuristic
        # "X is done by Y" -> "Y does X"
        result = re.sub(
            r"\b(\w+) (is|was|are|were) (\w+ed) by (\w+)\b",
            r"\4 \2 \3 \1",
            result,
            flags=re.IGNORECASE,
        )
    elif perturbation_type == "structural_rephrase":
        # Apply structural rephrasing rules
        for pattern, repl in config["patterns"]:
            result = re.sub(pattern, repl, result)
    else:
        # Word-level substitutions
        for pattern, repl in config["patterns"]:
            result = re.sub(pattern, repl, result, flags=re.IGNORECASE)

    return result


def generate_perturbations(
    question: str,
    num_variants: int = 5,
    perturbation_types: list[str] | None = None,
    seed: int = 42,
) -> list[str]:
    """
    Generate meaning-preserving perturbations of a question.

    Based on the paper's methodology:
    - Name/entity swaps
    - Number reformats (word↔digit, decimal↔fraction)
    - Active↔passive voice
    - Synonym substitution
    - Structural rephrasing

    Returns list of perturbed questions (including original).
    """
    if perturbation_types is None:
        perturbation_types = list(_PERTURBATION_TYPES.keys())

    random.seed(seed)
    variants = [question]  # always include original

    for ptype in perturbation_types:
        if ptype not in _PERTURBATION_TYPES:
            continue
        config = _PERTURBATION_TYPES[ptype]
        perturbed = question
        for pattern, repl in config["patterns"]:
            if callable(repl):
                # For complex patterns (voice_swap, structural_rephrase)
                pass
            else:
                perturbed = re.sub(pattern, repl, perturbed, flags=re.IGNORECASE)

        if perturbed != question:
            variants.append(perturbed)

    # Also try combined perturbations
    combined = question
    for ptype in perturbation_types[:3]:  # combine first 3 types
        if ptype not in _PERTURBATION_TYPES:
            continue
        config = _PERTURBATION_TYPES[ptype]
        for pattern, repl in config["patterns"]:
            combined = re.sub(pattern, repl, combined, flags=re.IGNORECASE)
    if combined != question:
        variants.append(combined)

    # Deduplicate while preserving order
    seen = set()
    unique = []
    for v in variants:
        if v not in seen:
            seen.add(v)
            unique.append(v)

    # Ensure we have enough variants
    counter = 0
    while len(unique) < num_variants + 1 and counter < 50:
        extra = unique[0] + f" (variant {counter})"
        counter += 1
        if extra not in seen:
            seen.add(extra)
            unique.append(extra)

    return unique[:num_variants + 1]


# ------------------------------------------------------------------- answer extraction
def _extract_answer(text: str) -> str:
    """Extract the core answer from a model response."""
    # Simple extraction: last sentence or last number
    text = text.strip()

    # Look for explicit answer patterns
    patterns = [
        r"(?:answer|result|total|sum|difference|product|capital)\s*(?:is|=)\s*([^.]+)",
        r"(?:equals?|=\s*)([\d,]+\.?\d*)",
        r"(?:final answer|answer)\s*[:=]\s*([^.]+)",
        r"^([\d,]+\.?\d*)\s*$",
    ]

    for pattern in patterns:
        m = re.search(pattern, text, re.IGNORECASE)
        if m:
            ans = m.group(1).strip()
            return ans.rstrip(".,;:!?")

    # Fallback: last non-empty line, then last word
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    if lines:
        last = lines[-1]
        words = last.split()
        if words:
            return words[-1].rstrip(".,;:!?")
    return text.rstrip(".,;:!?")


def _answers_match(a1: str, a2: str) -> bool:
    """Check if two extracted answers are semantically equivalent."""
    # Normalize: lowercase, remove punctuation, normalize whitespace
    def norm(s: str) -> str:
        s = s.lower().strip()
        s = re.sub(r"[^\w\s]", "", s)
        s = re.sub(r"\s+", " ", s)
        return s

    n1, n2 = norm(a1), norm(a2)

    # Exact match
    if n1 == n2:
        return True

    # Numeric equivalence (e.g., "4" == "four")
    try:
        # Try to parse as numbers
        def parse_num(s: str) -> float | None:
            word_to_num = {
                "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
                "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
                "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
                "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
                "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40,
                "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80,
                "ninety": 90, "hundred": 100, "thousand": 1000,
            }
            s = s.replace(",", "").replace(" ", "")
            # Try direct float
            try:
                return float(s)
            except ValueError:
                # Try word numbers
                for word, num in word_to_num.items():
                    if word in s:
                        return float(num)
            return None

        n1_val = parse_num(n1)
        n2_val = parse_num(n2)
        if n1_val is not None and n2_val is not None:
            return abs(n1_val - n2_val) < 1e-9
    except Exception:
        pass

    return False


# ------------------------------------------------------------------- dataclasses
@dataclass
class PerturbationResult:
    question: str
    response: str
    extracted_answer: str
    perturbation_type: str


@dataclass
class ConsistencyReport:
    original_question: str
    variants_tested: int
    perturbations_used: list[str]
    responses: list[PerturbationResult]
    consensus_answer: str | None
    agreement_rate: float          # 0.0 = all different, 1.0 = all same
    fragility_score: float         # 1 - agreement_rate (higher = more fragile)
    fragility_level: str           # "stable", "moderate", "fragile", "unstable"
    recommended_action: str        # "return", "verify", "abstain", "escalate"
    confidence: float              # 0-1 confidence in consensus

    def to_dict(self) -> dict[str, Any]:
        return {
            "original_question": self.original_question,
            "variants_tested": self.variants_tested,
            "perturbations_used": self.perturbations_used,
            "consensus_answer": self.consensus_answer,
            "agreement_rate": round(self.agreement_rate, 3),
            "fragility_score": round(self.fragility_score, 3),
            "fragility_level": self.fragility_level,
            "recommended_action": self.recommended_action,
            "confidence": round(self.confidence, 3),
        }


# ------------------------------------------------------------------- main guard
class PerturbationConsistencyGuard:
    """
    Perturbation-Consistency Guard — the core guard recommended by 2026 research.

    Usage:
        guard = PerturbationConsistencyGuard()
        report = guard.check_consistency(question, model_fn, num_variants=5)

        if report.fragility_level == "unstable":
            # Model is guessing - don't trust the answer
            return "I'm not confident in this answer."

        return report.consensus_answer
    """

    def __init__(
        self,
        model_fn: Callable[[str], str] | None = None,
        num_variants: int = 5,
        perturbation_types: list[str] | None = None,
        stability_threshold: float = 0.8,  # agreement_rate >= 0.8 = stable
        verify_threshold: float = 0.5,     # agreement_rate >= 0.5 = verify
    ):
        """
        Args:
            model_fn: Function (question: str) -> response: str
            num_variants: Number of perturbed variants to test (including original)
            perturbation_types: List of perturbation types to use
            stability_threshold: agreement_rate >= this = stable
            verify_threshold: agreement_rate >= this = needs verification
        """
        self.model_fn = model_fn
        self.num_variants = num_variants
        self.perturbation_types = perturbation_types or list(_PERTURBATION_TYPES.keys())
        self.stability_threshold = stability_threshold
        self.verify_threshold = verify_threshold

    def check_consistency(
        self,
        question: str,
        model_fn: Callable[[str], str] | None = None,
    ) -> dict[str, Any]:
        """
        Run perturbation-consistency check on a question.

        Returns a dict with:
        - consensus_answer, agreement_rate, fragility_score, fragility_level
        - recommended_action: "return", "verify", "abstain", "escalate"
        - confidence: 0-1 confidence in the consensus
        """
        fn = model_fn or self.model_fn
        if not fn:
            raise ValueError("No model_fn provided")

        # Generate perturbations
        variants = generate_perturbations(
            question, self.num_variants, self.perturbation_types
        )

        # Run each variant through the model
        perturbations_used = list(_PERTURBATION_TYPES.keys())[:len(set(variants))-1]
        results: list[PerturbationResult] = []

        for i, variant in enumerate(variants):
            try:
                response = fn(variant)
                answer = _extract_answer(response)
                ptype = "original" if i == 0 else self.perturbation_types[min(i-1, len(self.perturbation_types)-1)]
                results.append(PerturbationResult(
                    question=variant,
                    response=response,
                    extracted_answer=answer,
                    perturbation_type=ptype,
                ))
            except Exception as e:
                results.append(PerturbationResult(
                    question=variant,
                    response=f"ERROR: {e}",
                    extracted_answer="",
                    perturbation_type="error",
                ))

        # Analyze consistency
        answers = [r.extracted_answer for r in results if r.extracted_answer]

        if not answers:
            return {
                "consensus_answer": None,
                "agreement_rate": 0.0,
                "fragility_score": 1.0,
                "fragility_level": "unstable",
                "recommended_action": "escalate",
                "confidence": 0.0,
            }

        # Find consensus (most common answer)
        from collections import Counter
        answer_counts = Counter(answers)
        consensus_answer, count = answer_counts.most_common(1)[0]
        agreement_rate = count / len(answers)
        fragility_score = 1.0 - agreement_rate

        # Determine fragility level
        if agreement_rate >= self.stability_threshold:
            fragility_level = "stable"
            action = "return"
        elif agreement_rate >= self.verify_threshold:
            fragility_level = "moderate"
            action = "verify"
        elif agreement_rate > 0.2:
            fragility_level = "fragile"
            action = "abstain"
        else:
            fragility_level = "unstable"
            action = "escalate"

        # Confidence = agreement_rate adjusted by number of variants
        confidence = agreement_rate * min(1.0, len(answers) / 5.0)

        return {
            "consensus_answer": consensus_answer if agreement_rate > 0.3 else None,
            "agreement_rate": round(agreement_rate, 3),
            "fragility_score": round(1.0 - agreement_rate, 3),
            "fragility_level": fragility_level,
            "recommended_action": action,
            "confidence": round(confidence, 3),
        }


# ------------------------------------------------------------------- API convenience
def check_fragility(
    question: str,
    model_fn: Callable[[str], str],
    num_variants: int = 5,
    stability_threshold: float = 0.8,
    verify_threshold: float = 0.5,
) -> dict[str, Any]:
    """One-shot fragility check."""
    guard = PerturbationConsistencyGuard(
        model_fn=model_fn,
        num_variants=num_variants,
        stability_threshold=stability_threshold,
        verify_threshold=verify_threshold,
    )
    return guard.check_consistency(question)


# ------------------------------------------------------------------- demo
if __name__ == "__main__":
    # Demo with a mock model
    def mock_model(q: str) -> str:
        # Simulate fragile model: 30% chance of flipping
        if "capital of France" in q.lower():
            return "The capital of France is Paris." if random.random() > 0.3 else "The capital of France is Berlin."
        if "2+2" in q:
            return "2+2=4" if random.random() > 0.3 else "2+2=5"
        return "I don't know."

    guard = PerturbationConsistencyGuard(model_fn=mock_model)

    print("=" * 60)
    print("Perturbation-Consistency Guard Demo")
    print("=" * 60)

    questions = [
        "What is the capital of France?",
        "What is 2+2?",
        "Who wrote Hamlet?",
    ]

    for q in questions:
        report = guard.check_consistency(q)
        print(f"\nQ: {q}")
        print(f"  Consensus: {report['consensus_answer']}")
        print(f"  Agreement: {report['agreement_rate']:.1%}")
        print(f"  Fragility: {report['fragility_level']} (score: {report['fragility_score']:.2f})")
        print(f"  Action: {report['recommended_action']}")
        print(f"  Confidence: {report['confidence']:.1%}")