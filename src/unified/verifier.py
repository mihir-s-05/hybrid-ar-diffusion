from dataclasses import dataclass
from typing import Any, Dict

from .config import Draft


@dataclass
class VerificationResult:
    passed: bool
    error: str = ""
    details: Dict[str, Any] = None


class BaseVerifier:
    """Interface for verifiers."""

    def verify(self, draft: Draft, problem: Dict[str, Any]) -> VerificationResult:
        raise NotImplementedError


class CodeVerifierStub(BaseVerifier):
    """
    Simple heuristic verifier for code.

    Passes if the draft contains the entry point name or a marker like 'return'.
    """

    def verify(self, draft: Draft, problem: Dict[str, Any]) -> VerificationResult:
        entry_point = problem.get("entry_point", "")
        text = draft.answer
        passed = bool(entry_point and entry_point in text) or "return" in text
        return VerificationResult(
            passed=passed,
            error="" if passed else "stub_code_failure",
            details={"entry_point": entry_point},
        )


class MathVerifierStub(BaseVerifier):
    """
    Simple heuristic verifier for math.

    Passes if a number appears and matches an optional expected value.
    """

    def verify(self, draft: Draft, problem: Dict[str, Any]) -> VerificationResult:
        expected = str(problem.get("expected", problem.get("answer", ""))).strip()
        answer = str(draft.answer).strip()

        if expected:
            passed = expected in answer
        else:
            # accept if any numeric token exists
            tokens = [t for t in answer.split() if t.replace(".", "", 1).isdigit()]
            passed = bool(tokens)
        return VerificationResult(
            passed=passed,
            error="" if passed else "stub_math_failure",
            details={"expected": expected},
        )




