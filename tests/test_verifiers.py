"""
Tests for verifiers module
"""
import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from verifiers.base_verifier import VerificationResult
from verifiers.code_verifier import CodeVerifier, HumanEvalVerifier
from verifiers.math_verifier import MathVerifier, GSM8KVerifier


class TestVerificationResult:
    """Test VerificationResult dataclass."""

    def test_passed_result(self):
        result = VerificationResult(
            passed=True,
            num_passed=5,
            num_total=5,
        )
        assert result.passed
        assert result.pass_rate == 1.0
        assert bool(result) is True

    def test_failed_result(self):
        result = VerificationResult(
            passed=False,
            num_passed=3,
            num_total=5,
            error_message="Test failed",
            error_type="AssertionError",
        )
        assert not result.passed
        assert result.pass_rate == 0.6
        assert bool(result) is False

    def test_zero_total(self):
        result = VerificationResult(
            passed=False,
            num_passed=0,
            num_total=0,
        )
        assert result.pass_rate == 0.0


class TestCodeVerifier:
    """Test CodeVerifier class."""

    def test_simple_passing_code(self):
        verifier = CodeVerifier()
        code = """
def add(a, b):
    return a + b
"""
        test_cases = [
            "assert add(1, 2) == 3",
            "assert add(0, 0) == 0",
            "assert add(-1, 1) == 0",
        ]

        result = verifier.verify(code, test_cases)
        assert result.passed
        assert result.num_passed == 3
        assert result.num_total == 3

    def test_failing_code(self):
        verifier = CodeVerifier()
        code = """
def add(a, b):
    return a - b  # Bug: wrong operation
"""
        test_cases = [
            "assert add(1, 2) == 3",
        ]

        result = verifier.verify(code, test_cases)
        assert not result.passed
        assert result.num_passed == 0

    def test_syntax_error(self):
        verifier = CodeVerifier()
        code = """
def add(a, b)  # Missing colon
    return a + b
"""
        test_cases = ["assert add(1, 2) == 3"]

        result = verifier.verify(code, test_cases)
        assert not result.passed
        assert result.error_type is not None

    def test_timeout(self):
        verifier = CodeVerifier(timeout=1)
        code = """
import time
def slow():
    time.sleep(10)
    return True
"""
        test_cases = ["assert slow() == True"]

        result = verifier.verify(code, test_cases)
        assert not result.passed
        assert result.error_type == "TimeoutError"


class TestMathVerifier:
    """Test MathVerifier class."""

    def test_numeric_match(self):
        verifier = MathVerifier()
        result = verifier.verify("42", "42")
        assert result.passed

    def test_numeric_close_match(self):
        verifier = MathVerifier(tolerance=1e-6)
        result = verifier.verify("3.14159", "3.14159")
        assert result.passed

    def test_numeric_mismatch(self):
        verifier = MathVerifier()
        result = verifier.verify("42", "43")
        assert not result.passed

    def test_boxed_answer(self):
        verifier = MathVerifier()
        result = verifier.verify("\\boxed{42}", "42")
        assert result.passed

    def test_answer_prefix(self):
        verifier = MathVerifier()
        result = verifier.verify("The answer is 42", "42")
        assert result.passed

    def test_gsm8k_format(self):
        verifier = GSM8KVerifier()
        problem = {"answer": "Some reasoning... #### 72"}
        result = verifier.verify_gsm8k("72", problem)
        assert result.passed

    def test_fraction(self):
        verifier = MathVerifier()
        result = verifier.verify("1/2", "0.5")
        assert result.passed


class TestHumanEvalVerifier:
    """Test HumanEvalVerifier class."""

    def test_humaneval_problem(self):
        verifier = HumanEvalVerifier()

        problem = {
            "prompt": """def add(a: int, b: int) -> int:
    \"\"\"Add two numbers.\"\"\"
""",
            "test": """
def check(candidate):
    assert candidate(1, 2) == 3
    assert candidate(0, 0) == 0
""",
            "entry_point": "add",
        }

        code = "    return a + b"

        result = verifier.verify_humaneval(code, problem)
        assert result.passed

    def test_humaneval_failing(self):
        verifier = HumanEvalVerifier()

        problem = {
            "prompt": """def add(a: int, b: int) -> int:
    \"\"\"Add two numbers.\"\"\"
""",
            "test": """
def check(candidate):
    assert candidate(1, 2) == 3
""",
            "entry_point": "add",
        }

        code = "    return a - b"  # Wrong implementation

        result = verifier.verify_humaneval(code, problem)
        assert not result.passed


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
