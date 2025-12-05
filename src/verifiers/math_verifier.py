"""
Math Verifier - Verify mathematical answers
Supports numeric comparison and symbolic evaluation

Security Note:
SymPy's sympify can execute arbitrary code if not used carefully.
We use evaluate=False and a restricted namespace to prevent code execution.
"""
import re
from typing import Union, Optional
from .base_verifier import BaseVerifier, VerificationResult

try:
    import sympy
    from sympy import simplify, sympify, Eq, Symbol, Integer, Float, Rational
    from sympy.parsing.latex import parse_latex
    from sympy.core.numbers import NumberSymbol

    SYMPY_AVAILABLE = True

    # Safe namespace for sympify - only allow mathematical objects
    SAFE_SYMPY_LOCALS = {
        "Symbol": Symbol,
        "Integer": Integer,
        "Float": Float,
        "Rational": Rational,
        "pi": sympy.pi,
        "e": sympy.E,
        "I": sympy.I,
        "oo": sympy.oo,
        "sqrt": sympy.sqrt,
        "sin": sympy.sin,
        "cos": sympy.cos,
        "tan": sympy.tan,
        "log": sympy.log,
        "exp": sympy.exp,
        "abs": sympy.Abs,
    }
except ImportError:
    SYMPY_AVAILABLE = False
    SAFE_SYMPY_LOCALS = {}


class MathVerifier(BaseVerifier):
    """Verify mathematical answers with numeric and symbolic comparison."""

    def __init__(
        self,
        timeout: int = 10,
        tolerance: float = 1e-6,
        use_symbolic: bool = True,
    ):
        super().__init__(timeout)
        self.tolerance = tolerance
        self.use_symbolic = use_symbolic and SYMPY_AVAILABLE

    def verify(
        self,
        answer: Union[str, float],
        expected: Union[str, float],
        **kwargs,
    ) -> VerificationResult:
        """
        Verify a mathematical answer.

        Args:
            answer: The generated answer
            expected: The expected correct answer

        Returns:
            VerificationResult with pass/fail status
        """
        # Clean and normalize answers
        answer_clean = self._normalize_answer(str(answer))
        expected_clean = self._normalize_answer(str(expected))

        # Try numeric comparison first
        try:
            answer_num = self._extract_number(answer_clean)
            expected_num = self._extract_number(expected_clean)

            if answer_num is not None and expected_num is not None:
                if abs(answer_num - expected_num) < self.tolerance:
                    return VerificationResult(
                        passed=True,
                        num_passed=1,
                        num_total=1,
                        details={"method": "numeric", "answer": answer_num},
                    )
                else:
                    return VerificationResult(
                        passed=False,
                        num_passed=0,
                        num_total=1,
                        error_message=f"Expected {expected_num}, got {answer_num}",
                        details={"method": "numeric"},
                    )
        except Exception:
            pass

        # Try symbolic comparison if available
        if self.use_symbolic:
            try:
                result = self._symbolic_compare(answer_clean, expected_clean)
                if result is not None:
                    return result
            except Exception:
                pass

        # Fall back to string comparison
        if answer_clean == expected_clean:
            return VerificationResult(
                passed=True,
                num_passed=1,
                num_total=1,
                details={"method": "string"},
            )

        return VerificationResult(
            passed=False,
            num_passed=0,
            num_total=1,
            error_message=f"Expected '{expected_clean}', got '{answer_clean}'",
            details={"method": "string"},
        )

    def verify_math(
        self,
        answer: str,
        expected: str,
    ) -> VerificationResult:
        """Alias for verify() with clearer naming."""
        return self.verify(answer, expected)

    def _normalize_answer(self, answer: str) -> str:
        """Normalize answer string for comparison."""
        # Remove common formatting
        answer = answer.strip()

        # Remove LaTeX boxed notation
        answer = re.sub(r"\\boxed\{([^}]+)\}", r"\1", answer)

        # Remove dollar signs (LaTeX math mode)
        answer = answer.replace("$", "")

        # Remove common prefixes
        prefixes = [
            "The answer is",
            "The final answer is",
            "Answer:",
            "####",
        ]
        for prefix in prefixes:
            if answer.lower().startswith(prefix.lower()):
                answer = answer[len(prefix) :].strip()

        # Remove trailing periods
        answer = answer.rstrip(".")

        # Normalize whitespace
        answer = " ".join(answer.split())

        return answer

    def _extract_number(self, text: str) -> Optional[float]:
        """Extract a numeric value from text."""
        # Try direct conversion
        try:
            return float(text)
        except ValueError:
            pass

        # Try extracting fraction first (more specific pattern)
        fraction_match = re.search(r"(-?\d+)/(\d+)", text)
        if fraction_match:
            try:
                num = float(fraction_match.group(1))
                denom = float(fraction_match.group(2))
                if denom != 0:
                    return num / denom
            except (ValueError, ZeroDivisionError):
                pass

        # Try extracting simple number
        number_match = re.search(r"(-?\d+\.?\d*)", text)
        if number_match:
            try:
                return float(number_match.group(1))
            except ValueError:
                pass

        return None

    def _symbolic_compare(
        self, answer: str, expected: str
    ) -> Optional[VerificationResult]:
        """
        Compare answers symbolically using SymPy.

        Security: Runs in subprocess with timeout for isolation.
        """
        if not SYMPY_AVAILABLE:
            return None

        # Sanitize input - remove potentially dangerous patterns
        for expr in [answer, expected]:
            # Block import, exec, eval, open, etc.
            if any(kw in expr.lower() for kw in ["import", "exec", "eval", "open", "__"]):
                return None

        # Run sympify in subprocess for isolation
        return self._symbolic_compare_isolated(answer, expected)

    def _symbolic_compare_isolated(
        self, answer: str, expected: str
    ) -> Optional[VerificationResult]:
        """Run symbolic comparison in isolated subprocess."""
        import subprocess
        import tempfile
        import json
        import os
        import sys

        # Create wrapper script
        wrapper_code = '''
import sys
import json

try:
    from sympy import simplify, sympify, Symbol, Integer, Float, Rational
    import sympy

    SAFE_LOCALS = {
        "Symbol": Symbol, "Integer": Integer, "Float": Float, "Rational": Rational,
        "pi": sympy.pi, "e": sympy.E, "I": sympy.I, "oo": sympy.oo,
        "sqrt": sympy.sqrt, "sin": sympy.sin, "cos": sympy.cos, "tan": sympy.tan,
        "log": sympy.log, "exp": sympy.exp, "abs": sympy.Abs,
    }

    answer = %r
    expected = %r
    tolerance = %r

    answer_expr = sympify(answer, locals=SAFE_LOCALS, evaluate=False)
    expected_expr = sympify(expected, locals=SAFE_LOCALS, evaluate=False)

    diff = simplify(answer_expr - expected_expr)

    if diff == 0:
        print(json.dumps({"passed": True, "method": "symbolic"}))
    else:
        try:
            diff_val = float(diff.evalf())
            if abs(diff_val) < tolerance:
                print(json.dumps({"passed": True, "method": "symbolic_numeric"}))
            else:
                print(json.dumps({"passed": False, "method": "symbolic", "error": f"{answer} != {expected}"}))
        except:
            print(json.dumps({"passed": False, "method": "symbolic", "error": f"{answer} != {expected}"}))

except Exception as e:
    print(json.dumps({"error": str(e), "type": type(e).__name__}))
    sys.exit(1)
''' % (answer, expected, self.tolerance)

        temp_dir = tempfile.mkdtemp(prefix="sympy_verify_")
        temp_path = os.path.join(temp_dir, "sympy_test.py")

        try:
            with open(temp_path, "w", encoding="utf-8") as f:
                f.write(wrapper_code)

            result = subprocess.run(
                [sys.executable, "-I", temp_path],
                capture_output=True,
                text=True,
                timeout=self.timeout,
            )

            if result.returncode == 0:
                try:
                    data = json.loads(result.stdout.strip())
                    if data.get("passed"):
                        return VerificationResult(
                            passed=True,
                            num_passed=1,
                            num_total=1,
                            details={"method": data.get("method", "symbolic")},
                        )
                    else:
                        return VerificationResult(
                            passed=False,
                            num_passed=0,
                            num_total=1,
                            error_message=data.get("error", "Symbolic comparison failed"),
                            details={"method": data.get("method", "symbolic")},
                        )
                except json.JSONDecodeError:
                    pass

            return None  # Fall back to other methods

        except subprocess.TimeoutExpired:
            return None  # Fall back to other methods
        except Exception:
            return None
        finally:
            try:
                import shutil
                shutil.rmtree(temp_dir, ignore_errors=True)
            except Exception:
                pass


class GSM8KVerifier(MathVerifier):
    """Specialized verifier for GSM8K format."""

    def verify_gsm8k(self, answer: str, problem: dict) -> VerificationResult:
        """Verify GSM8K problem."""
        # GSM8K answers are in format: "... #### <number>"
        expected = problem.get("answer", "")

        # Extract the numeric answer after ####
        if "####" in expected:
            expected = expected.split("####")[-1].strip()

        return self.verify(answer, expected)

    def extract_answer_from_solution(self, solution: str) -> str:
        """Extract the final answer from a GSM8K-style solution."""
        # Look for #### pattern
        if "####" in solution:
            return solution.split("####")[-1].strip()

        # Look for "The answer is" pattern
        patterns = [
            r"[Tt]he (?:final )?answer is[:\s]*(-?[\d.,]+)",
            r"=\s*(-?[\d.,]+)\s*$",
        ]

        for pattern in patterns:
            match = re.search(pattern, solution)
            if match:
                return match.group(1).replace(",", "")

        # Return the last number in the solution
        numbers = re.findall(r"-?[\d.,]+", solution)
        if numbers:
            return numbers[-1].replace(",", "")

        return solution


class MATHVerifier(MathVerifier):
    """Specialized verifier for MATH (competition math) format."""

    def verify_math_dataset(
        self, answer: str, problem: dict
    ) -> VerificationResult:
        """Verify MATH dataset problem."""
        expected = problem.get("answer", problem.get("solution", ""))

        # Extract boxed answer from solution if present
        boxed_match = re.search(r"\\boxed\{([^}]+)\}", expected)
        if boxed_match:
            expected = boxed_match.group(1)

        return self.verify(answer, expected)
