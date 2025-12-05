"""
Base Verifier - Abstract interface for all verifiers
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional, List, Any


@dataclass
class VerificationResult:
    """Result of a verification attempt."""

    passed: bool
    num_passed: int
    num_total: int
    error_message: Optional[str] = None
    error_type: Optional[str] = None
    failed_tests: Optional[List[str]] = None
    details: Optional[dict] = None

    @property
    def pass_rate(self) -> float:
        """Calculate pass rate as a fraction."""
        if self.num_total == 0:
            return 0.0
        return self.num_passed / self.num_total

    def __bool__(self) -> bool:
        """Allow using VerificationResult in boolean context."""
        return self.passed


class BaseVerifier(ABC):
    """Abstract base class for all verifiers."""

    def __init__(self, timeout: int = 10):
        self.timeout = timeout

    @abstractmethod
    def verify(self, solution: Any, expected: Any, **kwargs) -> VerificationResult:
        """
        Verify a solution against expected output.

        Args:
            solution: The generated solution to verify
            expected: The expected correct answer or test cases
            **kwargs: Additional verification parameters

        Returns:
            VerificationResult with pass/fail status and details
        """
        pass

    def batch_verify(
        self,
        solutions: List[Any],
        expected: List[Any],
        **kwargs,
    ) -> List[VerificationResult]:
        """
        Verify multiple solutions.

        Args:
            solutions: List of solutions to verify
            expected: List of expected outputs
            **kwargs: Additional verification parameters

        Returns:
            List of VerificationResults
        """
        results = []
        for sol, exp in zip(solutions, expected):
            result = self.verify(sol, exp, **kwargs)
            results.append(result)
        return results
