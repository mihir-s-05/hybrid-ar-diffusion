"""
Code Verifier - Execute code against unit tests
Uses sandboxed execution for safety

Security Note:
This verifier executes arbitrary code with configurable sandboxing levels:
- "subprocess": Process isolation with restricted environment (default)
- "restricted": Uses RestrictedPython for AST-level restrictions
- "docker": Full container isolation (requires Docker)

Choose based on your threat model and performance requirements.
"""
import os
import platform
import re
import subprocess
import sys
import tempfile
from enum import Enum
from typing import Dict, List, Literal, Optional

from .base_verifier import BaseVerifier, VerificationResult


class SandboxMode(Enum):
    """Sandbox isolation levels for code execution."""
    SUBPROCESS = "subprocess"  # Process isolation with restricted env
    RESTRICTED = "restricted"  # RestrictedPython AST restrictions
    KERNEL = "kernel"  # Resource-limited subprocess via kernel rlimits (POSIX)


# Minimal safe environment for code execution
def _get_safe_env() -> Dict[str, str]:
    """Create a minimal safe environment for subprocess execution."""
    safe_env = {
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONHASHSEED": "0",  # Deterministic hashing
    }

    # Only copy essential path variables
    for key in ["PATH", "PYTHONPATH", "SYSTEMROOT", "TEMP", "TMP"]:
        if key in os.environ:
            safe_env[key] = os.environ[key]

    # On Windows, we need these for Python to work
    if platform.system() == "Windows":
        for key in ["USERPROFILE", "APPDATA", "LOCALAPPDATA"]:
            if key in os.environ:
                safe_env[key] = os.environ[key]

    return safe_env


def _check_restricted_python_available() -> bool:
    """Check if RestrictedPython is installed."""
    try:
        import RestrictedPython
        return True
    except ImportError:
        return False


class CodeVerifier(BaseVerifier):
    """
    Verify code by executing against unit tests.

    Args:
        timeout: Maximum execution time in seconds
        max_output_size: Maximum output size in characters
        sandbox_mode: Isolation level ("subprocess", "restricted", or "kernel")

    Security measures by mode:
    - subprocess: Process isolation, restricted env, temp directory
    - restricted: AST-level restrictions via RestrictedPython (safer but may break valid code)
    - kernel: POSIX rlimits for CPU/memory/files (no container runtime required)
    """

    def __init__(
        self,
        timeout: int = 10,
        max_output_size: int = 100000,
        sandbox_mode: str = "subprocess",
    ):
        super().__init__(timeout)
        self.max_output_size = max_output_size

        # Validate and set sandbox mode
        try:
            self.sandbox_mode = SandboxMode(sandbox_mode)
        except ValueError:
            valid_modes = [m.value for m in SandboxMode]
            raise ValueError(f"Invalid sandbox_mode '{sandbox_mode}'. Must be one of: {valid_modes}")

        # Check availability for non-subprocess modes
        if self.sandbox_mode == SandboxMode.RESTRICTED and not _check_restricted_python_available():
            raise ImportError(
                "RestrictedPython not installed. Install with: pip install RestrictedPython"
            )

    def verify(
        self,
        code: str,
        test_cases: List[str],
        entry_point: str = None,
        **kwargs,
    ) -> VerificationResult:
        """
        Execute code against test cases.

        Args:
            code: The generated code to test
            test_cases: List of assertion strings (e.g., ["assert add(1, 2) == 3"])
            entry_point: Function name (reserved for subclass use, not used in base class).
                         For HumanEval-style verification, use HumanEvalVerifier instead.

        Returns:
            VerificationResult with pass/fail status and details

        Note:
            This method executes test_cases directly. The entry_point parameter
            is provided for API compatibility with HumanEvalVerifier but is not
            used by this base class since test_cases should already reference
            the correct function names.
        """
        # Combine code with tests
        test_code = self._prepare_test_code(code, test_cases)

        # Execute in sandboxed environment
        try:
            result = self._execute_sandboxed(test_code, len(test_cases))
            return result
        except Exception as e:
            return VerificationResult(
                passed=False,
                num_passed=0,
                num_total=len(test_cases),
                error_message=str(e),
                error_type=type(e).__name__,
            )

    def _prepare_test_code(
        self, code: str, test_cases: List[str]
    ) -> str:
        """Prepare executable test code."""
        num_tests = len(test_cases)
        test_code = f"""
{code}

# Test execution
_passed = 0
_failed = []
_total = {num_tests}

"""
        for i, test in enumerate(test_cases):
            test_code += f"""
try:
    {test}
    _passed += 1
except AssertionError as e:
    _failed.append("Test {i}: " + str(e))
except Exception as e:
    _failed.append("Test {i}: " + type(e).__name__ + ": " + str(e))
"""

        test_code += """
print(f"PASSED: {_passed}/{_total}")
if _failed:
    print("FAILED TESTS:")
    for f in _failed:
        print(f"  {f}")
"""
        return test_code

    def _execute_sandboxed(
        self, code: str, num_tests: int = 0
    ) -> VerificationResult:
        """Execute code using the configured sandbox mode."""
        if self.sandbox_mode == SandboxMode.SUBPROCESS:
            return self._execute_subprocess(code, num_tests)
        elif self.sandbox_mode == SandboxMode.RESTRICTED:
            return self._execute_restricted(code, num_tests)
        elif self.sandbox_mode == SandboxMode.KERNEL:
            return self._execute_kernel(code, num_tests)
        else:
            raise ValueError(f"Unknown sandbox mode: {self.sandbox_mode}")

    def _execute_kernel(self, code: str, num_tests: int = 0) -> VerificationResult:
        """
        Execute code in a subprocess with kernel-enforced rlimits (POSIX only).

        Limits:
        - CPU time limited to timeout seconds
        - Address space limited (default 512MB)
        - File size limited (10MB)
        - Process count and open files capped
        """
        try:
            import resource
        except ImportError:
            return VerificationResult(
                passed=False,
                num_passed=0,
                num_total=num_tests,
                error_message="Kernel sandbox unavailable on this platform",
                error_type="SandboxUnavailable",
            )

        temp_dir = tempfile.mkdtemp(prefix="kernel_verify_")
        temp_path = os.path.join(temp_dir, "test_code.py")

        def _limit_resources():
            # CPU time (soft, hard)
            resource.setrlimit(resource.RLIMIT_CPU, (self.timeout, self.timeout + 1))
            # Address space (512 MB)
            mem_limit = 512 * 1024 * 1024
            resource.setrlimit(resource.RLIMIT_AS, (mem_limit, mem_limit))
            # File size (10 MB)
            resource.setrlimit(resource.RLIMIT_FSIZE, (10 * 1024 * 1024, 10 * 1024 * 1024))
            # Number of processes
            resource.setrlimit(resource.RLIMIT_NPROC, (1, 1))
            # Open files
            resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))

        try:
            with open(temp_path, "w", encoding="utf-8") as f:
                f.write(code)

            result = subprocess.run(
                [sys.executable, "-I", temp_path],
                capture_output=True,
                text=True,
                timeout=self.timeout + 1,
                env=_get_safe_env(),
                cwd=temp_dir,
                preexec_fn=_limit_resources,
            )

            stdout = result.stdout
            stderr = result.stderr

            if "PASSED:" in stdout:
                match = re.search(r"PASSED: (\d+)/(\d+)", stdout)
                if match:
                    passed = int(match.group(1))
                    total = int(match.group(2))
                    failed = []
                    if "FAILED TESTS:" in stdout:
                        failed_section = stdout.split("FAILED TESTS:")[1]
                        failed = [
                            line.strip()
                            for line in failed_section.split("\n")
                            if line.strip()
                        ]
                    return VerificationResult(
                        passed=(passed == total),
                        num_passed=passed,
                        num_total=total,
                        failed_tests=failed if failed else None,
                    )

            return VerificationResult(
                passed=False,
                num_passed=0,
                num_total=num_tests,
                error_message=stderr or stdout or "Unknown error",
                error_type="ExecutionError",
            )
        except subprocess.TimeoutExpired:
            return VerificationResult(
                passed=False,
                num_passed=0,
                num_total=num_tests,
                error_message="Execution timed out",
                error_type="TimeoutError",
            )
        finally:
            try:
                import shutil
                shutil.rmtree(temp_dir, ignore_errors=True)
            except Exception:
                pass

    def _execute_subprocess(
        self, code: str, num_tests: int = 0
    ) -> VerificationResult:
        """Execute code in sandboxed subprocess with security restrictions."""
        # Create temp file in isolated temp directory
        temp_dir = tempfile.mkdtemp(prefix="code_verify_")
        temp_path = os.path.join(temp_dir, "test_code.py")

        try:
            with open(temp_path, "w", encoding="utf-8") as f:
                f.write(code)

            # Use minimal safe environment
            safe_env = _get_safe_env()

            result = subprocess.run(
                [sys.executable, "-I", temp_path],  # -I: isolated mode (no user site)
                capture_output=True,
                text=True,
                timeout=self.timeout,
                env=safe_env,
                cwd=temp_dir,  # Run in isolated directory
            )

            stdout = result.stdout
            stderr = result.stderr

            # Parse results
            if "PASSED:" in stdout:
                match = re.search(r"PASSED: (\d+)/(\d+)", stdout)
                if match:
                    passed = int(match.group(1))
                    total = int(match.group(2))

                    # Extract failed tests
                    failed = []
                    if "FAILED TESTS:" in stdout:
                        failed_section = stdout.split("FAILED TESTS:")[1]
                        failed = [
                            line.strip()
                            for line in failed_section.split("\n")
                            if line.strip()
                        ]

                    return VerificationResult(
                        passed=(passed == total),
                        num_passed=passed,
                        num_total=total,
                        failed_tests=failed if failed else None,
                    )

            # Execution error
            return VerificationResult(
                passed=False,
                num_passed=0,
                num_total=num_tests,
                error_message=stderr or stdout or "Unknown error",
                error_type="ExecutionError",
            )

        except subprocess.TimeoutExpired:
            return VerificationResult(
                passed=False,
                num_passed=0,
                num_total=num_tests,
                error_message="Execution timed out",
                error_type="TimeoutError",
            )
        finally:
            # Clean up temp directory
            try:
                import shutil
                shutil.rmtree(temp_dir, ignore_errors=True)
            except Exception:
                pass

    def _execute_restricted(
        self, code: str, num_tests: int = 0
    ) -> VerificationResult:
        """
        Execute code using RestrictedPython for AST-level restrictions.

        Runs in a subprocess to provide timeout and resource isolation.
        """
        # RestrictedPython still runs in-process, which is risky for timeouts.
        # We wrap it in a subprocess for proper isolation.
        import json

        # Create a wrapper script that uses RestrictedPython
        wrapper_code = '''
import sys
import json

try:
    from RestrictedPython import compile_restricted, safe_globals
    from RestrictedPython.Guards import safe_builtins, guarded_iter_unpack_sequence
    from RestrictedPython.Eval import default_guarded_getiter, default_guarded_getitem
except ImportError:
    print(json.dumps({"error": "RestrictedPython not installed", "type": "ImportError"}))
    sys.exit(1)

code = """
%s
"""

try:
    byte_code = compile_restricted(code, filename="<test>", mode="exec")

    if byte_code.errors:
        print(json.dumps({"error": str(byte_code.errors), "type": "CompilationError"}))
        sys.exit(1)

    restricted_globals = safe_globals.copy()
    restricted_globals["__builtins__"] = safe_builtins.copy()
    restricted_globals["_getiter_"] = default_guarded_getiter
    restricted_globals["_getitem_"] = default_guarded_getitem
    restricted_globals["_iter_unpack_sequence_"] = guarded_iter_unpack_sequence

    import math
    for name in ["sqrt", "sin", "cos", "tan", "log", "exp", "floor", "ceil", "abs"]:
        if hasattr(math, name):
            restricted_globals[name] = getattr(math, name)

    restricted_locals = {}
    exec(byte_code.code, restricted_globals, restricted_locals)

    passed = restricted_locals.get("_passed", 0)
    total = restricted_locals.get("_total", %d)
    print(json.dumps({"passed": passed, "total": total}))

except Exception as e:
    print(json.dumps({"error": str(e), "type": type(e).__name__}))
    sys.exit(1)
''' % (code.replace('"""', '\\"\\"\\"'), num_tests)

        temp_dir = tempfile.mkdtemp(prefix="restricted_verify_")
        temp_path = os.path.join(temp_dir, "restricted_test.py")

        try:
            with open(temp_path, "w", encoding="utf-8") as f:
                f.write(wrapper_code)

            result = subprocess.run(
                [sys.executable, temp_path],
                capture_output=True,
                text=True,
                timeout=self.timeout,
                env=_get_safe_env(),
                cwd=temp_dir,
            )

            if result.returncode == 0:
                try:
                    data = json.loads(result.stdout.strip())
                    passed = data.get("passed", 0)
                    total = data.get("total", num_tests)
                    return VerificationResult(
                        passed=(passed == total),
                        num_passed=passed,
                        num_total=total,
                    )
                except json.JSONDecodeError:
                    pass

            # Try to parse error from output
            try:
                data = json.loads(result.stdout.strip())
                return VerificationResult(
                    passed=False,
                    num_passed=0,
                    num_total=num_tests,
                    error_message=data.get("error", "Unknown error"),
                    error_type=data.get("type", "ExecutionError"),
                )
            except json.JSONDecodeError:
                return VerificationResult(
                    passed=False,
                    num_passed=0,
                    num_total=num_tests,
                    error_message=result.stderr or result.stdout or "Unknown error",
                    error_type="ExecutionError",
                )

        except subprocess.TimeoutExpired:
            return VerificationResult(
                passed=False,
                num_passed=0,
                num_total=num_tests,
                error_message="RestrictedPython execution timed out",
                error_type="TimeoutError",
            )
        finally:
            try:
                import shutil
                shutil.rmtree(temp_dir, ignore_errors=True)
            except Exception:
                pass

class HumanEvalVerifier(CodeVerifier):
    """Specialized verifier for HumanEval format."""

    def verify_humaneval(self, code: str, problem: Dict) -> VerificationResult:
        """Verify HumanEval problem."""
        # HumanEval provides test cases in specific format
        test = problem.get("test", "")
        entry_point = problem.get("entry_point", "")
        prompt = problem.get("prompt", "")

        # Combine prompt (function signature) + generated code + test
        full_code = prompt + code + "\n" + test

        # Add check function call
        if entry_point:
            full_code += f"\ncheck({entry_point})"

        return self._execute_humaneval(full_code)

    def _execute_humaneval(self, code: str) -> VerificationResult:
        """Execute HumanEval style code with sandboxing."""
        # Create temp file in isolated temp directory
        temp_dir = tempfile.mkdtemp(prefix="humaneval_verify_")
        temp_path = os.path.join(temp_dir, "test_code.py")

        try:
            with open(temp_path, "w", encoding="utf-8") as f:
                f.write(code)

            # Use minimal safe environment
            safe_env = _get_safe_env()

            result = subprocess.run(
                [sys.executable, "-I", temp_path],  # -I: isolated mode
                capture_output=True,
                text=True,
                timeout=self.timeout,
                env=safe_env,
                cwd=temp_dir,
            )

            if result.returncode == 0:
                return VerificationResult(
                    passed=True,
                    num_passed=1,
                    num_total=1,
                )
            else:
                return VerificationResult(
                    passed=False,
                    num_passed=0,
                    num_total=1,
                    error_message=result.stderr or result.stdout,
                    error_type="AssertionError"
                    if "AssertionError" in result.stderr
                    else "ExecutionError",
                )

        except subprocess.TimeoutExpired:
            return VerificationResult(
                passed=False,
                num_passed=0,
                num_total=1,
                error_message="Execution timed out",
                error_type="TimeoutError",
            )
        finally:
            # Clean up temp directory
            try:
                import shutil
                shutil.rmtree(temp_dir, ignore_errors=True)
            except Exception:
                pass


class MBPPVerifier(CodeVerifier):
    """Specialized verifier for MBPP format."""

    def verify_mbpp(self, code: str, problem: Dict) -> VerificationResult:
        """Verify MBPP problem."""
        test_list = problem.get("test_list", [])
        test_setup = problem.get("test_setup_code", "")

        # Build test code
        test_code = test_setup + "\n" if test_setup else ""
        test_code += code + "\n"

        # Convert test assertions
        test_cases = []
        for test in test_list:
            test_cases.append(test)

        return self.verify(test_code, test_cases)
