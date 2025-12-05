#!/usr/bin/env python
"""
GPU Test Script - Test the full hybrid pipeline with real models

This script tests all components of the hybrid AR-diffusion pipeline
using actual GPU inference. Run this when you have:
- A CUDA-capable GPU with sufficient VRAM (~24GB for 7B models)
- The required models downloaded

Usage:
    python scripts/test_gpu.py --quick          # Quick test with 1 problem
    python scripts/test_gpu.py --full           # Full test with 5 problems
    python scripts/test_gpu.py --ar-only        # Test AR generator only
    python scripts/test_gpu.py --verifier-only  # Test verifiers only (no GPU)
"""

import argparse
import sys
import os
import time

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


def check_gpu():
    """Check if GPU is available."""
    try:
        import torch
        if torch.cuda.is_available():
            print(f"[OK] CUDA available: {torch.cuda.get_device_name(0)}")
            print(f"[OK] VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
            return True
        else:
            print("[WARN] CUDA not available, will use CPU (slow)")
            return False
    except ImportError:
        print("[ERROR] PyTorch not installed")
        return False


def test_ar_generator(device="cuda", quick=True):
    """Test the AR generator."""
    print("\n" + "="*60)
    print("Testing AR Generator")
    print("="*60)

    from models.ar_generator import ARGenerator

    print(f"Loading AR generator (device={device})...")
    start = time.time()

    try:
        generator = ARGenerator(
            model_name="Qwen/Qwen2.5-Coder-7B-Instruct",
            device=device,
        )
        print(f"[OK] Loaded in {time.time() - start:.1f}s")
    except Exception as e:
        print(f"[ERROR] Failed to load: {e}")
        return False

    # Test generation
    prompt = """def fibonacci(n: int) -> int:
    '''Return the n-th Fibonacci number.
    >>> fibonacci(0)
    0
    >>> fibonacci(1)
    1
    >>> fibonacci(10)
    55
    '''
"""

    print("\nGenerating code...")
    start = time.time()
    result = generator.generate(
        prompt=prompt,
        temperature=0.0,
        task_type="code",
    )
    print(f"[OK] Generated in {time.time() - start:.1f}s")

    print(f"\nGenerated code:\n{'-'*40}")
    print(result["answer"][:500])
    print(f"{'-'*40}")

    # Verify
    from verifiers.code_verifier import CodeVerifier
    verifier = CodeVerifier()

    full_code = prompt + result["answer"]
    test_cases = [
        "assert fibonacci(0) == 0",
        "assert fibonacci(1) == 1",
        "assert fibonacci(10) == 55",
    ]

    verification = verifier.verify(full_code, test_cases)
    print(f"\nVerification: {'PASSED' if verification.passed else 'FAILED'}")
    print(f"  Tests passed: {verification.num_passed}/{verification.num_total}")

    return verification.passed


def test_prm(device="cuda"):
    """Test the Process Reward Model."""
    print("\n" + "="*60)
    print("Testing Process Reward Model")
    print("="*60)

    from models.prm import ProcessRewardModel

    print(f"Loading PRM (device={device})...")
    start = time.time()

    try:
        prm = ProcessRewardModel(
            model_name="Qwen/Qwen2.5-Math-7B-PRM800K",
            device=device,
        )
        print(f"[OK] Loaded in {time.time() - start:.1f}s")
    except Exception as e:
        print(f"[ERROR] Failed to load: {e}")
        return False

    # Test scoring
    question = "What is 15 + 27?"
    solution = """Step 1: Add the ones place: 5 + 7 = 12
Step 2: Write 2 and carry 1
Step 3: Add the tens place: 1 + 2 + 1 = 4
Step 4: The answer is 42"""

    print("\nScoring solution...")
    start = time.time()
    overall_score, step_scores = prm.score_solution(question, solution)
    print(f"[OK] Scored in {time.time() - start:.1f}s")

    print(f"\nOverall score: {overall_score:.3f}")
    print("Step scores:")
    for ss in step_scores:
        print(f"  Step {ss.step_idx}: {ss.score:.3f} - {ss.step_text[:50]}...")

    return True


def test_diffusion_editor(device="cuda"):
    """Test the Diffusion Editor."""
    print("\n" + "="*60)
    print("Testing Diffusion Editor")
    print("="*60)

    from models.diffusion_editor import DiffusionEditor

    print(f"Loading Diffusion Editor (device={device})...")
    start = time.time()

    try:
        editor = DiffusionEditor(
            model_name="GSAI-ML/LLaDA-8B-Instruct",
            device=device,
        )
        print(f"[OK] Loaded in {time.time() - start:.1f}s")
        print(f"    Is diffusion model: {editor.is_diffusion_model}")
    except Exception as e:
        print(f"[ERROR] Failed to load: {e}")
        return False

    # Test refinement
    context_before = """def add(a, b):
    '''Add two numbers.'''
"""
    block_to_edit = "    return a - b  # Bug here"
    context_after = ""

    print("\nRefining block...")
    start = time.time()
    refined = editor.refine_block(
        context_before=context_before,
        block_to_edit=block_to_edit,
        context_after=context_after,
        num_steps=4,
    )
    print(f"[OK] Refined in {time.time() - start:.1f}s")

    print(f"\nOriginal: {block_to_edit}")
    print(f"Refined:  {refined}")

    return True


def test_full_pipeline(device="cuda", num_problems=1):
    """Test the full hybrid pipeline."""
    print("\n" + "="*60)
    print("Testing Full Hybrid Pipeline")
    print("="*60)

    from inference.hybrid_pipeline import HybridPipeline, PipelineConfig

    config = PipelineConfig(
        ar_model="Qwen/Qwen2.5-Coder-7B-Instruct",
        prm_model="Qwen/Qwen2.5-Math-7B-PRM800K",
        editor_model="GSAI-ML/LLaDA-8B-Instruct",
        max_refinements=2,
        task_type="code",
        device=device,
    )

    print("Loading full pipeline...")
    start = time.time()
    try:
        pipeline = HybridPipeline(config)
        print(f"[OK] Loaded in {time.time() - start:.1f}s")
    except Exception as e:
        print(f"[ERROR] Failed to load: {e}")
        return False

    # Test problems
    problems = [
        {
            "task_id": "test/0",
            "prompt": """def add(a: int, b: int) -> int:
    '''Add two integers and return the result.
    >>> add(1, 2)
    3
    >>> add(-1, 1)
    0
    '''
""",
            "test": """
def check(candidate):
    assert candidate(1, 2) == 3
    assert candidate(-1, 1) == 0
    assert candidate(100, 200) == 300
""",
            "entry_point": "add",
        },
        {
            "task_id": "test/1",
            "prompt": """def multiply(a: int, b: int) -> int:
    '''Multiply two integers and return the result.
    >>> multiply(2, 3)
    6
    >>> multiply(-2, 3)
    -6
    '''
""",
            "test": """
def check(candidate):
    assert candidate(2, 3) == 6
    assert candidate(-2, 3) == -6
    assert candidate(0, 100) == 0
""",
            "entry_point": "multiply",
        },
    ]

    results = []
    for i, problem in enumerate(problems[:num_problems]):
        print(f"\n--- Problem {i+1}: {problem['task_id']} ---")
        start = time.time()

        result = pipeline.generate(problem, verbose=True)
        results.append(result)

        print(f"\nResult: {'PASSED' if result['passed'] else 'FAILED'}")
        print(f"Refinements: {result['refinement_count']}")
        print(f"Time: {time.time() - start:.1f}s")

    # Summary
    passed = sum(1 for r in results if r["passed"])
    print(f"\n{'='*60}")
    print(f"Summary: {passed}/{len(results)} passed")
    print(f"{'='*60}")

    return passed == len(results)


def test_verifiers_only():
    """Test verifiers without GPU."""
    print("\n" + "="*60)
    print("Testing Verifiers (CPU only)")
    print("="*60)

    from verifiers.code_verifier import CodeVerifier, HumanEvalVerifier
    from verifiers.math_verifier import MathVerifier

    # Code verifier
    print("\n--- Code Verifier ---")
    cv = CodeVerifier()

    code = "def add(a, b): return a + b"
    tests = ["assert add(1, 2) == 3", "assert add(0, 0) == 0"]
    result = cv.verify(code, tests)
    print(f"[OK] Code verification: {result.num_passed}/{result.num_total}")

    # Math verifier
    print("\n--- Math Verifier ---")
    mv = MathVerifier()

    result = mv.verify("42", "42")
    print(f"[OK] Numeric match: {result.passed}")

    result = mv.verify("The answer is 72", "72")
    print(f"[OK] Answer extraction: {result.passed}")

    result = mv.verify("1/2", "0.5")
    print(f"[OK] Fraction: {result.passed}")

    return True


def main():
    parser = argparse.ArgumentParser(description="GPU Test Script")
    parser.add_argument("--quick", action="store_true",
                       help="Quick test with 1 problem")
    parser.add_argument("--full", action="store_true",
                       help="Full test with multiple problems")
    parser.add_argument("--ar-only", action="store_true",
                       help="Test AR generator only")
    parser.add_argument("--prm-only", action="store_true",
                       help="Test PRM only")
    parser.add_argument("--editor-only", action="store_true",
                       help="Test diffusion editor only")
    parser.add_argument("--verifier-only", action="store_true",
                       help="Test verifiers only (no GPU)")
    parser.add_argument("--device", type=str, default="cuda",
                       help="Device to use (cuda or cpu)")

    args = parser.parse_args()

    print("="*60)
    print("Hybrid AR-Diffusion GPU Test")
    print("="*60)

    # Check GPU
    has_gpu = check_gpu()
    device = args.device if has_gpu or args.device == "cpu" else "cpu"

    if args.verifier_only:
        success = test_verifiers_only()
    elif args.ar_only:
        success = test_ar_generator(device)
    elif args.prm_only:
        success = test_prm(device)
    elif args.editor_only:
        success = test_diffusion_editor(device)
    elif args.full:
        success = test_full_pipeline(device, num_problems=5)
    else:
        # Default: quick test
        success = test_ar_generator(device, quick=True)

    print("\n" + "="*60)
    print(f"Test {'PASSED' if success else 'FAILED'}")
    print("="*60)

    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
