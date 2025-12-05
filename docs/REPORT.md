# Hybrid AR-Diffusion: Detailed System Report

## Motivation and goals
- Improve code and math generation reliability by combining strengths of different model families:
  - **Autoregressive (AR)** models draft quickly and handle structure.
  - **Diffusion-style editors** are better at localized edits.
  - **External verifiers** provide hard-oracle feedback (unit tests, numeric/symbolic math checks).
  - **Process reward models (PRMs)** estimate step/block quality to target fixes.
- Principle: only refine when the oracle says the draft is wrong; avoid self-correction without signals.

## High-level architecture
```
User prompt → AR Generator → Draft → Verifier
                                   │
                             pass? │ yes → return
                                   │ no
                           PRM scores blocks
                                   │
                         Decision Controller
                      (accept / refine / regenerate)
                                   │
                   Diffusion Editor refines blocks
                                   │
                              Re-verify (loop)
```
- Orchestration lives in `src/inference/hybrid_pipeline.py`.
- Tasks: code (HumanEval harness wired by default; MBPP requires swapping in `MBPPVerifier`/`CodeVerifier`) or math (GSM8K/MATH style).

## Control flow (HybridPipeline.generate)
1) **Draft**: AR generator produces a chain-of-thought response and an extracted answer plus block splits.  
2) **Verify**: Code → HumanEval harness (swap in `MBPPVerifier`/`CodeVerifier` for other test suites); Math → numeric/symbolic check with tolerance.  
3) If pass → return result (tracks whether it passed on first try).  
4) If fail → score blocks with PRM and overall solution score.  
5) **Decision** (`DecisionController`):  
   - Accept if verifier passed.  
   - If budgets exhausted → abort.  
   - If no progress or no low-confidence blocks → regenerate (new AR draft).  
   - Else refine k lowest-confidence blocks.  
6) **Refine** (`DiffusionEditor`): masked diffusion (LLaDA) on targeted blocks; falls back to prompt-based editing if diffusion weights unavailable.  
7) Loop verification until pass or budgets hit.  
8) `generate_with_sampling` optionally produces N drafts, returns first passing sample; otherwise ranks by PRM and enters refinement.

## Key components
- **AR generator (`src/models/ar_generator.py`)**  
  - Qwen chat models by default (code or math variants).  
  - Formats prompts with optional CoT; extracts answer (code block or numeric) and splits into logical blocks (functions/statements) or reasoning steps.
- **Verifiers (`src/verifiers/*`)**  
  - Code: `HumanEvalVerifier` is instantiated for the hybrid pipeline; `MBPPVerifier`/`CodeVerifier` are available for MBPP or custom tests. Sandbox modes: `subprocess`, `restricted` (RestrictedPython), `kernel` (POSIX rlimits). Docker support is not implemented.  
  - Math: numeric comparison with tolerance, symbolic comparison via Sympy in a subprocess (tolerant of boxed/latex patterns).
- **Process Reward Model (`src/models/prm.py`)**  
  - Scores steps and blocks; supports token-classification PRM or prompt-based fallback.  
  - Provides lowest-confidence block indices and best-of-n ranking utilities.
- **Diffusion editor (`src/models/diffusion_editor.py`)**  
  - LLaDA-style masked diffusion to rewrite masked spans; otherwise prompt-based block editing.  
  - Reconstructs the full response and re-extracts the answer.
- **Decision controller (`src/models/controller.py`)**  
  - Budgets: max refinements vs regenerations.  
  - Progress check to avoid oscillation; regenerates when stuck or when no low-confidence blocks remain.  
  - Tracks stats for analysis.

## Data handling and blocks
- Blocks are token-length–bounded slices to enable localized edits.  
- Code blocks split on logical boundaries (functions, decorators, large comments); math blocks split on reasoning steps/markers.  
- Block scores come from PRM; editor refines only selected indices to reduce diffusion cost and regression risk.

## Training pipelines
- **PRM training (`src/training/train_prm.py`)**  
  - Uses TRL `PRMTrainer`; step-token labeling (`<extra_0>`).  
  - Dataset example: Math-Shepherd (`peiyi9979/math-shepherd-mistral-7b-prm`).  
  - Hyperparams via `PRMTrainingConfig`.
- **Diffusion editor training (`src/training/train_editor.py`)**  
  - Masked diffusion objective: mask a random span of the correct solution and predict targets.  
  - Needs wrong→right pairs (`data/wrong_right_pairs/pairs.jsonl`).  
  - Pair collection (`src/training/collect_pairs.py`, `src/data/wrong_right_collector.py`): sample AR outputs, verify, pair failing samples with passing ones (or canonical solutions), optionally align blocks.

## Evaluation and usage
- Code: `python -m src.evaluation.evaluate_code --task humaneval|mbpp ...` (hybrid path uses HumanEval verification; MBPP requires swapping in `MBPPVerifier`/`CodeVerifier` or running with `--baseline_only`.)  
- Math: `python -m src.evaluation.evaluate_math --task gsm8k|math ...`  
- Batch runner: `scripts/run_evaluation.py` to loop tasks with shared settings.  
- Baselines (no refinement) available in the same modules for comparison.

## Configuration
- YAML presets: `configs/base_config.yaml`, `configs/code_config.yaml`, `configs/math_config.yaml`.  
- `PipelineConfig.from_yaml` flattens nested YAML into runtime settings (models, refinement budgets, blocks, verification).  
- Override at CLI for model names, refinement limits, output dirs, temperature, etc.

## Operational considerations
- Heavy models (Qwen, LLaDA) download on first use; set `HF_HOME` / `TRANSFORMERS_CACHE` to persist cache.  
- GPU strongly recommended for editor and PRM scoring; AR can fall back to CPU but will be slow.  
- Sandbox mode trade-offs:  
  - `subprocess` is default and fastest;  
  - `restricted` adds AST guards but can break valid code;  
  - `kernel` uses POSIX rlimits for CPU/memory/files; it is unavailable on Windows/other non-POSIX systems.  
- Math symbolic checking runs in a subprocess for safety; can disable symbolic via config.

## Limitations and trade-offs
- Compute overhead: refinement adds verification + diffusion passes; expect ~2–3x over AR-only.  
- Regression risk: targeted edits help, but controller thresholds matter; mis-tuned PRM can over-edit.  
- Dataset-specific: HumanEval/MBPP-style tests assumed for code; math verifier tuned to GSM8K/MATH formats.  
- Diffusion editor fallback (prompt mode) is less powerful than true diffusion weights.

## Quick install and run (summary)
- Pip: `pip install .[all]` (for eval/training/sandbox) or `pip install .` minimal.  
- Quick eval: `bash scripts/download_datasets.sh` then `python -m src.evaluation.evaluate_code --task humaneval --output_dir results/hybrid`.

