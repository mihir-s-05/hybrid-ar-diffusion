# Hybrid AR-Diffusion LLM with Backtracking and Self-Refinement

A modular hybrid system that combines autoregressive (AR) text generation with diffusion-based refinement, targeting code generation and mathematical reasoning tasks.

## Key Insight

This system only refines outputs that fail external verification—it does not attempt self-correction without oracle feedback.

## Architecture

```
┌─────────────────┐     ┌──────────────┐     ┌─────────────────┐
│  AR Generator   │────▶│   Verifier   │────▶│  Pass? Return   │
│  (Qwen2.5-7B)   │     │  (Unit Tests │     │                 │
└─────────────────┘     │   / Math)    │     └─────────────────┘
                        └──────────────┘
                              │ Fail
                              ▼
                        ┌──────────────┐
                        │     PRM      │
                        │  (Step-level │
                        │   scoring)   │
                        └──────────────┘
                              │
                              ▼
                        ┌──────────────┐     ┌─────────────────┐
                        │  Diffusion   │────▶│   Re-verify     │
                        │   Editor     │     │   (loop until   │
                        │  (LLaDA-8B)  │     │   pass/budget)  │
                        └──────────────┘     └─────────────────┘
```

## Installation

### Option A: Pip (recommended for local use)
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install .[all]               # pulls extras for eval/training/sandbox
```
*If you prefer minimal deps:* `pip install .` then add extras as needed (`.[eval]`, `.[training]`, `.[sandbox]`).

### Option B: Conda + requirements
```bash
conda create -n hybrid-ar-diff python=3.10 -y
conda activate hybrid-ar-diff
pip install -r requirements.txt
```

### Option C: (Docker deprecated)
Docker support has been removed; use local installs or your own containerization if required.

## Quick Start (code)
```bash
# 1) Download datasets
bash scripts/download_datasets.sh

# 2) Run inference on HumanEval (writes to results/humaneval/...)
python -m src.evaluation.evaluate_code \
  --task humaneval \
  --ar_model Qwen/Qwen2.5-Coder-7B-Instruct \
  --max_refinements 3 \
  --output_dir results
```
Hybrid pipeline is wired to the HumanEval harness for code; use `--baseline_only` or swap in `MBPPVerifier`/`CodeVerifier` if you need MBPP.

## Components

- **AR Generator**: Autoregressive draft generation with Chain-of-Thought
- **Verifiers**: Code execution (unit tests) and math evaluation. Sandbox modes: `subprocess`, `restricted` (RestrictedPython), and `kernel` (POSIX rlimits). Docker mode has been removed. The hybrid pipeline currently instantiates the HumanEval harness for code; wire `MBPPVerifier`/`CodeVerifier` manually if you need MBPP.
- **PRM**: Process Reward Model for step-level confidence scoring
- **Diffusion Editor**: Masked diffusion model for block-level refinement; falls back to prompt-based editing if diffusion weights or mask tokens are unavailable.
- **Hybrid Pipeline**: Orchestrates the full generate-verify-refine loop

## Project Structure

```
hybrid-ar-diffusion/
├── configs/           # Configuration files
├── src/
│   ├── models/        # AR generator, diffusion editor, PRM
│   ├── verifiers/     # Code and math verification
│   ├── data/          # Dataset loaders and preprocessing
│   ├── training/      # Training scripts for PRM and editor
│   ├── inference/     # Main pipeline and refinement loop
│   └── evaluation/    # Evaluation scripts and metrics
├── scripts/           # Shell scripts for training/eval
├── notebooks/         # Jupyter notebooks for exploration
└── tests/             # Unit tests
```

## Expected Results

```
=== HumanEval Results ===
Baseline Pass@1:        0.65
Hybrid Pass@1:          0.72 (+7.0%)
Repair Success Rate:    0.34
Regression Rate:        0.01
Avg Refinements:        1.8
Compute Overhead:       2.3x
```

## License

MIT
