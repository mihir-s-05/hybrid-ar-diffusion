# Unified Transformer AR + Diffusion Skeleton (How-To)

## What this skeleton provides
- Shared interfaces for transformer AR drafting, transformer-based diffusion refinement, PRM scoring, and a switching controller.
- A pipeline that can accept/refine/regenerate on-the-fly for code or math tasks.
- CLI demo (`python -m src.unified.cli`) using stub components.

## Where to look
- Configs: `src/unified/config.py`
- Tokenization: `src/unified/tokenization.py`
- Generator stub: `src/unified/generator.py`
- Diffusion editor stub: `src/unified/editor.py`
- PRM stub: `src/unified/prm.py`
- Verifier stubs: `src/unified/verifier.py`
- Controller/policy: `src/unified/policy.py`
- Pipeline wiring: `src/unified/pipeline.py`
- CLI demo: `src/unified/cli.py`
- Training skeletons: `src/unified/training_stubs.py`
- Example configs: `configs/unified_code.yaml`, `configs/unified_math.yaml`

## Running the CLI demo
```bash
python -m src.unified.cli --task code --prompt "def add(a, b):" --max_refinements 2
python -m src.unified.cli --task math --prompt "Solve 1+1" --expected "2"
```

## Plugging real models
- Replace `TransformerGenerator.decode_stub` with a HF `generate` call.
- Replace `TransformerDiffusionEditor.denoise_stub` with a masked-span transformer forward pass.
- Swap `PRMScorerStub` with a trained encoder head that emits step/block scores.
- Wrap real verifiers (unit-test runner, symbolic math checker) in `BaseVerifier`.

## Switching logic overview
- Controller chooses ACCEPT / REFINE / REGENERATE / ABORT based on verifier pass, PRM block scores, and score deltas.
- Budgets: `max_refinements`, `max_regenerations`.
- Low-confidence blocks: scores below `prm_threshold`; refines up to `blocks_per_iteration` at a time.

## Notes
- All stubs are CPU-friendly; real models will require GPU.
- Verifier stubs are heuristic only (no code execution or symbolic math); replace them to get real correctness checks.
- No training code is active by default; training stubs illustrate loss wiring.




