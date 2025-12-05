import argparse
import json

from .config import ModelConfig, TaskConfig, SwitchingConfig, PipelineConfig
from .pipeline import UnifiedPipeline


def build_pipeline(
    task_type: str,
    max_refinements: int,
    max_regenerations: int,
    generator_name: str,
    editor_name: str,
    device: str,
):
    generator_cfg = ModelConfig(name=generator_name, device=device)
    editor_cfg = ModelConfig(name=editor_name, device=device)
    prm_cfg = ModelConfig(name="stub-prm", device=device)
    verifier_cfg = ModelConfig(name="stub-verifier", device=device)

    task_cfg = TaskConfig(task_type=task_type)
    switching_cfg = SwitchingConfig(
        max_refinements=max_refinements, max_regenerations=max_regenerations
    )

    pipe_cfg = PipelineConfig(
        generator=generator_cfg,
        editor=editor_cfg,
        prm=prm_cfg,
        verifier=verifier_cfg,
        task=task_cfg,
        switching=switching_cfg,
    )
    return UnifiedPipeline(pipe_cfg)


def main():
    parser = argparse.ArgumentParser(description="Unified transformer AR + diffusion demo")
    parser.add_argument("--task", choices=["code", "math"], default="code")
    parser.add_argument("--prompt", type=str, required=True, help="Problem prompt/question")
    parser.add_argument("--entry_point", type=str, default="", help="Function name for code tasks")
    parser.add_argument("--expected", type=str, default="", help="Expected answer for math tasks")
    parser.add_argument("--max_refinements", type=int, default=2)
    parser.add_argument("--max_regenerations", type=int, default=1)
    parser.add_argument("--n_samples", type=int, default=1, help="Best-of-N sampling")
    parser.add_argument("--generator_model", type=str, default="sshleifer/tiny-gpt2")
    parser.add_argument("--editor_model", type=str, default="prajjwal1/bert-tiny")
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    pipeline = build_pipeline(
        task_type=args.task,
        max_refinements=args.max_refinements,
        max_regenerations=args.max_regenerations,
        generator_name=args.generator_model,
        editor_name=args.editor_model,
        device=args.device,
    )

    problem = {
        "prompt": args.prompt,
        "entry_point": args.entry_point,
        "expected": args.expected,
        "task_type": args.task,
    }

    result = pipeline.generate(problem, verbose=False, n_samples=args.n_samples)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

