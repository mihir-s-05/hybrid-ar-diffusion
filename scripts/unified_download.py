#!/usr/bin/env python
"""
Download and materialize small training splits for the unified pipeline.

Writes JSONL files under data/unified/:
- humaneval.jsonl
- mbpp.jsonl
- gsm8k.jsonl
- math_shepherd.jsonl
- prm800k.jsonl
- codealpaca.jsonl

You can trim or extend in place. This keeps sizes manageable for local runs.
"""
import argparse
import json
from pathlib import Path

from datasets import load_dataset


def save_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def download_humaneval(out_dir: Path, limit: int = None):
    ds = load_dataset("openai/openai_humaneval", split="test")
    rows = []
    for i, ex in enumerate(ds):
        if limit and i >= limit:
            break
        rows.append(
            {
                "task_type": "code",
                "prompt": ex["prompt"],
                "canonical_solution": ex["canonical_solution"],
                "test": ex["test"],
                "entry_point": ex["entry_point"],
            }
        )
    save_jsonl(out_dir / "humaneval.jsonl", rows)


def download_mbpp(out_dir: Path, limit: int = None):
    ds = load_dataset("google-research-datasets/mbpp", split="train")
    rows = []
    for i, ex in enumerate(ds):
        if limit and i >= limit:
            break
        rows.append(
            {
                "task_type": "code",
                "prompt": ex.get("text", ""),
                "code": ex.get("code", ""),
                "test_list": ex.get("test_list", []),
                "test_setup_code": ex.get("test_setup_code", ""),
            }
        )
    save_jsonl(out_dir / "mbpp.jsonl", rows)


def download_gsm8k(out_dir: Path, limit: int = None):
    ds = load_dataset("openai/gsm8k", "main", split="train")
    rows = []
    for i, ex in enumerate(ds):
        if limit and i >= limit:
            break
        rows.append(
            {
                "task_type": "math",
                "prompt": ex["question"],
                "answer": ex["answer"],
            }
        )
    save_jsonl(out_dir / "gsm8k.jsonl", rows)


def download_math_shepherd(out_dir: Path, limit: int = None):
    ds = load_dataset("peiyi9979/Math-Shepherd", split="train")
    rows = []
    for i, ex in enumerate(ds):
        if limit and i >= limit:
            break
        rows.append(
            {
                "task_type": "prm",
                "prompt": ex.get("input", ""),
                "process": ex.get("output", ""),
                "label": ex.get("label", ""),
            }
        )
    save_jsonl(out_dir / "math_shepherd.jsonl", rows)


def download_prm800k(out_dir: Path, limit: int = None):
    try:
        ds = load_dataset("tasksource/PRM800K", split="train")
    except Exception as e:
        print(f"[warn] skipping PRM800K due to load error: {e}")
        return
    rows = []
    for i, ex in enumerate(ds):
        if limit and i >= limit:
            break
        rows.append(
            {
                "task_type": "prm",
                "prompt": ex.get("problem", ""),
                "process": ex.get("solution", ""),
                "label": ex.get("label", ""),
            }
        )
    save_jsonl(out_dir / "prm800k.jsonl", rows)


def download_codealpaca(out_dir: Path, limit: int = None):
    ds = load_dataset("pszemraj/fleece2instructions-codealpaca", split="train")
    rows = []
    for i, ex in enumerate(ds):
        if limit and i >= limit:
            break
        rows.append(
            {
                "task_type": "code",
                "prompt": ex.get("instruction", ""),
                "answer": ex.get("output", ""),
            }
        )
    save_jsonl(out_dir / "codealpaca.jsonl", rows)


def main():
    parser = argparse.ArgumentParser(description="Download small unified training datasets")
    parser.add_argument("--out_dir", type=str, default="data/unified")
    parser.add_argument("--limit", type=int, default=None, help="Optional cap per dataset")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    download_humaneval(out_dir, args.limit)
    download_mbpp(out_dir, args.limit)
    download_gsm8k(out_dir, args.limit)
    download_math_shepherd(out_dir, args.limit)
    download_prm800k(out_dir, args.limit)
    download_codealpaca(out_dir, args.limit)
    print(f"Wrote datasets to {out_dir}")


if __name__ == "__main__":
    main()

