from pathlib import Path
from typing import List, Dict, Any, Iterable, Optional
import json

import torch
from torch.utils.data import Dataset


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


class ARDataset(Dataset):
    """
    Autoregressive training dataset: prompt + answer (code or math).
    """

    def __init__(self, rows: List[Dict[str, Any]], tokenizer, max_length: int = 512):
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        prompt = row.get("prompt", "")
        answer = row.get("canonical_solution") or row.get("code") or row.get("answer", "")
        text = f"{prompt}\n{answer}"
        enc = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        input_ids = enc.input_ids[0]
        return {"input_ids": input_ids, "labels": input_ids}


class PRMDataset(Dataset):
    """
    PRM/step-level dataset: (prompt, process, label).
    """

    def __init__(self, rows: List[Dict[str, Any]], tokenizer, max_length: int = 512):
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        text = f"{row.get('prompt', '')}\n{row.get('process', '')}"
        labels = row.get("label", "")
        enc = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        input_ids = enc.input_ids[0]
        # For simplicity, collapse labels to a scalar 0/1 if possible.
        label_val = 1 if "+" in str(labels) else 0
        return {"input_ids": input_ids, "labels": torch.tensor(label_val)}


class DiffusionDataset(Dataset):
    """
    Masked-span denoising dataset from correct solutions or paired data.
    """

    def __init__(
        self,
        rows: List[Dict[str, Any]],
        tokenizer,
        max_length: int = 512,
        mask_prob: float = 0.15,
    ):
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.mask_prob = mask_prob
        self.mask_id = tokenizer.mask_token_id or tokenizer.eos_token_id

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        text = row.get("canonical_solution") or row.get("code") or row.get("answer", "")
        enc = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        input_ids = enc.input_ids[0]
        labels = input_ids.clone()

        # Randomly mask tokens
        mask = torch.rand(input_ids.shape) < self.mask_prob
        input_ids = input_ids.masked_fill(mask, self.mask_id)
        labels = labels.masked_fill(~mask, -100)

        return {
            "input_ids": input_ids,
            "attention_mask": enc.attention_mask[0],
            "labels": labels,
        }


def load_ar_data(data_dir: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for name in ["humaneval.jsonl", "mbpp.jsonl", "gsm8k.jsonl", "codealpaca.jsonl"]:
        p = data_dir / name
        if p.exists():
            rows.extend(load_jsonl(p))
    return rows


def load_prm_data(data_dir: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for name in ["math_shepherd.jsonl", "prm800k.jsonl"]:
        p = data_dir / name
        if p.exists():
            rows.extend(load_jsonl(p))
    return rows


def load_diffusion_data(data_dir: Path) -> List[Dict[str, Any]]:
    # Use correct solutions as targets; if wrong->right pairs exist, they can be added separately.
    rows: List[Dict[str, Any]] = []
    for name in ["humaneval.jsonl", "mbpp.jsonl", "gsm8k.jsonl"]:
        p = data_dir / name
        if p.exists():
            rows.extend(load_jsonl(p))
    return rows




