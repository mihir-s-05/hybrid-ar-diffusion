from abc import ABC, abstractmethod
from typing import List, Optional

import torch
from transformers import (
    AutoModelForMaskedLM,
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
)

from .config import Draft, TaskConfig, ModelConfig
from .tokenization import BlockTokenizer, Block


class BaseEditor(ABC):
    """Interface for refinement editors."""

    @abstractmethod
    def refine(
        self,
        draft: Draft,
        block_indices: List[int],
        task: TaskConfig,
        num_steps: int = 8,
    ) -> Draft:
        ...


class PromptFallbackEditor(BaseEditor):
    """Prompt-based editing using an optional seq2seq model; otherwise appends a marker."""

    def __init__(self, tokenizer: Optional[BlockTokenizer] = None, model_name: Optional[str] = None):
        self.block_tokenizer = tokenizer or BlockTokenizer()
        self._prompt_model = None
        self._prompt_tokenizer = None
        if model_name:
            self.load_prompt_model(model_name)

    def refine(
        self,
        draft: Draft,
        block_indices: List[int],
        task: TaskConfig,
        num_steps: int = 8,
    ) -> Draft:
        blocks = [Block(**b) for b in draft.blocks]
        for idx in block_indices:
            if 0 <= idx < len(blocks):
                blocks[idx].text = self.prompt_edit(blocks[idx].text, draft.prompt, task)
        new_blocks_dict = [b.__dict__ for b in blocks]
        refined_response = self.block_tokenizer.recombine(blocks)
        return Draft(
            prompt=draft.prompt,
            full_response=refined_response,
            answer=self.extract_answer(refined_response, task),
            blocks=new_blocks_dict,
            task_type=task.task_type,
            reasoning=draft.reasoning,
            refinement_history=draft.refinement_history + [block_indices],
        )

    def prompt_edit(self, block_text: str, prompt: str, task: TaskConfig) -> str:
        if self._prompt_model is None:
            return f"{block_text}\n# refined"
        edit_prompt = (
            f"{prompt}\n\n# Edit the following block to be correct and concise:\n{block_text}\n\n# Edited block:\n"
        )
        inputs = self._prompt_tokenizer(edit_prompt, return_tensors="pt").to(
            self._prompt_model.device
        )
        with torch.no_grad():
            output = self._prompt_model.generate(
                **inputs,
                max_new_tokens=min(96, len(block_text.split()) * 2),
                do_sample=False,
                pad_token_id=self._prompt_tokenizer.eos_token_id,
            )
        return self._prompt_tokenizer.decode(output[0], skip_special_tokens=True)

    def load_prompt_model(self, name: str = "google/flan-t5-small"):
        try:
            tok = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
            model = AutoModelForSeq2SeqLM.from_pretrained(name, trust_remote_code=True)
            self._prompt_model = model.to("cpu")
            self._prompt_tokenizer = tok
        except Exception:
            self._prompt_model = None
            self._prompt_tokenizer = None

    def extract_answer(self, response: str, task: TaskConfig) -> str:
        if task.task_type == "code":
            return response
        tokens = [t for t in response.split() if t.replace(".", "", 1).isdigit()]
        return tokens[-1] if tokens else response


class TransformerDiffusionEditor(BaseEditor):
    """
    Transformer-based masked-span denoiser (single-pass fill-mask).

    Uses AutoModelForMaskedLM when available; falls back to prompt editor.
    """

    def __init__(
        self,
        cfg: ModelConfig,
        tokenizer: Optional[BlockTokenizer] = None,
        fallback: Optional[BaseEditor] = None,
    ):
        self.cfg = cfg
        self.block_tokenizer = tokenizer or BlockTokenizer()
        self.fallback = fallback or PromptFallbackEditor(self.block_tokenizer)
        self._tokenizer = None
        self._model = None
        self._load_ok = False
        self._load_model()

    def refine(
        self,
        draft: Draft,
        block_indices: List[int],
        task: TaskConfig,
        num_steps: int = 8,
    ) -> Draft:
        blocks = [Block(**b) for b in draft.blocks]
        if not blocks:
            return draft

        if not self._load_ok:
            return self.fallback.refine(draft, block_indices, task, num_steps)

        for idx in block_indices:
            if 0 <= idx < len(blocks):
                blocks[idx].text = self.fill_mask_once(blocks, idx, task)

        refined_response = self.block_tokenizer.recombine(blocks)
        return Draft(
            prompt=draft.prompt,
            full_response=refined_response,
            answer=self.extract_answer(refined_response, task),
            blocks=[b.__dict__ for b in blocks],
            task_type=task.task_type,
            reasoning=draft.reasoning,
            refinement_history=draft.refinement_history + [block_indices],
        )

    def _load_model(self):
        try:
            tok = AutoTokenizer.from_pretrained(
                self.cfg.name, revision=self.cfg.revision, trust_remote_code=True
            )
            model = AutoModelForMaskedLM.from_pretrained(
                self.cfg.name,
                revision=self.cfg.revision,
                torch_dtype=getattr(torch, self.cfg.dtype, torch.float32),
                trust_remote_code=True,
            )
            if tok.mask_token_id is None:
                self._load_ok = False
                return
            self._tokenizer = tok
            self._model = model.to(self.cfg.device)
            self._load_ok = True
        except Exception:
            self._load_ok = False

    def fill_mask_once(self, blocks: List[Block], idx: int, task: TaskConfig) -> str:
        mask_token = self._tokenizer.mask_token
        context_before = "\n".join(b.text for b in blocks[:idx])
        context_after = "\n".join(b.text for b in blocks[idx + 1 :])
        masked_text = f"{context_before} {mask_token} {context_after}".strip()

        inputs = self._tokenizer(
            masked_text,
            return_tensors="pt",
            padding=True,
            truncation=True,
        ).to(self._model.device)

        with torch.no_grad():
            outputs = self._model(**inputs)
            logits = outputs.logits  # (batch, seq, vocab)

        mask_positions = (inputs["input_ids"] == self._tokenizer.mask_token_id).nonzero(as_tuple=False)
        if mask_positions.numel() == 0:
            return blocks[idx].text

        filled_ids = inputs["input_ids"].clone()
        for _, pos in mask_positions:
            token_logits = logits[0, pos]
            top_id = torch.argmax(token_logits).item()
            filled_ids[0, pos] = top_id

        decoded = self._tokenizer.decode(filled_ids[0], skip_special_tokens=True)
        return decoded

    def extract_answer(self, response: str, task: TaskConfig) -> str:
        if task.task_type == "code":
            return response
        tokens = [t for t in response.split() if t.replace(".", "", 1).isdigit()]
        return tokens[-1] if tokens else response

