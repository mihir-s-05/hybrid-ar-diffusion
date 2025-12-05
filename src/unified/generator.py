from abc import ABC, abstractmethod
from typing import List, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .config import Draft, TaskConfig, ModelConfig
from .tokenization import BlockTokenizer


class BaseGenerator(ABC):
    """Interface for autoregressive generators."""

    @abstractmethod
    def generate(
        self,
        prompt: str,
        task: TaskConfig,
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
    ) -> Draft:
        ...

    def sample(
        self,
        prompt: str,
        task: TaskConfig,
        n: int = 4,
        temperature: Optional[float] = 0.7,
        top_p: Optional[float] = 1.0,
    ) -> List[Draft]:
        return [
            self.generate(
                prompt=prompt,
                task=task,
                temperature=temperature,
                top_p=top_p,
            )
            for _ in range(n)
        ]


class TransformerGenerator(BaseGenerator):
    """
    Lightweight wrapper around a transformer LM (stubbed).

    Uses HF causal LM for generation. Falls back to echo if model load fails.
    """

    def __init__(self, cfg: ModelConfig, tokenizer: Optional[BlockTokenizer] = None):
        self.cfg = cfg
        self.block_tokenizer = tokenizer or BlockTokenizer()
        self._tokenizer = None
        self._model = None
        self._load_ok = False

    def generate(
        self,
        prompt: str,
        task: TaskConfig,
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
    ) -> Draft:
        if not self._load_ok:
            self._load_model()

        if self._load_ok:
            response = self.decode_hf(
                prompt=prompt,
                max_new_tokens=max_new_tokens or self.cfg.max_new_tokens,
                temperature=temperature
                if temperature is not None
                else self.cfg.temperature,
                top_p=top_p if top_p is not None else self.cfg.top_p,
            )
        else:
            response = self.decode_stub(prompt, task)

        blocks = [
            b.__dict__ for b in self.block_tokenizer.split(response, task.task_type)
        ]
        return Draft(
            prompt=prompt,
            full_response=response,
            answer=self.extract_answer(response, task),
            blocks=blocks,
            task_type=task.task_type,
            reasoning=None,
            refinement_history=[],
        )

    def _load_model(self):
        try:
            tok = AutoTokenizer.from_pretrained(
                self.cfg.name, revision=self.cfg.revision, trust_remote_code=True
            )
            model = AutoModelForCausalLM.from_pretrained(
                self.cfg.name,
                revision=self.cfg.revision,
                torch_dtype=getattr(torch, self.cfg.dtype, torch.float32),
                device_map="auto" if self.cfg.device == "auto" else None,
                trust_remote_code=True,
            )
            if tok.pad_token_id is None and tok.eos_token_id is not None:
                tok.pad_token_id = tok.eos_token_id
            self._tokenizer = tok
            self._model = model.to(self.cfg.device)
            self._load_ok = True
        except Exception:
            self._load_ok = False

    def decode_hf(
        self,
        prompt: str,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
    ) -> str:
        inputs = self._tokenizer(
            prompt, return_tensors="pt"
        ).to(self._model.device)
        # Respect model's max position embeddings
        max_positions = getattr(self._model.config, "max_position_embeddings", 1024)
        input_len = inputs["input_ids"].shape[1]
        allowed_new = max(1, min(max_new_tokens, max_positions - input_len - 1))
        with torch.no_grad():
            output = self._model.generate(
                **inputs,
                max_new_tokens=allowed_new,
                temperature=temperature,
                top_p=top_p,
                do_sample=temperature > 0,
                pad_token_id=self._tokenizer.pad_token_id,
            )
        return self._tokenizer.decode(output[0], skip_special_tokens=True)

    def decode_stub(self, prompt: str, task: TaskConfig) -> str:
        # Simple placeholder; swap with HF generate for real use.
        if task.task_type == "code":
            body = "    return a + b  # stub"
            return f"{prompt}\n{body}"
        return f"{prompt}\nTherefore, the answer is 42."

    def extract_answer(self, response: str, task: TaskConfig) -> str:
        if task.task_type == "code":
            return response
        # For math, pull last number if present
        numbers = [t for t in response.split() if t.replace('.', '', 1).isdigit()]
        return numbers[-1] if numbers else response

