"""
AR Draft Generator - Wrapper for autoregressive LLMs
Supports code and math generation with chain-of-thought
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from typing import List, Dict, Optional
import re


class ARGenerator:
    """Autoregressive draft generator with CoT support."""

    # Default system prompts by task type
    DEFAULT_SYSTEM_PROMPTS = {
        "code": "You are an expert programmer. Write clean, correct Python code.",
        "math": "You are a math expert. Solve problems step by step.",
    }

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-Coder-7B-Instruct",
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        max_new_tokens: int = 1024,
        system_prompt: Optional[str] = None,
    ):
        self.model_name = model_name
        self.device = device
        self.dtype = dtype
        self.max_new_tokens = max_new_tokens
        self.system_prompt = system_prompt  # Override default if provided

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=dtype,
            device_map="auto",
            trust_remote_code=True,
        )
        self.model.eval()

    def generate(
        self,
        prompt: str,
        temperature: float = 0.0,
        top_p: float = 1.0,
        include_cot: bool = True,
        task_type: str = "code",  # "code" or "math"
    ) -> Dict:
        """Generate a draft solution."""

        # Format prompt based on task type
        if task_type == "code":
            formatted_prompt = self._format_code_prompt(prompt, include_cot)
        else:
            formatted_prompt = self._format_math_prompt(prompt, include_cot)

        # Use custom system prompt if provided, otherwise use default for task type
        system_msg = self.system_prompt or self.DEFAULT_SYSTEM_PROMPTS.get(
            task_type, self.DEFAULT_SYSTEM_PROMPTS["code"]
        )

        messages = [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": formatted_prompt},
        ]

        inputs = self.tokenizer.apply_chat_template(
            messages, return_tensors="pt", add_generation_prompt=True
        ).to(self.device)

        use_sampling = temperature > 0
        temp_value = temperature if use_sampling else 1.0
        top_p_value = top_p if use_sampling else 1.0

        with torch.no_grad():
            outputs = self.model.generate(
                inputs,
                max_new_tokens=self.max_new_tokens,
                temperature=temp_value,
                top_p=top_p_value,
                do_sample=use_sampling,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        response = self.tokenizer.decode(
            outputs[0][inputs.shape[1] :], skip_special_tokens=True
        )

        return {
            "prompt": prompt,
            "full_response": response,
            "reasoning": self._extract_reasoning(response, task_type),
            "answer": self._extract_answer(response, task_type),
            "blocks": self._split_into_blocks(response, task_type),
        }

    def sample(
        self, prompt: str, n: int = 16, temperature: float = 0.7, **kwargs
    ) -> List[Dict]:
        """Generate n diverse samples."""
        samples = []
        for _ in range(n):
            sample = self.generate(prompt, temperature=temperature, **kwargs)
            samples.append(sample)
        return samples

    def _format_code_prompt(self, prompt: str, include_cot: bool) -> str:
        if include_cot:
            return f"{prompt}\n\nThink step by step, then provide the code solution."
        return prompt

    def _format_math_prompt(self, prompt: str, include_cot: bool) -> str:
        if include_cot:
            return f"{prompt}\n\nSolve this step by step. Show your work, then give the final answer."
        return prompt

    def _extract_reasoning(self, response: str, task_type: str) -> str:
        """Extract reasoning/CoT portion."""
        if "```" in response:
            return response.split("```")[0].strip()
        return response

    def _extract_answer(self, response: str, task_type: str) -> str:
        """Extract final answer/code."""
        if task_type == "code":
            # Extract code block
            if "```python" in response:
                code = response.split("```python")[1].split("```")[0]
                return code.strip()
            elif "```" in response:
                code = response.split("```")[1].split("```")[0]
                return code.strip()
        else:
            # Extract numeric answer for math
            # Look for patterns like "#### 42" or "The answer is 42"
            patterns = [
                r"####\s*(-?[\d.,]+)",
                r"[Tt]he answer is\s*(-?[\d.,]+)",
                r"[Tt]he final answer is\s*(-?[\d.,]+)",
                r"=\s*(-?[\d.,]+)\s*$",
                r"\\boxed\{([^}]+)\}",
            ]
            for pattern in patterns:
                match = re.search(pattern, response)
                if match:
                    return match.group(1).replace(",", "")
        return response

    def _split_into_blocks(
        self, response: str, task_type: str, block_size: int = 64
    ) -> List[Dict]:
        """Split response into logical blocks for potential editing."""
        blocks = []

        if task_type == "code":
            # Split by logical units (functions, statements)
            lines = response.split("\n")
            current_block = []
            current_tokens = 0

            for line in lines:
                line_tokens = len(self.tokenizer.encode(line))
                if current_tokens + line_tokens > block_size and current_block:
                    blocks.append(
                        {
                            "text": "\n".join(current_block),
                            "start_idx": len(blocks),
                        }
                    )
                    current_block = [line]
                    current_tokens = line_tokens
                else:
                    current_block.append(line)
                    current_tokens += line_tokens

            if current_block:
                blocks.append(
                    {
                        "text": "\n".join(current_block),
                        "start_idx": len(blocks),
                    }
                )
        else:
            # Split by reasoning steps (newlines)
            steps = [s.strip() for s in response.split("\n") if s.strip()]
            for i, step in enumerate(steps):
                blocks.append(
                    {
                        "text": step,
                        "start_idx": i,
                    }
                )

        return blocks

    def generate_with_stopping(
        self,
        prompt: str,
        stop_sequences: Optional[List[str]] = None,
        **kwargs,
    ) -> Dict:
        """Generate with custom stopping sequences."""
        result = self.generate(prompt, **kwargs)

        if stop_sequences:
            response = result["full_response"]
            for stop_seq in stop_sequences:
                if stop_seq in response:
                    response = response.split(stop_seq)[0]
            result["full_response"] = response
            result["answer"] = self._extract_answer(
                response, kwargs.get("task_type", "code")
            )

        return result
