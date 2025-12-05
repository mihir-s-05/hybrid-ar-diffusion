"""
Diffusion Editor - Masked diffusion model for block-level editing
Compatible with LLaDA/Dream style architectures
"""
import torch
from transformers import AutoModel, AutoTokenizer, AutoModelForCausalLM
from typing import Dict, Optional, List
import math


class DiffusionEditor:
    """
    Masked diffusion model for editing text blocks.

    Uses LLaDA-style masked diffusion for block-level refinement.
    """

    def __init__(
        self,
        model_name: str = "GSAI-ML/LLaDA-8B-Instruct",
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        mask_token_id: Optional[int] = None,
    ):
        self.device = device
        self.dtype = dtype
        self.model_name = model_name

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, trust_remote_code=True
        )

        # Try loading as AutoModel first (for LLaDA), fall back to CausalLM
        try:
            self.model = AutoModel.from_pretrained(
                model_name,
                torch_dtype=dtype,
                trust_remote_code=True,
            ).to(device).eval()
            self.is_diffusion_model = True
        except Exception:
            # Fall back to causal LM for standard models
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=dtype,
                trust_remote_code=True,
            ).to(device).eval()
            self.is_diffusion_model = False

        # Mask token ID (LLaDA uses 126336)
        if mask_token_id is not None:
            self.mask_token_id = mask_token_id
        elif hasattr(self.tokenizer, "mask_token_id") and self.tokenizer.mask_token_id is not None:
            self.mask_token_id = self.tokenizer.mask_token_id
        else:
            # Default for LLaDA
            self.mask_token_id = 126336

    def refine_block(
        self,
        context_before: str,
        block_to_edit: str,
        context_after: str,
        num_steps: int = 8,
        temperature: float = 0.0,
        guidance_scale: float = 1.0,
    ) -> str:
        """
        Refine a single block using diffusion denoising.

        Args:
            context_before: Text before the block to edit
            block_to_edit: The block that needs refinement
            context_after: Text after the block (may be empty)
            num_steps: Number of denoising steps
            temperature: Sampling temperature
            guidance_scale: Classifier-free guidance scale

        Returns:
            Refined block text
        """
        if self.is_diffusion_model:
            return self._refine_with_diffusion(
                context_before,
                block_to_edit,
                context_after,
                num_steps,
                temperature,
                guidance_scale,
            )
        else:
            return self._refine_with_prompting(
                context_before, block_to_edit, context_after
            )

    def _refine_with_diffusion(
        self,
        context_before: str,
        block_to_edit: str,
        context_after: str,
        num_steps: int,
        temperature: float,
        guidance_scale: float,
    ) -> str:
        """Refine using masked diffusion (LLaDA style)."""
        # Tokenize
        context_ids = self.tokenizer.encode(
            context_before, add_special_tokens=True, return_tensors="pt"
        ).to(self.device)

        block_ids = self.tokenizer.encode(
            block_to_edit, add_special_tokens=False, return_tensors="pt"
        ).to(self.device)

        after_ids = (
            self.tokenizer.encode(
                context_after, add_special_tokens=False, return_tensors="pt"
            ).to(self.device)
            if context_after
            else None
        )

        block_length = block_ids.shape[1]

        # Initialize block with mask tokens
        masked_block = torch.full(
            (1, block_length), self.mask_token_id, device=self.device
        )

        # Concatenate: context + masked_block + after
        if after_ids is not None:
            input_ids = torch.cat([context_ids, masked_block, after_ids], dim=1)
        else:
            input_ids = torch.cat([context_ids, masked_block], dim=1)

        # Create attention mask
        attention_mask = torch.ones_like(input_ids)

        # Diffusion denoising loop
        context_len = context_ids.shape[1]
        block_start = context_len
        block_end = context_len + block_length

        current_block = masked_block.clone()

        for step in range(num_steps):
            # Calculate masking ratio for this step (linear schedule)
            mask_ratio = 1.0 - (step + 1) / num_steps
            num_to_mask = max(1, int(block_length * mask_ratio))

            # Get predictions for masked positions
            with torch.no_grad():
                # Update input with current block state
                input_ids[:, block_start:block_end] = current_block

                # Forward pass
                outputs = self.model(
                    input_ids=input_ids, attention_mask=attention_mask
                )

                # Get logits for block positions
                if hasattr(outputs, "logits"):
                    logits = outputs.logits[:, block_start:block_end]
                else:
                    logits = outputs[0][:, block_start:block_end]

            # Sample new tokens
            if temperature > 0:
                probs = torch.softmax(logits / temperature, dim=-1)
                new_tokens = torch.multinomial(
                    probs.view(-1, probs.shape[-1]), num_samples=1
                ).view(1, block_length)
            else:
                new_tokens = logits.argmax(dim=-1)

            # Find currently masked positions
            masked_positions = current_block == self.mask_token_id

            # Update all masked positions with predictions
            current_block = torch.where(masked_positions, new_tokens, current_block)

            # Re-mask lowest confidence positions for next iteration
            if step < num_steps - 1:
                # Get confidence for each position
                max_probs, _ = torch.max(torch.softmax(logits, dim=-1), dim=-1)

                # Find lowest confidence positions
                _, lowest_conf_indices = torch.topk(
                    max_probs[0], k=min(num_to_mask, block_length), largest=False
                )

                # Re-mask those positions
                current_block[0, lowest_conf_indices] = self.mask_token_id

        # Decode final block
        refined_text = self.tokenizer.decode(
            current_block[0], skip_special_tokens=True
        )

        return refined_text

    def _refine_with_prompting(
        self,
        context_before: str,
        block_to_edit: str,
        context_after: str,
    ) -> str:
        """Refine using prompting (for non-diffusion models)."""
        prompt = f"""You are an expert code reviewer. The following code block may contain errors.
Fix any issues while keeping the same functionality.

Context before:
{context_before}

Block to fix:
{block_to_edit}

Context after:
{context_after}

Provide only the fixed block, no explanations:"""

        messages = [
            {"role": "user", "content": prompt},
        ]

        inputs = self.tokenizer.apply_chat_template(
            messages, return_tensors="pt", add_generation_prompt=True
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                inputs,
                max_new_tokens=len(block_to_edit.split()) * 3,  # Rough estimate
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        response = self.tokenizer.decode(
            outputs[0][inputs.shape[1] :], skip_special_tokens=True
        )

        # Clean up response
        response = response.strip()
        if "```" in response:
            # Extract code block
            parts = response.split("```")
            if len(parts) >= 2:
                code = parts[1]
                if code.startswith("python"):
                    code = code[6:]
                response = code.strip()

        return response

    def refine_draft(
        self,
        draft: Dict,
        block_indices: List[int],
        num_steps: int = 8,
        **kwargs,
    ) -> Dict:
        """
        Refine specific blocks in a draft.

        Args:
            draft: Draft dict with 'blocks' and 'full_response'
            block_indices: Which blocks to refine
            num_steps: Denoising steps per block

        Returns:
            Updated draft with refined blocks
        """
        blocks = [b.copy() for b in draft["blocks"]]

        for idx in sorted(block_indices):
            if idx >= len(blocks):
                continue

            # Get context
            context_before = "\n".join(b["text"] for b in blocks[:idx])
            context_after = "\n".join(b["text"] for b in blocks[idx + 1 :])
            block_text = blocks[idx]["text"]

            # Add prompt to context
            full_context_before = draft["prompt"] + "\n" + context_before

            # Refine
            refined = self.refine_block(
                context_before=full_context_before,
                block_to_edit=block_text,
                context_after=context_after,
                num_steps=num_steps,
                **kwargs,
            )

            # Update block
            blocks[idx] = {
                "text": refined,
                "start_idx": idx,
                "was_refined": True,
            }

        # Reconstruct full response
        refined_response = "\n".join(b["text"] for b in blocks)

        return {
            **draft,
            "blocks": blocks,
            "full_response": refined_response,
            "answer": self._extract_answer(
                refined_response, draft.get("task_type", "code")
            ),
            "refinement_history": draft.get("refinement_history", [])
            + [block_indices],
        }

    def _extract_answer(self, response: str, task_type: str) -> str:
        """Extract final answer from response."""
        if task_type == "code":
            if "```python" in response:
                return response.split("```python")[1].split("```")[0].strip()
            elif "```" in response:
                return response.split("```")[1].split("```")[0].strip()
        return response

    def parallel_refine(
        self,
        drafts: List[Dict],
        block_indices_list: List[List[int]],
        num_steps: int = 8,
        **kwargs,
    ) -> List[Dict]:
        """
        Refine multiple drafts in parallel (batch processing).

        Args:
            drafts: List of draft dicts
            block_indices_list: List of block indices for each draft
            num_steps: Denoising steps per block

        Returns:
            List of refined drafts
        """
        # For now, process sequentially
        # TODO: Implement batched processing for efficiency
        refined_drafts = []
        for draft, block_indices in zip(drafts, block_indices_list):
            refined = self.refine_draft(draft, block_indices, num_steps, **kwargs)
            refined_drafts.append(refined)
        return refined_drafts
