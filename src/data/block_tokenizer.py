"""
Block Tokenizer - Block-based tokenization for diffusion editing
Handles splitting and recombining text into editable blocks
"""
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
import re


@dataclass
class Block:
    """A single block of text."""

    text: str
    start_idx: int
    end_idx: int
    token_start: int
    token_end: int
    block_type: str = "text"  # "text", "code", "reasoning"


class BlockTokenizer:
    """
    Tokenizer that handles block-based text splitting.

    Used for preparing inputs for the diffusion editor.
    """

    def __init__(
        self,
        tokenizer,
        default_block_size: int = 64,
        min_block_size: int = 16,
        max_block_size: int = 128,
    ):
        self.tokenizer = tokenizer
        self.default_block_size = default_block_size
        self.min_block_size = min_block_size
        self.max_block_size = max_block_size

    def split_into_blocks(
        self,
        text: str,
        task_type: str = "code",
        block_size: Optional[int] = None,
    ) -> List[Block]:
        """
        Split text into blocks.

        Args:
            text: Text to split
            task_type: "code" or "math" (affects splitting strategy)
            block_size: Target block size in tokens

        Returns:
            List of Block objects
        """
        if block_size is None:
            block_size = self.default_block_size

        if task_type == "code":
            return self._split_code(text, block_size)
        else:
            return self._split_reasoning(text, block_size)

    def _split_code(self, text: str, block_size: int) -> List[Block]:
        """Split code into logical blocks."""
        blocks: List[Block] = []
        lines = text.split("\n")

        current_block_lines: List[str] = []
        current_tokens = 0
        token_offset = 0

        for line in lines:
            line_tokens = len(self.tokenizer.encode(line, add_special_tokens=False))

            # Check if we should start a new block
            should_split = False

            if current_tokens + line_tokens > block_size:
                if current_block_lines:  # Don't split if block is empty
                    should_split = True

            # Also split on logical boundaries (function definitions, class definitions)
            if current_block_lines and self._is_logical_boundary(line):
                should_split = True

            if should_split:
                block_text = "\n".join(current_block_lines)
                token_ids = self.tokenizer.encode(block_text, add_special_tokens=False)

                blocks.append(
                    Block(
                        text=block_text,
                        start_idx=len(blocks),
                        end_idx=len(blocks),
                        token_start=token_offset,
                        token_end=token_offset + len(token_ids),
                        block_type="code",
                    )
                )

                token_offset += len(token_ids)
                current_block_lines = []
                current_tokens = 0

            current_block_lines.append(line)
            current_tokens += line_tokens

        # Don't forget the last block
        if current_block_lines:
            block_text = "\n".join(current_block_lines)
            token_ids = self.tokenizer.encode(block_text, add_special_tokens=False)

            blocks.append(
                Block(
                    text=block_text,
                    start_idx=len(blocks),
                    end_idx=len(blocks),
                    token_start=token_offset,
                    token_end=token_offset + len(token_ids),
                    block_type="code",
                )
            )

        return blocks

    def _split_reasoning(self, text: str, block_size: int) -> List[Block]:
        """Split reasoning/math text into steps."""
        blocks: List[Block] = []
        token_offset = 0

        # Split by common step patterns
        step_patterns = [
            r"Step \d+[:.)]",
            r"\d+[.)]",
            r"First,|Second,|Third,|Finally,|Therefore,|Thus,|So,|Hence,",
            r"\n\n+",
        ]

        combined_pattern = "|".join(f"({p})" for p in step_patterns)
        parts = re.split(combined_pattern, text)

        # Recombine parts into steps
        current_step = []
        for part in parts:
            if part is None:
                continue

            part = part.strip()
            if not part:
                continue

            # Check if this is a step marker
            is_marker = any(re.match(p, part) for p in step_patterns)

            if is_marker and current_step:
                # Save current step
                step_text = " ".join(current_step)
                token_ids = self.tokenizer.encode(step_text, add_special_tokens=False)

                blocks.append(
                    Block(
                        text=step_text,
                        start_idx=len(blocks),
                        end_idx=len(blocks),
                        token_start=token_offset,
                        token_end=token_offset + len(token_ids),
                        block_type="reasoning",
                    )
                )
                token_offset += len(token_ids)
                current_step = []

            current_step.append(part)

        # Don't forget the last step
        if current_step:
            step_text = " ".join(current_step)
            token_ids = self.tokenizer.encode(step_text, add_special_tokens=False)

            blocks.append(
                Block(
                    text=step_text,
                    start_idx=len(blocks),
                    end_idx=len(blocks),
                    token_start=token_offset,
                    token_end=token_offset + len(token_ids),
                    block_type="reasoning",
                )
            )

        return blocks

    def _is_logical_boundary(self, line: str) -> bool:
        """Check if a line represents a logical code boundary."""
        line_stripped = line.strip()

        # Function/class definitions
        if line_stripped.startswith("def ") or line_stripped.startswith("class "):
            return True

        # Decorators
        if line_stripped.startswith("@"):
            return True

        # Comments that look like section headers
        if line_stripped.startswith("# ") and len(line_stripped) > 10:
            return True

        return False

    def recombine_blocks(self, blocks: List[Block], task_type: str = "code") -> str:
        """Recombine blocks into a single text."""
        if task_type == "code":
            return "\n".join(b.text for b in blocks)
        else:
            return "\n".join(b.text for b in blocks)

    def get_block_mask(
        self,
        blocks: List[Block],
        target_indices: List[int],
        mask_token_id: int,
    ) -> Tuple[List[int], List[int]]:
        """
        Create token IDs with specified blocks masked.

        Args:
            blocks: List of blocks
            target_indices: Which blocks to mask
            mask_token_id: Token ID to use for masking

        Returns:
            Tuple of (token_ids, mask_positions)
        """
        all_token_ids = []
        mask_positions = []

        for block in blocks:
            block_tokens = self.tokenizer.encode(
                block.text, add_special_tokens=False
            )

            if block.start_idx in target_indices:
                # Mask this block
                start_pos = len(all_token_ids)
                all_token_ids.extend([mask_token_id] * len(block_tokens))
                mask_positions.extend(range(start_pos, start_pos + len(block_tokens)))
            else:
                all_token_ids.extend(block_tokens)

        return all_token_ids, mask_positions

    def blocks_to_dict(self, blocks: List[Block]) -> List[Dict]:
        """Convert blocks to dict format for storage."""
        return [
            {
                "text": b.text,
                "start_idx": b.start_idx,
                "end_idx": b.end_idx,
                "token_start": b.token_start,
                "token_end": b.token_end,
                "block_type": b.block_type,
            }
            for b in blocks
        ]

    def dict_to_blocks(self, block_dicts: List[Dict]) -> List[Block]:
        """Convert dict format back to Block objects."""
        return [
            Block(
                text=d["text"],
                start_idx=d.get("start_idx", i),
                end_idx=d.get("end_idx", i),
                token_start=d.get("token_start", 0),
                token_end=d.get("token_end", 0),
                block_type=d.get("block_type", "text"),
            )
            for i, d in enumerate(block_dicts)
        ]
