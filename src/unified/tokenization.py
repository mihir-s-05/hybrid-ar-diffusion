from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple, Callable
import re


@dataclass
class Block:
    """A single text block (code or reasoning step)."""

    text: str
    start_idx: int
    block_type: str = "text"  # "code" | "reasoning" | "text"


class BlockTokenizer:
    """
    Lightweight splitter for code and math reasoning into blocks.

    Token counting is heuristic unless a tokenizer is provided.
    """

    def __init__(
        self,
        tokenizer: Optional[Callable[[str], List[int]]] = None,
        default_block_size: int = 64,
        min_block_size: int = 16,
        max_block_size: int = 128,
    ):
        self.tokenizer = tokenizer
        self.default_block_size = default_block_size
        self.min_block_size = min_block_size
        self.max_block_size = max_block_size

    def split(
        self, text: str, task_type: str = "code", block_size: Optional[int] = None
    ) -> List[Block]:
        if task_type == "math":
            return self.split_math(text, block_size)
        return self.split_code(text, block_size)

    def split_code(
        self, text: str, block_size: Optional[int] = None
    ) -> List[Block]:
        block_size = block_size or self.default_block_size
        lines = text.split("\n")
        blocks: List[Block] = []
        current: List[str] = []
        token_budget = 0

        def token_count(s: str) -> int:
            if self.tokenizer:
                return len(self.tokenizer(s))
            return max(1, len(s) // 4)  # rough heuristic

        for line in lines:
            line_tokens = token_count(line)
            should_split = False
            if current and (
                token_budget + line_tokens > block_size
                or self._is_boundary(line)
            ):
                should_split = True
            if should_split:
                blocks.append(
                    Block(text="\n".join(current), start_idx=len(blocks), block_type="code")
                )
                current = []
                token_budget = 0
            current.append(line)
            token_budget += line_tokens

        if current:
            blocks.append(
                Block(text="\n".join(current), start_idx=len(blocks), block_type="code")
            )
        return blocks

    def split_math(
        self, text: str, block_size: Optional[int] = None
    ) -> List[Block]:
        block_size = block_size or max(self.default_block_size // 2, self.min_block_size)
        parts = [p.strip() for p in re.split(r"\n+", text) if p.strip()]
        blocks: List[Block] = []
        current: List[str] = []
        token_budget = 0

        def token_count(s: str) -> int:
            if self.tokenizer:
                return len(self.tokenizer(s))
            return max(1, len(s) // 4)

        for step in parts:
            step_tokens = token_count(step)
            if current and token_budget + step_tokens > block_size:
                blocks.append(
                    Block(
                        text="\n".join(current),
                        start_idx=len(blocks),
                        block_type="reasoning",
                    )
                )
                current = []
                token_budget = 0
            current.append(step)
            token_budget += step_tokens

        if current:
            blocks.append(
                Block(
                    text="\n".join(current), start_idx=len(blocks), block_type="reasoning"
                )
            )
        return blocks

    def recombine(self, blocks: List[Block]) -> str:
        return "\n".join(block.text for block in blocks)

    def mask_blocks(
        self, blocks: List[Block], indices: List[int], mask_token: str = "[MASK]"
    ) -> Tuple[List[str], List[int]]:
        """Return masked block texts and masked positions."""
        masked = []
        masked_positions = []
        for i, block in enumerate(blocks):
            if i in indices:
                masked.append(mask_token)
                masked_positions.append(i)
            else:
                masked.append(block.text)
        return masked, masked_positions

    def _is_boundary(self, line: str) -> bool:
        stripped = line.strip()
        if stripped.startswith("def ") or stripped.startswith("class "):
            return True
        if stripped.startswith("@"):
            return True
        if stripped.startswith("# ") and len(stripped) > 8:
            return True
        return False




