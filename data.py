"""Turn UTF-8 text into next-character prediction batches."""

from pathlib import Path

import torch


class CharTokenizer:
    def __init__(self, characters: str):
        if not characters or len(set(characters)) != len(characters):
            raise ValueError("The vocabulary must contain unique characters.")
        self.characters = characters
        self.char_to_id = {char: index for index, char in enumerate(characters)}

    @classmethod
    def from_text(cls, text: str) -> "CharTokenizer":
        return cls("".join(sorted(set(text))))

    def encode(self, text: str) -> list[int]:
        try:
            return [self.char_to_id[char] for char in text]
        except KeyError as error:
            raise ValueError(f"Character {error.args[0]!r} is outside the training vocabulary.") from error

    def decode(self, ids: list[int]) -> str:
        return "".join(self.characters[index] for index in ids)


def load_corpus(path: Path, block_size: int) -> tuple[CharTokenizer, torch.Tensor, torch.Tensor]:
    text = path.read_text(encoding="utf-8")
    split = len(text) * 9 // 10
    if min(split, len(text) - split) <= block_size:
        raise ValueError(
            f"Both corpus splits need at least {block_size + 1} characters. "
            "Use a longer corpus or reduce --block-size."
        )
    tokenizer = CharTokenizer.from_text(text)
    ids = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    return tokenizer, ids[:split], ids[split:]


def get_batch(
    ids: torch.Tensor,
    block_size: int,
    batch_size: int,
    device: torch.device,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    starts = torch.randint(len(ids) - block_size, (batch_size,), generator=generator)
    offsets = torch.arange(block_size + 1)
    windows = ids[starts[:, None] + offsets].to(device)
    return windows[:, :-1].contiguous(), windows[:, 1:].contiguous()
