"""A small decoder-only Transformer for character-level language modeling."""

from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class GPTConfig:
    vocab_size: int
    block_size: int = 48
    n_embd: int = 64
    n_head: int = 4
    n_layer: int = 2

    def __post_init__(self):
        if min(self.vocab_size, self.block_size, self.n_embd, self.n_head, self.n_layer) < 1:
            raise ValueError("Model dimensions must be positive.")
        if self.n_embd % self.n_head:
            raise ValueError("Embedding width must be divisible by the number of heads.")


class CausalSelfAttention(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.n_head = config.n_head
        self.head_size = config.n_embd // config.n_head
        self.qkv = nn.Linear(config.n_embd, 3 * config.n_embd, bias=False)
        self.output = nn.Linear(config.n_embd, config.n_embd)
        mask = torch.ones(config.block_size, config.block_size, dtype=torch.bool).tril()
        self.register_buffer("causal_mask", mask, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, channels = x.shape
        # Split the combined projection into queries, keys, and values for each head.
        qkv = self.qkv(x).reshape(batch, length, 3, self.n_head, self.head_size)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind()
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_size)
        scores = scores.masked_fill(~self.causal_mask[:length, :length], float("-inf"))
        mixed = torch.softmax(scores, dim=-1) @ v
        mixed = mixed.transpose(1, 2).reshape(batch, length, channels)
        return self.output(mixed)


class Block(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        width = config.n_embd
        self.norm1 = nn.LayerNorm(width)
        self.attention = CausalSelfAttention(config)
        self.norm2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(
            nn.Linear(width, 4 * width),
            nn.GELU(),
            nn.Linear(4 * width, width),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class GPT(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.n_embd)
        self.position_embedding = nn.Embedding(config.block_size, config.n_embd)
        self.blocks = nn.Sequential(*(Block(config) for _ in range(config.n_layer)))
        self.final_norm = nn.LayerNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Embedding, nn.Linear)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def forward(
        self, tokens: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        length = tokens.size(1)
        if not 1 <= length <= self.config.block_size:
            raise ValueError(f"Input needs 1 to {self.config.block_size} tokens.")

        positions = torch.arange(length, device=tokens.device)
        x = self.token_embedding(tokens) + self.position_embedding(positions)
        logits = self.lm_head(self.final_norm(self.blocks(x)))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
        return logits, loss

    @torch.inference_mode()
    def generate(
        self,
        tokens: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 0.8,
        top_k: int | None = None,
    ) -> torch.Tensor:
        if tokens.size(1) == 0:
            raise ValueError("Provide at least one prompt token.")
        if max_new_tokens < 0 or not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("Use a nonnegative token count and a finite positive temperature.")
        if top_k is not None and top_k < 1:
            raise ValueError("Top-k must be positive.")

        for _ in range(max_new_tokens):
            context = tokens[:, -self.config.block_size :]
            logits, _ = self(context)
            next_logits = logits[:, -1, :] / temperature
            if top_k is not None:
                scores, candidates = next_logits.topk(min(top_k, self.config.vocab_size))
                sampled = torch.multinomial(torch.softmax(scores, dim=-1), 1)
                next_token = candidates.gather(1, sampled)
            else:
                next_token = torch.multinomial(torch.softmax(next_logits, dim=-1), 1)
            tokens = torch.cat((tokens, next_token), dim=1)
        return tokens
