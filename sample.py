"""Load a trained GPT checkpoint and continue a text prompt."""

import argparse
from pathlib import Path

import torch

from data import CharTokenizer
from model import GPT, GPTConfig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/gpt.pt"))
    parser.add_argument("--prompt", default="\n", help="starting text (defaults to a newline)")
    parser.add_argument("--max-new-tokens", type=int, default=120, help="characters to append")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, help="sample from at most this many candidates")
    parser.add_argument("--device", choices=("cpu", "cuda"), help="default: CUDA when available")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    elif not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu.")
    torch.manual_seed(args.seed)

    try:
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        tokenizer = CharTokenizer(checkpoint["characters"])
        model = GPT(GPTConfig(**checkpoint["config"]))
        model.load_state_dict(checkpoint["model"])
        model.to(device).eval()
        prompt = torch.tensor([tokenizer.encode(args.prompt)], dtype=torch.long, device=device)
        output = model.generate(prompt, args.max_new_tokens, args.temperature, args.top_k)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(tokenizer.decode(output[0].tolist()))


if __name__ == "__main__":
    main()
