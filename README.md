# GPT from Scratch

Train a small GPT on a plain-text file and use it to continue a prompt. Choose between character tokenization and a byte-pair encoding (BPE) tokenizer written from scratch. The decoder, causal attention, training loop, and sampling use Python and PyTorch. Training starts with randomly initialized weights.

## Quick start

Run these commands from the repository root with Python 3.10 or newer.

```bash
git clone https://github.com/AayushJB03/GPT-from-scratch.git
cd GPT-from-scratch
python -m venv .venv
```

Activate the environment with the command for your shell.

| Shell | Command |
| --- | --- |
| PowerShell | `.\.venv\Scripts\Activate.ps1` |
| Bash or Zsh | `source .venv/bin/activate` |

Install PyTorch and run the demo.

```bash
python -m pip install -r requirements.txt
python train.py --device cpu
python sample.py --device cpu --prompt "Mira " --max-new-tokens 120 --top-k 8
```

The default run makes 300 optimizer updates and saves `checkpoints/gpt.pt`. It reports a validation baseline at step zero and prints training and validation losses every 50 updates. The bundled corpus is an original, deliberately repetitive set of short scenes. It lets you see the model learn the spelling and sentence patterns in a small example. Installing dependencies requires network access. Training and sampling run locally with no downloads.

In one CPU run, the 106,240-parameter model's validation loss fell from 3.3182 to 0.1453. The first sentence from the sample command was “Mira crossed the orchard at noon. She carried a red lantern and a small notebook.”

For a quick check of checkpoint creation and loading, use this two-step run.

```bash
python train.py --device cpu --steps 2 --out checkpoints/smoke.pt
python sample.py --device cpu --checkpoint checkpoints/smoke.pt --prompt "Mira " --max-new-tokens 20
```

## How it works

1. **Split and tokenize.** Hold out the last 10% of the normalized UTF-8 text by character count. Encode each split independently with the selected tokenizer.
2. **Batch.** Sample token windows within each split. With character tokenization, a window such as `cat!` produces input `cat` and target `at!`. BPE shifts the sequence by one token in the same way.
3. **Embed.** Add a learned token embedding to a learned position embedding at every position. A batch of IDs shaped `[batch, time]` becomes `[batch, time, embedding_width]`.
4. **Attend.** Project the embeddings into queries, keys, and values. Each head computes query–key dot products scaled by the square root of its head width. A lower-triangular mask removes future positions before softmax. The attention weights mix the values, and a final projection combines the heads.
5. **Transform.** Each block applies layer normalization before attention and before a two-layer GELU feed-forward network. Residual connections add the result of each sublayer back to its input.
6. **Predict and train.** A final layer norm and linear projection produce vocabulary logits shaped `[batch, time, vocab_size]`. Cross-entropy compares each position with its next-token target. Backpropagation computes gradients and AdamW updates the weights.
7. **Generate.** Use the final position's logits to sample one token, append it, and repeat. The model sees up to the last `block_size` tokens at each step. The script decodes the prompt and continuation together.

During training, validation uses the same sampled batches at each evaluation. The loss is in nats per target token. Compare loss across training steps for the same tokenizer. Use bits per byte to compare different tokenizers.

## How byte-pair encoding works

The character tokenizer assigns one ID to each distinct Unicode code point in the corpus, sorted by code point. Spaces and newlines receive IDs as well. The BPE tokenizer starts with IDs 0–255 for the individual UTF-8 bytes and learns additional IDs only from the training split.

1. Convert the training text to UTF-8 bytes and count adjacent token pairs.
2. Pick the most frequent pair. Break ties by choosing the smaller pair in token-ID order.
3. Assign the pair the next token ID. Replace its non-overlapping occurrences from left to right and recount.
4. Stop at the target vocabulary size or when every remaining pair occurs fewer than twice.

For example, training on `abababab` with a target vocabulary size of 258 learns `(97, 98) → 256` for `ab` and then `(256, 256) → 257` for `abab`. Encoding new text repeatedly applies the earliest learned merge among the pairs currently present. Decoding concatenates the bytes for all token IDs before interpreting them as UTF-8. A valid string round-trips exactly, including whitespace and Unicode characters the training corpus never used.

This implementation scans the whole token stream and can merge across spaces and line breaks. Pair counts and encoding candidates are recomputed after each merge. This keeps the algorithm readable on a small corpus. During sampling, independently predicted byte tokens can form invalid or incomplete UTF-8 sequences. The CLI displays the Unicode replacement character for those bytes.

## Compare character tokenization and BPE

Train both models and evaluate the final checkpoints on the original corpus.

```bash
python train.py --device cpu --tokenizer char --steps 300 --out checkpoints/char-demo.pt
python train.py --device cpu --tokenizer bpe --vocab-size 288 --steps 300 --out checkpoints/bpe-demo.pt
python compare.py --data data/demo.txt --char-checkpoint checkpoints/char-demo.pt --bpe-checkpoint checkpoints/bpe-demo.pt
python sample.py --device cpu --checkpoint checkpoints/bpe-demo.pt --prompt "Mira " --max-new-tokens 50 --top-k 8
```

Both runs used seed 42, a batch size of 16, a 48-token context, two Transformer blocks, four attention heads, and width 64. The held-out suffix contains 189 UTF-8 bytes and 189 characters. Every validation character also occurs in the training split of this corpus.

| Tokenizer | Vocabulary | Validation tokens | Bytes per token | Est. characters per 48-token context | Validation bits per byte |
| --- | ---: | ---: | ---: | ---: | ---: |
| Character | 27 | 189 | 1.00 | 48.0 | 0.107 |
| BPE | 288 | 88 | 2.15 | 103.1 | 0.278 |

BPE used 53% fewer tokens on the held-out text, so a 48-token window covered about twice as much text on average. The character model assigned higher probability to that same held-out text, reflected in its lower bits per byte.

`compare.py` primes both models with the last character of the training split, encoded separately with each tokenizer. It scores every validation token once, using up to 48 preceding tokens in this run. It divides the summed negative log probability by `ln(2)` and by the number of UTF-8 bytes in the validation text. That gives a common unit even when the token counts differ. Estimated characters per context uses the validation ratio of characters to tokens.

The experiment fixes the number of optimizer updates and the context in tokens. The larger BPE vocabulary expands the token embedding and output layers, so the models have 106,240 and 139,648 parameters respectively. A BPE training window also spans more raw text on average. The corpus repeats sentence patterns and the table reflects one CPU run, so the result describes this demo.

## Train on your own text

```bash
python train.py --data path/to/corpus.txt --steps 1000 --out checkpoints/custom.pt
python sample.py --checkpoint checkpoints/custom.pt --prompt "Your prompt" --temperature 0.9
```

Use a UTF-8 file. Each split needs at least `block_size + 1` tokens after encoding. With BPE, the merged vocabulary can make a short validation split too small. Try a longer corpus, a smaller `--block-size`, or fewer merges with a smaller `--vocab-size`. The character tokenizer requires prompts made from characters present in the corpus. BPE accepts any UTF-8 prompt, including characters that may be unfamiliar to the model.

| Setting | Default | What it controls |
| --- | --- | --- |
| `--tokenizer` | `char` | Choose `char` or `bpe` |
| `--vocab-size` | 288 | BPE target, starting at 256 base byte tokens |
| `--steps` | 300 | AdamW updates |
| `--batch-size` | 16 | Windows per update |
| `--block-size` | 48 | Context in tokens |
| `--n-embd` | 64 | Embedding width, divisible by the head count |
| `--n-head` | 4 | Attention heads per block |
| `--n-layer` | 2 | Transformer blocks |
| `--learning-rate` | 0.003 | AdamW learning rate |
| `--device` | Automatic | CUDA when available, CPU otherwise |
| `--seed` | 42 | Random initialization, batching, or sampling |

Sampling defaults to 120 new tokens and a temperature of 0.8. Lower temperatures concentrate probability on higher-scoring tokens. Use `--top-k` to restrict each draw to the highest-scoring candidates. Run `python train.py --help`, `python sample.py --help`, and `python compare.py --help` for all options. For a character model trained without newlines, supply an explicit prompt.

The checkpoint stores model weights, architecture settings, and either the exact character ordering or the ordered BPE merges. Sampling detects the tokenizer automatically and can read character checkpoints from the original project. You can generate without the source corpus. The training script writes the final checkpoint to `--out`, replacing any file at that path. Run training again to start from fresh weights. Checkpoints are intended for inference and contain no optimizer state.

Run the merge, Unicode round-trip, and validation scoring tests with `python -m unittest discover -s tests -v`.

## Repository layout

| File | Role |
| --- | --- |
| `model.py` | Embeddings, causal self-attention, Transformer blocks, and generation |
| `bpe.py` | Byte vocabulary, deterministic merge training, encoding, and decoding |
| `data.py` | Character tokenizer, train/validation split, and shifted batches |
| `train.py` | Training and validation loop with checkpoint export |
| `sample.py` | Checkpoint loading and prompt continuation |
| `compare.py` | Token counts, context estimate, and bits-per-byte evaluation |
| `data/demo.txt` | Bundled plain-text corpus |
| `tests/` | BPE and validation scoring tests |
| `requirements.txt` | PyTorch dependency |

Attention here materializes a square matrix for each head, so memory use grows quadratically with context length. Sampling recomputes the model over the current window for each new token. This keeps both paths short enough to read in `model.py`.
