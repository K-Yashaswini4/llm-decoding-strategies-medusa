# Decoding Strategies for LLMs: Sampling, Constrained Decoding and Medusa

Implementations of several text-generation decoding methods for Llama-2-7B. They are evaluated on Hindi-to-English translation (AI4Bharat IN22-Gen) with BLEU and ROUGE. The project has three parts:

1. Standard decoding: greedy, temperature sampling, top-k and nucleus (top-p) sampling.
2. Word-constrained decoding, which uses a trie to restrict the output to a given vocabulary.
3. Medusa-style decoding, which compares single-head and multi-head beam search on quality and real-time factor (RTF).

Course project, CS 726 (Advanced Machine Learning), IIT Bombay, Spring 2025. Team of three.

## Results

### Standard decoding

| Method | BLEU | ROUGE-1 | ROUGE-2 | ROUGE-L |
|---|---|---|---|---|
| Greedy | 0.310 | 0.354 | 0.130 | 0.270 |
| Sampling, τ = 0.5 | 0.286 | 0.293 | 0.111 | 0.239 |
| Sampling, τ = 0.9 | 0.200 | 0.179 | 0.055 | 0.148 |
| Top-k | 0.220 | 0.220 | 0.054 | 0.168 |
| Nucleus (top-p) | 0.192 | 0.191 | 0.051 | 0.154 |

Greedy decoding scores best on this task. Higher temperatures and wider sampling pools make the output more varied, but it moves further from the reference translation.

### Word-constrained decoding

| BLEU | ROUGE-1 | ROUGE-2 | ROUGE-L |
|---|---|---|---|
| 0.361 | 0.440 | 0.252 | 0.378 |

At each step only tokens that continue a word from the allowed list (`word_lists.txt`) are permitted. This gives the highest scores of all methods, about 5 BLEU points above greedy decoding.

### Medusa decoding (beam width 2, 2 heads)

| Metric | Single-head | Multi-head |
|---|---|---|
| BLEU | 0.292 | 0.014 |
| ROUGE-1 | 0.396 | 0.021 |
| ROUGE-2 | 0.148 | 0.006 |
| ROUGE-L | 0.317 | 0.019 |
| RTF (lower is faster) | 0.078 | 0.062 |

Multi-head decoding has about 21% lower RTF, but in this configuration translation quality drops sharply. Single-head decoding is the better choice when output quality matters.

## Implementation

**Standard decoding** (`generate.py`, `TextGenerator`). Greedy decoding takes the argmax of the next-token logits. Temperature sampling draws from $\mathrm{softmax}(z/\tau)$. Top-k sampling keeps the k largest logits and renormalizes. Nucleus sampling keeps the smallest set of tokens whose cumulative probability reaches p.

**Constrained decoding** (`generate_constrained.py`). A `Trie` stores the tokenized form of every allowed word. At each step `get_valid_next_tokens()` returns the tokens that extend a valid prefix or start a new word, and all other logits are masked.

**Medusa** (`generate_medusa.py`, `MedusaTextGenerator`). The single-head mode is ordinary autoregressive decoding with the language-model head. The multi-head mode runs a beam search of width W over S + 1 lookahead positions, scores candidates by summed log-probability and keeps the best one at each step until the end-of-sequence token. The report also describes the full Medusa-heads algorithm.

## Files

| File | Description |
|---|---|
| `generate.py` | Greedy, temperature, top-k and nucleus decoding |
| `generate_constrained.py` | Trie and word-constrained generator |
| `generate_medusa.py` | Single-head and multi-head Medusa decoding |
| `task0.py`, `task1.py`, `task2.py` | Evaluation scripts (BLEU, ROUGE, RTF) |
| `word_lists.txt` | Allowed words for constrained decoding |
| `environment.yml` | Conda environment |

## Running

You need access to `meta-llama/Llama-2-7b-hf` and the `ai4bharat/IN22-Gen` dataset on Hugging Face, and a Hugging Face access token. A GPU is strongly recommended.

```bash
conda env create -f environment.yml
conda activate cs726_a3
git clone https://github.com/Darshan7575/Medusa.git && pip install -e Medusa
```

```bash
# Standard decoding
python task0.py --hf-token "<HF_TOKEN>" --decoding-strategy greedy
python task0.py --hf-token "<HF_TOKEN>" --decoding-strategy random  --tau 0.5
python task0.py --hf-token "<HF_TOKEN>" --decoding-strategy topk    --k 5
python task0.py --hf-token "<HF_TOKEN>" --decoding-strategy nucleus --p 0.9

# Word-constrained decoding
python task1.py --hf-token "<HF_TOKEN>" --word_list word_lists.txt

# Medusa
python task2.py --hf-token "<HF_TOKEN>" --decoding-strategy single-head
python task2.py --hf-token "<HF_TOKEN>" --decoding-strategy multi-head --beam-width 2 --use-no-medusa-heads 2
```

Add `--debug true` to print the inputs, references and predictions.
