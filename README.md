# 🧠 LLM Decoding Strategies: Sampling, Constrained Decoding & Medusa

Implementations of the main **LLM text-generation decoding algorithms** on **Llama-2-7B**, evaluated on **Hindi → English translation** (AI4Bharat IN22-Gen) with BLEU and ROUGE:

1. **Sampling-based decoding:** greedy, temperature sampling, top-k and nucleus (top-p)
2. **Word-constrained decoding** with a **trie**, restricting generation to a given vocabulary
3. **Medusa speculative decoding:** single-head vs. multi-head beam search, comparing quality against real-time factor (RTF)

> Course project · CS 726 (Advanced Machine Learning), IIT Bombay · Spring 2025 · Team of 3

---

## 📊 Results (Hindi → English, IN22-Gen)

### Task 0: Decoding strategies

| Strategy | BLEU | ROUGE-1 | ROUGE-2 | ROUGE-L |
|---|---|---|---|---|
| Greedy | **0.310** | **0.354** | **0.130** | **0.270** |
| Random sampling, τ = 0.5 | 0.286 | 0.293 | 0.111 | 0.239 |
| Random sampling, τ = 0.9 | 0.200 | 0.179 | 0.055 | 0.148 |
| Top-k sampling | 0.220 | 0.220 | 0.054 | 0.168 |
| Nucleus (top-p) sampling | 0.192 | 0.191 | 0.051 | 0.154 |

Greedy decoding scores highest on this translation task. Raising the temperature or widening the sampling pool makes the output more diverse but less faithful to the reference.

### Task 1: Word-constrained decoding (trie)

| BLEU | ROUGE-1 | ROUGE-2 | ROUGE-L |
|---|---|---|---|
| **0.361** | **0.440** | **0.252** | **0.378** |

Limiting each step to tokens that continue a word from the allowed list (`word_lists.txt`) gives the **best scores of all methods**, about +5 BLEU points over greedy.

### Task 2: Medusa decoding (beam width W = 2, heads S = 2)

| Metric | Single-head | Multi-head |
|---|---|---|
| BLEU | **0.292** | 0.014 |
| ROUGE-1 | **0.396** | 0.021 |
| ROUGE-2 | **0.148** | 0.006 |
| ROUGE-L | **0.317** | 0.019 |
| RTF ↓ | 0.078 | **0.062** |

Multi-head decoding is faster, with about 21% lower RTF, but in this setup translation quality drops sharply. Single-head decoding is the better choice when quality matters.

---

## ⚙️ How each method works

**Greedy / random / top-k / nucleus** (`generate.py`, `TextGenerator`)
- *Greedy:* take `argmax` of the next-token logits at every step.
- *Random:* sample from `softmax(logits / τ)`.
- *Top-k:* keep the k largest logits, renormalise, then sample.
- *Nucleus:* keep the smallest set of tokens whose cumulative probability is ≥ p, then sample.

**Trie-constrained decoding** (`generate_constrained.py`)
- `Trie` stores the tokenised form of every allowed word.
- At each step, `get_valid_next_tokens()` returns only the tokens that extend a valid word prefix (or start a new word). All other logits are masked before choosing the next token.

**Medusa** (`generate_medusa.py`, `MedusaTextGenerator`)
- *Single-head:* standard autoregressive decoding using only the LM head.
- *Multi-head:* a beam search of width W over S+1 lookahead steps, scored by summed log-probabilities. The best candidate is kept at each step until EOS. The report also describes the full Medusa-heads algorithm.

---

## 📁 Files

| File | Description |
|---|---|
| `generate.py` | Greedy, random, top-k and nucleus decoding |
| `generate_constrained.py` | Trie and word-constrained generator |
| `generate_medusa.py` | Single-head and multi-head Medusa decoding |
| `task0.py`, `task1.py`, `task2.py` | Evaluation scripts for each task (BLEU, ROUGE, RTF) |
| `word_lists.txt` | Allowed-word lists for constrained decoding |
| `environment.yml` | Conda environment |

## 🚀 Running

**Prerequisites:**
- Access to `meta-llama/Llama-2-7b-hf` and the `ai4bharat/IN22-Gen` dataset on Hugging Face
- A Hugging Face access token

```bash
conda env create -f environment.yml
conda activate cs726_a3
git clone https://github.com/Darshan7575/Medusa.git && pip install -e Medusa
```

```bash
# Task 0: decoding strategies
python task0.py --hf-token "<HF_TOKEN>" --decoding-strategy greedy
python task0.py --hf-token "<HF_TOKEN>" --decoding-strategy random  --tau 0.5
python task0.py --hf-token "<HF_TOKEN>" --decoding-strategy topk    --k 5
python task0.py --hf-token "<HF_TOKEN>" --decoding-strategy nucleus --p 0.9

# Task 1: word-constrained decoding
python task1.py --hf-token "<HF_TOKEN>" --word_list word_lists.txt

# Task 2: Medusa
python task2.py --hf-token "<HF_TOKEN>" --decoding-strategy single-head
python task2.py --hf-token "<HF_TOKEN>" --decoding-strategy multi-head --beam-width 2 --use-no-medusa-heads 2
```

Add `--debug true` to print the inputs, references and predictions. A GPU is strongly recommended.

## 🧰 Tech

`Python` · `PyTorch` · `Hugging Face Transformers` · `Llama-2-7B` · `Medusa` · `BLEU / ROUGE`
