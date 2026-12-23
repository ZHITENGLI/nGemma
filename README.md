# nGemma

**Recovering the Hyperball geometry of Gemma 4**

[Read the article](https://zhitengli.github.io/blog/2026/gemma-4-hyperball/) · [中文博客](https://zhitengli.github.io/blog/2026/gemma-4-hyperball/zh/) · [中文说明](README.zh-CN.md) · [Method](docs/method.md) · [Reproduction guide](docs/reproduce.md)

Why does E4B’s `o_proj` have almost the same normalized weight norm as 31B’s `gate_proj` in layer 1? Both land at **draw 6** of the same random sequence.

Replay that sequence across five Gemma 4 Base models. Remove the predicted multipliers and **967 out of 967 projection groups** fall within 0.05% of unit radius, up from nine. We never divide a matrix by its own measured norm.

[![Five Gemma 4 Base releases compared with nGemma. The right-hand deviations from one are enlarged 100 times.](docs/radii.svg)](https://zhitengli.github.io/blog/2026/gemma-4-hyperball/#undo)

Each vertical stroke is a measured group. The right panel magnifies deviations **100×**. A small deficit remains in 12B, 26B-A4B and 31B. [Regenerate this figure](tools/figure.py).

## Reproduce it in a minute

[Open in Colab](https://colab.research.google.com/github/ZHITENGLI/nGemma/blob/main/reproduce.ipynb) · [View the notebook on GitHub](reproduce.ipynb)

The notebook independently reproduces the headline counts with JAX and the standard normal quantile. Try changing the seed in the last code cell. Outside a checkout it fetches just the 348 KiB table from a pinned commit.

Use Python 3.10+ and NumPy. The experiment runs on a CPU with the [included radius table](ngemma/data/projection-radii.csv). No model download, GPU or account is required.

```bash
git clone https://github.com/ZHITENGLI/nGemma.git
cd nGemma
python -m pip install "numpy>=1.26"
python -m ngemma reproduce
```

| Base model | Groups in band, release → nGemma | Matrices in band, release → nGemma | Mean absolute group error after removal |
|:--|--:|--:|--:|
| E2B | 2 → 175 / 175 | 3 → 280 / 280 | 3.87 ppm |
| E4B | 2 → 210 / 210 | 3 → 336 / 336 | 2.89 ppm |
| 12B | 2 → 192 / 192 | 4 → 328 / 328 | 182.49 ppm |
| 26B-A4B | 1 → 150 / 150 | 1 → 7,885 / 7,885 | 84.95 ppm |
| 31B | 2 → 240 / 240 | 4 → 410 / 410 | 185.52 ppm |
| **All five** | **9 → 967 / 967** | **15 → 9,239 / 9,239** | |

A group is the median over matrices sharing a scalar. The matrix count includes 76 stored K/V projections bypassed by KV sharing. All **9,163 active matrices** in this inventory pass too. The router and expert down projections use vector scales and have their own [gain check](ngemma/gains.py).

## Try to break the explanation

```bash
python -m ngemma explain E4B 1
python -m ngemma explain 31B 1
python -m ngemma reproduce --seed 43
```

* **Change the alignment.** Matching by layer and projection gives 3/164 matches between E4B and 31B. Matching by draw index gives 164/164. This comparison uses the measured radii alone.
* **Change the seed.** With seed 43, only 12/967 groups land in the band. The set of measured radii stays fixed.
* **Check other tensors.** Seed 42 also predicts the BF16 Q/K gain vectors and 26B routing scales. Replaying them reproduces all five [recorded gain fingerprints](ngemma/data/releases.json). Seed 43 matches none.

The [method](docs/method.md) separates the sampling law from FP32 rounding, explains the two denominators and derives the 26B transformations.

## Use a local checkpoint

nGemma is a full-size change of scale for the **text weights** in the five Base releases. It keeps the architecture, original RMSNorm ε and generation settings. Use the original Hugging Face safetensors layout. All commands work offline.

```bash
MODEL=/path/to/gemma-4-E2B
python -m ngemma inspect "$MODEL"
python -m tools.check_release "$MODEL"
```

`inspect` reads the configuration, shard headers and gain vectors. `check_release` reads the full scalar-scaled matrix inventory and compares it against the CSV. For a single tensor, the lazy view avoids creating a second checkpoint.

```python
from ngemma import NGemma

m = NGemma("/path/to/gemma-4-E2B")
key = "layers.1.self_attn.o_proj.weight"
before = m.read(key, slice(0, 4))
after = m.tensor(key, slice(0, 4))
```

To write a normalized copy, choose a **new directory** outside the source. Allow enough disk space for a second copy.

```bash
python -m ngemma export "$MODEL" ./nGemma-E2B
```

The exporter preserves storage precision and copies unaffected tensors byte for byte. Rounding, the fixed ε and nominal Q/K gain products can change logits. Small changes can also switch top-k experts. See [checkpoint support, tests and precision](docs/reproduce.md).

## Follow the remaining norm deficit

[Reproduce the checkpoint analysis](analysis/averaging/) with two offline commands. Compare low-bit rounding with norm deficits in 615 dense projections, then explore initial directions by layer and token frequency. The [second article](https://zhitengli.github.io/blog/2026/gemma-4-averaging/) explains which angles depend on the averaging hypothesis.

## Attribution and license

This independent analysis uses publicly released checkpoints. [Google DeepMind](https://huggingface.co/google) provides the [five source models](docs/reproduce.md#source-models). The [article](https://zhitengli.github.io/blog/2026/gemma-4-hyperball/#family) also discusses [qflen’s independent work on Gemma 3](https://github.com/qflen/gemma3-weight-forensics).

The original code is licensed under [Apache-2.0](LICENSE). No model weights are distributed here. Each checkpoint remains subject to its upstream terms.

If you use nGemma, please cite [Zhiteng Li, *nGemma: Recovering the Hyperball Geometry of Gemma 4* (2026)](https://zhitengli.github.io/blog/2026/gemma-4-hyperball/#cite).
