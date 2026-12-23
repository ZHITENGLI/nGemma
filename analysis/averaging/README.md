# Gemma 4 Base · Norm deficits and initial directions

[English article](https://zhitengli.github.io/blog/2026/gemma-4-averaging/) · [中文版](https://zhitengli.github.io/blog/2026/gemma-4-averaging/zh/) · [中文复现指南](README.zh-CN.md) · [nGemma](../../README.md)

The two measurements answer different questions. An angle to a replayed initialization measures the net change in direction during training. A norm deficit tells us how far apart two inputs would have been **if two equal-norm checkpoints were averaged with equal weights**. The released weights alone do not identify those inputs or the number of checkpoints.

## Recompute the tables

From the repository root, use Python 3.10+ with its standard library. The two commands work offline and require no model files.

```bash
cd analysis/averaging
python3 readout.py
python3 verify.py
```

| Generated file | What to check |
| --- | --- |
| `predictions.csv` | 205 calibration and 410 transfer matrices. The median absolute relative error on 31B is **3.54%**. |
| `layer-angles.csv` | All 615 dense projections. 328 have a candidate initial angle. A blank means unresolved. A full-attention layer has no separate V row. |
| `frequency.csv` | 11 frequency bins × 4 models × 2 token sets. Each token type contributes once. |
| `token-angles.csv` | Eight examples and conditional angle bounds for two or four equally weighted inputs. |
| `summary.json`, `charts.json` | Group statistics, layer maps and all 410 per-matrix counting curves. |

The inputs are compact summaries. [inputs.json](inputs.json) contains 40 pairs of integer parity counts per dense projection, the measured deficits, and aggregate controls. [matrix-inputs.json](matrix-inputs.json) contains projection-level dot products, angles, and squared lengths for a fixed set of individually supported candidates. [angle-inputs.json](angle-inputs.json) and [token-inputs.json](token-inputs.json) contain embedding summaries, example tokens, sorted angle histograms at 0.01° resolution and group statistics. No raw parameter arrays or corpus text are included.

## What the numbers mean

**Rounding.** For native FP32 embeddings, use absolute magnitudes in the middle half of a binade. If the largest power of two no greater than the magnitude is c, retain 0.38 ≤ c√H ≤ 1.7 and 1.25c ≤ |w| < 1.75c. H is the embedding width. The share with a zero low bit is close to 50% in E2B and E4B, and to 75% in 26B-A4B and 31B. Ties-to-even rounding after a mean of two values with independent, uniform low bits predicts 75% in a constant-spacing region. This signature depends on the arithmetic order.

**Deficit.** Undo each projection's release multiplier using the [nGemma scale sequence](../../docs/method.md). For the parity counts, retain only uniquely recoverable FP32 values. With a multiplier below one, require uniqueness for both members of the neighboring even/odd pair. Use 0.32 ≤ c√H ≤ 2.8 and the right side of the boundary with z = (|w| − c)√H. Skip the first eight coarse ticks and count in 40 bins of width 0.002. H is the width giving target RMS 1/√H.

If pⱼ is the even share in bin j, S = 0.002 ∑ⱼ (0.75 − pⱼ) over the first 25 bins. For the observed mean M and reference length R, d = 1 − ‖M‖²/R². Fit K = ∑d / ∑S² on 26B-A4B, then use d̂ = KS² on 31B. K ≈ 316.34 is empirical. Some 31B data were seen in exploratory work. The test asks whether the local rounding pattern covaries with a whole-matrix measurement. The near and far windows are [0, 0.02) and [0.06, 0.08).

**Two angles.** For two equal-norm, equally weighted inputs, θ = 2 asin(√d) and ‖A − B‖/R = 2√d. For k equal inputs, any individual angle to the average direction has cosine at least (1 − kd/2)/√(1 − d). These are geometric statements conditional on the norm and averaging assumptions. Small models' sub-ppm residuals are kept as measured.

The net turn α uses the signed cosine of the full flattened matrix or embedding row with a candidate initial direction. Replaying a candidate reconstructs an approximate direction. The sampling rule and the selected set are hypotheses inferred from the released weights. This analysis measures a fixed set of directions and does not repeat the original search. The coverage is 176/205 for 26B-A4B and 152/410 for 31B. The latter has no individually resolved Q projections. Restricting the comparison to layers with **both** V and O gives 46/46 with α(V) < α(O), 22/46 after swapping neighboring initial coordinates, and 27/46 with θ(V) < θ(O). This selection favors detectable alignments.

**Frequency.** Use the first [English C4](https://huggingface.co/datasets/allenai/c4) training shard, `en/c4-train.00000-of-01024.json.gz`, with one document per line, no boundary tokens and no truncation. It yields 356,317 documents and 168,426,137 Gemma tokens. The 255,893 ordinary embedding rows all enter the angle curves. Only the 165,154 observed types enter the all-token frequency bins. The last bin has no upper bound. The two comparison groups are [300, 1,000) and [3,000, ∞) per million. External counts are a proxy for usage. Gemma’s exact training exposure is unknown.

The matched document test uses distinct pairs of leading-space lowercase English tokens of the same length (3–12 letters), within the same 4,096-ID block, with at least 1,000 occurrences each, a count ratio at most 1.10 and a document-count ratio of at least 1.25. The closest count ratios are matched first. `breadth_no_tf_advantage` keeps the 837 pairs where the word in more documents has at most as many occurrences. The separate `matched` comparison uses at least 100 occurrences and drops the document-count constraint.

## Optional checks against local files

These commands do not download models. Use [Google's native Gemma 4 Base FP32 parameters](https://github.com/google-deepmind/gemma/blob/19e2a13999ba10b818ee128dfe33a8d50afa1684/gemma/gm/ckpts/_paths.py#L61-L65) and matching `tokenizer.json` files. Converted BF16 weights discard the low bits needed here. The OCDBT directory must contain `embedder.input_embedding/.zarray` and the native layer arrays as logical keys. For embeddings only, an unmodified little-endian FP32 NumPy table of shape (262144, H) works too.

Use NumPy ≥1.26 for array operations. OCDBT reading needs `tensorstore` and `zstandard`. Corpus counts use Hugging Face `tokenizers` (tested with 0.22.1). The full scans can be slow. Each reads bounded blocks, with one model at a time for the vocabulary measurements.

```bash
python3 -m unittest test_measurements
python3 replay.py 31B 1813
python3 vocabulary.py 31B "$PARAMS31" "$TOKENIZER31"
python3 backbone.py 26B-A4B "$PARAMS26" --layers 17 18 --roles k v o
python3 rescan.py --table26 "$PARAMS26" --tokenizer26 "$TOKENIZER26" \
  --table31 "$PARAMS31" --tokenizer31 "$TOKENIZER31"
python3 tokens.py --c4 "$C4_TRAIN" --validation "$C4_VALIDATION" \
  --model E2B "$PARAMS2" "$TOKENIZER2" --model E4B "$PARAMS4" "$TOKENIZER4" \
  --model 26B-A4B "$PARAMS26" "$TOKENIZER26" --model 31B "$PARAMS31" "$TOKENIZER31" \
  --out recomputed-tokens.json
```

- `replay.py` also accepts `--row PATH` for a headerless little-endian FP32 row. It uses the first embedding draw. Full-row embeddings use ordinary normal quantiles.
- `backbone.py` accepts `--counts-only` to skip replay and `--scales` to check the multipliers against an installed copy of nGemma. Omit the layer and role filters to check all dense projections for that model. It preserves fused-array offsets, groups layers by six, and uses a second draw with quantiles truncated at ±2.
- `rescan.py` checks the two large embedding tables against the stored summaries. `tokens.py` writes a new aggregate JSON file and can take a subset of the four models. Pass both large models for paired comparisons. The optional validation input is `en/c4-validation.00000-of-00008.json.gz`.
- The expert-projection count and the small-model arithmetic controls enter as aggregate measurements. These scripts do not train models or recreate the expert scan.

The original code is covered by the repository's [Apache-2.0 license](../../LICENSE). The upstream model and dataset terms apply to those resources.
