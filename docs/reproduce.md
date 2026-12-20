# Reproduction guide

[Overview](../README.md) · [Method](method.md) · [English article](https://zhitengli.github.io/blog/2026/gemma-4-hyperball/) · [中文博客](https://zhitengli.github.io/blog/2026/gemma-4-hyperball/zh/)

Run the commands below from the repository root. The CLI and core tests use Python 3.10+ and NumPy 1.26+. Installing the package with `python -m pip install .` also provides the `ngemma` command. The independent checks under `tools` run from a checkout.

## What you can check

| Question | Command | Input |
|:--|:--|:--|
| Can I reproduce the main result? | `python -m ngemma reproduce` | Bundled CSV and fingerprints |
| What changes with a different seed? | `python -m ngemma reproduce --seed 43` | Same data |
| Which draws apply at one layer? | `python -m ngemma explain E4B 1` | Model name and zero-based layer |
| Can JAX reproduce the uniforms? | `python -m tools.check_jax` | Optional JAX dependency |
| Are my files the measured revision? | `python -m ngemma inspect "$MODEL"` | Config, headers and gains |
| Can I remeasure the original matrices? | `python -m tools.check_release "$MODEL"` | Local Base checkpoint |
| Did the exporter write the intended bytes? | `python -m tools.check_export "$MODEL" "$DEST"` | Original and normalized directories |

## Source models

The measurements use the five Google DeepMind **Base** checkpoints in the original Hugging Face safetensors layout. The release IDs below pin the files. The last column compares a fresh full scan by the public implementation with the [archived uncorrected radii](../ngemma/data/projection-radii.csv). Minor differences reflect FP64 summation order.

| Model | Revision | Matrices | Max absolute difference |
|:--|:--|--:|--:|
| [E2B](https://huggingface.co/google/gemma-4-E2B) | [`433813a66963`](https://huggingface.co/google/gemma-4-E2B/tree/433813a669639fd7eaa83155828e9000ed357d53) | 280 | 5.55 × 10⁻¹⁶ |
| [E4B](https://huggingface.co/google/gemma-4-E4B) | [`11b8250ef59e`](https://huggingface.co/google/gemma-4-E4B/tree/11b8250ef59eb3ebc5dae7b21144d7b84f2c06dd) | 336 | 6.66 × 10⁻¹⁶ |
| [12B](https://huggingface.co/google/gemma-4-12B) | [`1a2c77293925`](https://huggingface.co/google/gemma-4-12B/tree/1a2c7729392586f5ecddae8807ee2ef741eabb9a) | 328 | 3.33 × 10⁻¹⁶ |
| [26B-A4B](https://huggingface.co/google/gemma-4-26B-A4B) | [`24548b62aa02`](https://huggingface.co/google/gemma-4-26B-A4B/tree/24548b62aa021d562695c04aaf7758a1ea47990b) | 7,885 | 8.88 × 10⁻¹⁶ |
| [31B](https://huggingface.co/google/gemma-4-31B) | [`5bbc2fb1c1b2`](https://huggingface.co/google/gemma-4-31B/tree/5bbc2fb1c1b2c611d06e3d9f23c170ba21659d89) | 410 | 4.44 × 10⁻¹⁶ |

The inventory covers all text matrices with a **scalar** multiplier in [the draw order](method.md#2-match-positions-across-architectures). The columns are `model,layer,projection,radius`. Within each layer, expert gate radii and expert up radii are sorted separately. Expert IDs are unnecessary for the common scalar. These records cannot pair individual gate and up matrices by expert.

* Across the 215 layers there are 215 each of Q, K, O, gate, up and down, plus 192 stored V matrices and 77 PLE write-backs.
* In 26B, 30 layers × 128 experts × two projections add 7,680 matrices.
* Of 9,239 stored matrices, 76 K/V matrices are bypassed in the E models. The CLI reports both stored and active counts.

The input directory needs `config.json` and all original shards using the `model.language_model.` prefix. The 12B configuration uses `gemma4_unified_text`. Keep quantized, fine-tuned, resharded or renamed files out of the input folder. The reader validates the expected topology, scales and layout. It does not guarantee the provenance of arbitrarily modified weights.

## Remeasure from a local release

```bash
MODEL=/path/to/gemma-4-E2B
python -m ngemma inspect "$MODEL" --out plan.json
python -m ngemma measure "$MODEL" e2b-radii.csv
python -m ngemma reproduce --csv e2b-radii.csv --json
```

The manifest contains the mapping and fingerprints, without any weight arrays. The measurement pass accumulates uncorrected sums of squares in FP64 and reads in bounded blocks. One expert is processed at a time. To compare sorted radii with the reference for multiple models, pass one or more local directories to `python -m tools.check_release`. A difference exceeding 10⁻⁶ makes that check fail.

In the JSON output, `mean_abs_after_ppm` is the mean absolute difference between corrected group medians and 1, multiplied by one million. `median_ppm` retains the sign. The raw radius comparison between architectures is independent of the seed.

## Fingerprints

[releases.json](../ngemma/data/releases.json) records three SHA-256 checks per model family member.

1. Read `config.json` as bytes.
2. For each shard, read the little-endian 8-byte header length, then hash the following header bytes, including padding.
3. In increasing layer order, read the Q gain vector followed by the K gain vector. In 26B, append the router gain and per-expert scale vectors for that same layer. Expand BF16 to little-endian FP32, concatenate in order and hash the bytes.

The replay repeats step 3 on predictions using 256 sliding-attention channels and 512 full-attention channels. A changed header can indicate repacking. A matching header cannot certify the tensor payload. Use the independent full radius scan for matrix values.

## Export a normalized copy

```bash
DEST=./nGemma-E2B
python -m ngemma export "$MODEL" "$DEST"
python -m tools.check_export "$MODEL" "$DEST"
```

Choose a new path outside the source directory with an existing parent. Keep enough space for a second copy. The exporter works in blocks at FP64 precision, casts to FP32 and rounds BF16 targets to nearest, ties to even. The original configuration and recognized tokenizer, processor, license and generation files are copied. Review [the file list](../ngemma/export.py) for any additional materials you need.

The completion marker is `ngemma-export.json`. If an interrupted export lacks the marker, treat it as incomplete. The optional verifier checks the complete tensor payload, headers and copied auxiliary files. It compares altered values with a fresh computation at different block boundaries and checks unchanged regions byte for byte.

On a full E2B export, 420 changed tensors contained 1,868,298,240 values. The read-back check matched every value and all 6,510,025,438 passthrough bytes of the 10,246,621,918-byte shard. Other sizes were remeasured on the actual releases and tested for export on smaller fixtures.

## Independent checks

```bash
python -m unittest discover -s tests -v
python -m tools.figure
```

The CPU tests cover all five layouts, both scalar and vector scales, negative controls, invalid gains, overlap and corruption checks. The figure generator writes [the README graphic](radii.svg).

For an optional second implementation of the random draws, install JAX in a separate environment. The comparison was run with JAX 0.12.1. It checks 240 scalar, 84,480 router and 3,840 per-expert FP32 uniforms and the split keys. All match bit for bit. The comparison ends before the calibrated quantile map.

```bash
python -m tools.check_jax
```

The optional Transformers check was run with PyTorch 2.11.0, safetensors 0.7.0 and Transformers 5.5.3. It builds synthetic width-64 text models with the actual depth and sharing schedules. The 12B test uses the matching text layout in a conventional Gemma 4 wrapper. The 26B test keeps 128 experts and top-8 routing.

```bash
HF_HUB_OFFLINE=1 python -m tools.check_transformers
```

Across the five synthetic layouts, all 3,474 stored tensors agreed with the expected values. Stock Transformers reloaded the exports and produced the same logits as loading the simulated rounded tensors in memory. The comparison with the **original** model is reported separately. Do not infer quality, routing stability or full-size multimodal equivalence from the fixtures.
