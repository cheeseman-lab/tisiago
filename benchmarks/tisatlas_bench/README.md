# `tisatlas-bench`: Community Benchmark for Cell-State-Conditioned 1-bp Translation Initiation Models

A standardized, leak-free benchmark for evaluating human translation initiation site (TIS) and ribosome profiling models across **unseen chromosomes** and **unseen human cell types**.

## Splits & Leakage Controls
- **Transcript models:** GENCODE v50 MANE Select (exact exon alignment, 0-based canonical P-sites on both strands).
- **Training split:** 20 chromosomes (`chr1`–`chr6`, `chr10`–`chr22`, `chrX`; `15,616` transcripts).
- **Validation split (`val`):** `chr7` (`817` transcripts).
- **Sealed test split (`test`):** `chr8` + `chr9` (`1,295` transcripts, `89,099` truth rows, `2,600` cell-state switching pairs) — evaluated strictly **once** after model lock, with zero parameters refit on `chr8`/`chr9`.
- **Held-out OOD cell lines (4):** `K562`, `Huh7` (`SRP530258`), `HBL-1` (`PRJNA647736`), `MRC5` (`GSE252692`).
- **Zero-shot primary human lineage:** `neuron_KCl6h` (`GSE180240`, 3 Harringtonine TIS + 3 CHX biological replicates).
- **Anti-cheating gates:** Zero GENCODE CDS annotations at inference, zero hard-coded stop codons (`TAA`/`TAG`/`TGA` must be learned), zero study/cell-line ID routing, and `AAG`/`AGG` in-frame in-CDS drug-pause codons excluded from positive non-canonical start scoring.

## Core Metrics
1. **`ood_noncanonical_auprc`:** Average precision across all non-annotated start candidates (5'UTR uORFs, N-terminal extensions, near-cognates, out-of-frame starts) averaged across the 4 unseen cell lines.
2. **`ood_m1_recall_k2`:** Fixed-budget top-2 recall per transcript against wet-lab reproducible starts.
3. **`m2_diff_accuracy`:** Directional accuracy (`UP` vs `DOWN`) on wet-lab reproducible cell-state switching starts across unseen cell lines (`M2_OOD`) and within-line `RPE1` cell-cycle/senescence states (`M2_RPE1`).
4. **`ood_annotated_recall_k1`:** Top-1 canonical AUG recall per transcript.
5. **`ood_chx_frame`:** 3-nt reading-frame periodicity of predicted CHX elongation footprints (for models predicting paired Ribo-seq tracks).
6. **`ism_causal_pass_rate`:** Causal perturbation panel (Kozak strengthening, upstream decoy AUG attenuation, in-frame stop termination).

## Official Sealed `chr8`/`chr9` Reference Leaderboard
| Model | Type | Non-Can AUPRC | All-Start AUPRC | M1@2 | 5'UTR/OutCDS@2 | M2 Diff (OOD / RPE1) | Ann@1 | CHX Frame |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| *Wet-Lab `rep1` Ceiling* | *Experiment* | *`0.2809`* | *`0.3558`* | *`58.7%`* | *`64.4%`* | *`81.2%` (`79.0 / 86.8`)* | *`65.1%`* | *`76.2%`* |
| `TranslationAI` (5-model ens) | Static seq-only | `0.0162` | `0.1042` | `31.6%` | `37.3%` | `0.0%` (static) | `98.2%` | — |
| `TIS Transformer` (OOF `f1`/`f4`) | Static seq-only | `0.0311` | `0.1001` | `35.1%` | `40.1%` | `0.0%` (static) | `97.7%` | — |
| `tisiago` Single 30k (`tracks.spliced.flux.unbiased`) | Cell-state 1-bp GLM | `0.1809` | `0.2507` | `49.8%` | `56.8%` | `54.9%` (`55.3 / 53.9`) | `69.7%` | `74.2%` |
| `tisiago` Locked 5-Way Ensemble | Cell-state 1-bp GLM | **`0.1888`** | **`0.2613`** | **`50.3%`** | **`57.3%`** | **`57.7%`** (`59.4 / 53.6`) | `69.3%` | **`74.6%`** |

## Evaluating an External Model
Save per-transcript 1-bp start scores as a `.npz` mapping `transcript_id -> float32[L]` (for static sequence-only models) or `float32[n_conditions, L, 2]` (for cell-state-conditioned `[TIS, CHX]` models) and run:

```bash
python benchmarks/tisatlas_bench/evaluate_external.py \
  --preds my_model_val_chr7.npz \
  --cache-dir data/tracks/txcache/tisatlas_17c_k562 \
  --split val \
  --out my_model_scores.json
```
