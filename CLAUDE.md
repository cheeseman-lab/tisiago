# CLAUDE.md

Instructions for Claude Code when working in this repository.

## Project

**tisiago** — translation-initiation site (TIS) prediction from sequence and a cell line's RNA-seq.
Live work: fine-tuned AlphaGenome predicting base-resolution harringtonine (TIS) and CHX Ribo-seq
tracks, held out across unseen chromosomes and cell lines, with calibrated start calls and synthetic
`swissisoform` export.

**Start here:** [`docs/PLAN.md`](docs/PLAN.md) (naming, status, objectives, decisions).
Results in [`FINDINGS.md`](FINDINGS.md) (§ numbers are stable; issues and specs cite them).
What transfers to a new recipe: [`docs/PRINCIPLES.md`](docs/PRINCIPLES.md). Label hand-off:
[`docs/DATA_CONTRACT.md`](docs/DATA_CONTRACT.md).

### Names (docs/PLAN.md §1)

| Line | Package | What |
|---|---|---|
| tracks | `tisiago.tracks` | fine-tuned, RNA-conditioned AlphaGenome -> 1-bp TIS + CHX tracks |
| calling | `tisiago.calling` | tracks -> start calls (`track_score`: baseline protocol; `start_scorer`: 1-bp TxCache calibrated scorer; `swissisoform_export`: 41-col parquet) |
| truth | `tisiago.truth` | reproducible-start truth set, shared codon/base constants (`schema.py`), P-site check, `M2` differential |
| evaluation | `tisiago.evaluation` | M1 / M2 start metrics |
| baseline / floor | `tisiago.baseline` | frozen AlphaGenome + logistic head; one-hot floors |

Tracks run IDs: `tracks.<stage>.<chx>.<cond>.ho-<line>.s<seed>` — stage `genomic|spliced`, chx
`free|flux`, cond `pos|film|corgi|unbiased` (`@head|@trunk`), holdout `K562|HeLa|U2OS|RPE1`.
Promoted unbiased config: `configs/tracks/spliced_flux_unbiased.yaml` (replaces earlier
`configs/tracks/spliced_flux_pos.yaml` for multi-condition unbiased PCA conditioning). Do not
reintroduce ephemeral P-numbers, step numbers, or class numbers in committed code, configs, or docs.

AlphaGenome only. Evo2 was removed 2026-11-12 (archived at tag `archive/pre-cleanup-2026-11-12`).

## Evaluation rules

`docs/INFERENCE_AND_EVALUATION.md`. Splits: val `chr7`, sealed test `chr8`/`chr9`; leave-one-cell-line-out
with RPE1's three states as one group. Decide on val with 3 seeds; score test once behind `--i-am-final`.
Judge against `floor.*` and `baseline.ag`, never chance. Exclude `AAG`/`AGG` in-CDS drug-pause codons
from positive non-canonical start scoring (FINDINGS §17).

## Directory map

```
src/tisiago/
  tracks/      samples, psite, track_io, targets, data, augment, masking, rna_features, expression,
               windows, qc, model, loss, head_kinds, checkpoint, train_genomic, txcache, cache_seq,
               fastloop, train_spliced, predict_tracks, evaluate, periodicity, scorecard, metrics
               handoff          tisatlas handoff/tisiago_inputs -> TxCache bridge
               release_ingest   tisatlas release/ direct discovery + leak-free unbiased PCA state
  calling/     track_score (baseline bigWig protocol), start_scorer (TxCache 1-bp scorer + ISM),
               swissisoform_export (41-col swissisoform_starts.parquet), ribotish (call parsing)
  truth/       schema (shared START_CODONS/STOP_CODONS/BASE_CHARS), load, psite_check, differential
  evaluation/  start_metrics (M1, M2)
  baseline/    manifest, enumerate_codons, sequence, tiling, extract, extraction_io, store,
               shard_io, dataset_config, backend_contract, onehot, caller, linear_head, evaluate
configs/       tracks/spliced_flux_unbiased.yaml (canonical), tracks/spliced_flux_pos.yaml, *.yaml
benchmarks/    tisatlas_bench/ (external model evaluation CLI + sealed chr8/chr9 leaderboard)
scripts/       run_tracks_*.sh, run_calling_*.sh, run_baseline_*.sh (Slurm; source _common.sh)
docs/          PLAN, PRINCIPLES, INFERENCE_AND_EVALUATION, DATA_CONTRACT, WORKPLAN, specs/
# Gitignored local runtime tree (NEVER commit; NEVER delete preserved search/run dirs):
data/          local caches & reference stores
work/          runs/ (archived/local outputs), search/, notes/
tmp/           ALL repo-local temp files (pytest/, uv/, scratch/) — NEVER system /tmp!
```

Checkpoints register their head as `p6_rnacond_<line>`; keep that name so existing checkpoints load.
Local hillclimb/evoloop archives (`work/search/evoloop_search/`, `work/search/evoloop_search_gpu/`,
`work/search/hillclimb_adapter/`) and historical runs (`work/runs/`) are preserved locally under
gitignored `work/` — never delete them.

## Environments & verification

| Stage | Environment |
|---|---|
| CPU: baseline, truth, metrics, `ruff`, non-JAX tests | conda `tisiago` (`uv pip install -e ".[dev,extract,tracks]"`) |
| GPU: baseline extraction | conda `alphagenome` |
| GPU: tracks training/prediction; JAX tests | uv `.venv/agft` (`scripts/run_tracks_env_setup.sh`, `requirements-agft.lock`) |

```bash
eval "$(conda shell.bash hook)" && conda activate tisiago
ruff check . && ruff format --check .
python -m pytest                              # CPU suite; JAX tests skip cleanly via importorskip
JAX_PLATFORMS=cpu PYTHONPATH=src .venv/agft/bin/python -m pytest \
  tests/test_tracks_fastloop.py tests/test_release_and_swissisoform.py   # JAX tests
```

## Invariants

- Never use system `/tmp`; route `TMPDIR=./tmp/scratch`, `UV_CACHE_DIR=./tmp/uv`, and `pytest --basetemp=./tmp/pytest`.
- Site paths and Slurm partitions live in gitignored `.env` (keys in `.env.example`); library code (`src/`, `configs/**`, `benchmarks/tisatlas_bench/`) must never embed site paths (`tests/test_portability.py` enforces this).
- Optional heavy dependencies (`pyBigWig`, `jax`) must be imported lazily so base CPU imports and tests never fail.
- Never write to upstream read-only data directories (`tisatlas_data`, `aTIS_data`); never commit unless explicitly asked.
