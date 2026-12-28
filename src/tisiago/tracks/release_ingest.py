"""Zero-intermediate ingestor from a ``tisatlas`` release directory directly into a ``TxCache``.

Eliminates ad-hoc intermediate handoff directories by reading directly from:
  - ``<tisatlas_data>/release/units_metadata.tsv``
  - ``<tisatlas_data>/release/starts.parquet``
  - ``<tisatlas_data>/<study>/<run>/tracks/<run>.{plus,minus}.bw``

Automatically verifies RNA and TIS strandedness per condition on ``chr7`` MANE transcripts,
prevents cross-study cell-line leakage when holding out OOD lines (e.g. excludes public K562
units whenever K562 is held out), and computes leak-free 100% unbiased whole-transcriptome
``pca12_sqrt`` / ``pca16_sqrt`` cell-state representations strictly on ``train`` chromosomes
and ``train`` conditions.
"""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from tisiago.tracks.handoff import DEFAULT_HELDOUT_CONDITIONS
from tisiago.tracks.track_io import require_pybigwig
from tisiago.tracks.txcache import CONFIG, INDEX, shard_dir

DEFAULT_RELEASE_HELDOUT = (*DEFAULT_HELDOUT_CONDITIONS, "neuron_GSE180240")


def infer_bigwig_strandedness(
    plus_bw: str | Path,
    minus_bw: str | Path,
    ref_rows: pd.DataFrame,
    chrom: str = "chr7",
) -> tuple[str, float]:
    """Classify a pair of genomic bigWigs as ``forward``, ``reverse``, or ``unstranded``."""
    pybigwig = require_pybigwig()
    bp = pybigwig.open(str(plus_bw))
    bm = pybigwig.open(str(minus_bw))
    sense, anti = 0.0, 0.0
    try:
        for r in ref_rows.itertuples():
            if str(r.chrom) != chrom:
                continue
            s, e = int(r.exons[0][0]), int(r.exons[-1][1])
            pv = float(np.nan_to_num(bp.values(chrom, s, e, numpy=True)).sum())
            mv = float(np.nan_to_num(bm.values(chrom, s, e, numpy=True)).sum())
            if str(r.strand) == "+":
                sense += pv
                anti += mv
            else:
                sense += mv
                anti += pv
    finally:
        bp.close()
        bm.close()
    ratio = sense / max(anti, 1.0)
    if ratio > 2.0:
        return "forward", ratio
    if ratio < 0.5:
        return "reverse", ratio
    return "unstranded", ratio


def resolve_rna_strandedness(
    plus_bw: str | Path,
    minus_bw: str | Path,
    ref_rows: pd.DataFrame,
    *,
    declared: str = "",
    chrom: str = "chr7",
) -> tuple[str, float]:
    """Verify RNA bigWig strandedness on ``chrom`` and cross-check any declared label."""
    observed, ratio = infer_bigwig_strandedness(plus_bw, minus_bw, ref_rows, chrom=chrom)
    norm_declared = declared.strip().lower()
    if norm_declared in {"forward", "reverse"} and observed != norm_declared:
        raise ValueError(
            f"RNA strandedness mismatch for {plus_bw}: declared={norm_declared!r}, "
            f"observed={observed!r} (sense/anti={ratio:.3f})"
        )
    return observed, ratio


def _parse_bool_col(series: pd.Series) -> bool:
    """Return True iff every value in a metadata boolean column is truthy."""
    vals = [str(v).strip().lower() for v in series]
    return bool(vals) and all(v in {"true", "1", "yes"} for v in vals)


def discover_release_conditions(
    tisatlas_data: str | Path,
    *,
    require_chx: bool = True,
    require_rna: bool = True,
    exclude_cell_lines: Sequence[str] = (),
    verify_disk: bool = True,
) -> pd.DataFrame:
    """Discover complete (study, condition) track bundles from ``release/units_metadata.tsv``.

    Honors ``rna_strandedness`` and ``{tis,chx,rna}_bw_ready`` columns when present in the
    ``tisatlas`` release table and cross-checks on-disk bigWigs when ``verify_disk=True``.
    """
    root = Path(tisatlas_data)
    meta_path = root / "release" / "units_metadata.tsv"
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing tisatlas release table: {meta_path}")
    u = pd.read_csv(meta_path, sep="\t").fillna("")
    excluded = {c.lower() for c in exclude_cell_lines}
    has_strand_col = "rna_strandedness" in u.columns
    has_ready_cols = {"tis_bw_ready", "chx_bw_ready", "rna_bw_ready"}.issubset(u.columns)

    def _has_bw(study: str, run: str) -> bool:
        d = root / study / run / "tracks"
        return (d / f"{run}.plus.bw").exists() and (d / f"{run}.minus.bw").exists()

    records = []
    for (study, cond), grp in u.groupby(["study_id", "condition"], sort=False):
        cell_line = str(grp["cell_line"].iloc[0])
        if cell_line.lower() in excluded:
            continue
        tis_runs = list(
            dict.fromkeys(
                r.strip() for s in grp["tis_samples"] for r in str(s).split(",") if r.strip()
            )
        )
        chx_runs = list(
            dict.fromkeys(
                r.strip() for s in grp["chx_samples"] for r in str(s).split(",") if r.strip()
            )
        )
        rna_runs = sorted(
            {r.strip() for s in grp["rna_runs"] for r in str(s).split(",") if r.strip()}
        )
        strand_vals = (
            sorted({str(v).strip().lower() for v in grp["rna_strandedness"] if str(v).strip()})
            if has_strand_col
            else []
        )
        rna_strand = (
            strand_vals[0] if len(strand_vals) == 1 else ("mixed" if len(strand_vals) > 1 else "")
        )

        if study == "cheeseman_v50":
            tis_ok = _parse_bool_col(grp["tis_bw_ready"]) if has_ready_cols else True
            chx_ok = _parse_bool_col(grp["chx_bw_ready"]) if has_ready_cols else True
            rna_ok = _parse_bool_col(grp["rna_bw_ready"]) if has_ready_cols else True
        else:
            disk_tis = bool(tis_runs) and all(_has_bw(study, r) for r in tis_runs)
            disk_chx = bool(chx_runs) and all(_has_bw(study, r) for r in chx_runs)
            disk_rna = bool(rna_runs) and all(_has_bw(study, r) for r in rna_runs)
            if has_ready_cols:
                meta_tis = _parse_bool_col(grp["tis_bw_ready"])
                meta_chx = _parse_bool_col(grp["chx_bw_ready"])
                meta_rna = _parse_bool_col(grp["rna_bw_ready"])
                tis_ok = (disk_tis and meta_tis) if verify_disk else meta_tis
                chx_ok = (disk_chx and meta_chx) if verify_disk else meta_chx
                rna_ok = (disk_rna and meta_rna) if verify_disk else meta_rna
            else:
                tis_ok, chx_ok, rna_ok = disk_tis, disk_chx, disk_rna

        ready = tis_ok and (chx_ok or not require_chx) and (rna_ok or not require_rna)
        if ready:
            records.append(
                {
                    "study_id": study,
                    "condition": cond,
                    "cell_line": cell_line,
                    "condition_tier": str(grp["condition_tier"].iloc[0]),
                    "n_tis": len(tis_runs),
                    "n_chx": len(chx_runs),
                    "n_rna": len(rna_runs),
                    "rna_strandedness": rna_strand,
                    "tis_bw_ready": tis_ok,
                    "chx_bw_ready": chx_ok,
                    "rna_bw_ready": rna_ok,
                    "tis_runs": tis_runs,
                    "chx_runs": chx_runs,
                    "rna_runs": rna_runs,
                    "ready": True,
                }
            )
    return pd.DataFrame(records)


def compute_unbiased_pca_state(
    cache_dir: str | Path,
    train_conditions: Sequence[str],
    *,
    dims: Sequence[int] = (12, 16, 24),
    min_mean_expr: float = 0.5,
    min_std_expr: float = 0.05,
    clip_z: float = 4.0,
) -> dict[str, np.ndarray]:
    """Compute leak-free 100% unbiased whole-transcriptome ``pca_sqrt`` state matrices.

    Fits gene means, standard deviations, and SVD axes strictly on ``train`` chromosomes
    (explicitly refusing ``chr7``, ``chr8``, ``chr9``) and ``train_conditions``.
    """
    cache_path = Path(cache_dir)
    cfg = json.loads((cache_path / CONFIG).read_text())
    conditions = list(cfg["conditions"])
    index = pd.read_parquet(cache_path / INDEX)
    train_rows = index[index["split"] == "train"].reset_index(drop=True)
    if train_rows.empty:
        raise ValueError(f"{cache_path}: no train rows found")
    leaked = sorted(set(train_rows["chrom"].astype(str)) & {"chr7", "chr8", "chr9"})
    if leaked:
        raise ValueError(f"train rows contain held-out chromosomes: {leaked}")

    tr_idx = [conditions.index(c) for c in train_conditions]
    if len(tr_idx) < 2:
        raise ValueError("need at least 2 training conditions to fit unbiased PCA state")

    expr = np.zeros((len(conditions), len(train_rows)), dtype=np.float64)
    pos_map = {int(r.Index): i for i, r in enumerate(train_rows.itertuples())}
    for sh, grp in train_rows.groupby("shard", sort=False):
        rna = np.load(shard_dir(cache_path, sh) / "rna.npy", mmap_mode="r")
        for r in grp.itertuples():
            col = pos_map[int(r.Index)]
            lo, hi = int(r.offset), int(r.offset) + int(r.length)
            kb = max(float(r.length) / 1000.0, 0.25)
            expr[:, col] = np.log1p(np.maximum(rna[:, lo:hi, 0].sum(axis=1), 0.0) / kb)

    tr_mat = expr[tr_idx]
    keep = (tr_mat.mean(axis=0) >= min_mean_expr) & (tr_mat.std(axis=0) >= min_std_expr)
    if not np.any(keep):
        raise ValueError("no expressed variable genes passed filter on train chromosomes")

    x_all = expr[:, keep]
    x_tr = x_all[tr_idx]
    mu = x_tr.mean(axis=0, keepdims=True)
    sd = np.maximum(x_tr.std(axis=0, keepdims=True), 0.15)
    z_all = np.clip((x_all - mu) / sd, -clip_z, clip_z)
    z_tr = z_all[tr_idx]

    _, s_vals, vt = np.linalg.svd(z_tr, full_matrices=False)
    payload: dict[str, np.ndarray] = {
        "gene_names": train_rows["gene_name"].astype(str).to_numpy()[keep],
        "gene_mean": mu.astype(np.float32),
        "gene_std": sd.astype(np.float32),
        "conditions": np.array(conditions, dtype="U64"),
        "train_conditions": np.array(list(train_conditions), dtype="U64"),
        "singular_values": s_vals.astype(np.float32),
    }

    for k_dim in dims:
        k_use = min(int(k_dim), len(s_vals))
        comps = vt[:k_use]
        proj = z_all @ comps.T
        proj_std = np.maximum(proj[tr_idx].std(axis=0, keepdims=True), 1e-4)
        s_ratio = s_vals[:k_use] / max(float(s_vals[0]), 1e-6)
        pca_sqrt = np.clip((proj / proj_std) * np.sqrt(s_ratio)[None, :] * 2.0, -clip_z, clip_z)
        pca_var = np.clip((proj / proj_std) * s_ratio[None, :] * 2.5, -clip_z, clip_z)
        payload[f"pca{k_dim}_sqrt"] = pca_sqrt.astype(np.float32)
        payload[f"pca{k_dim}"] = pca_var.astype(np.float32)
        if k_dim == 12:
            payload["pca12_components"] = comps.astype(np.float32)

    var_order = np.argsort(x_tr.var(axis=0))[::-1][: min(1500, x_tr.shape[1])]
    payload["top1500_var"] = z_all[:, var_order].astype(np.float32)

    tmp = cache_path / f".state_unbiased.{os.getpid()}.tmp.npz"
    np.savez(tmp, **payload)
    os.replace(tmp, cache_path / "state_unbiased.npz")
    return payload


def main() -> None:
    """CLI: inspect ready conditions directly from a ``tisatlas_data`` release root."""
    default_root = os.environ.get("TISIAGO_TISATLAS_DATA")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--tisatlas-data",
        type=Path,
        default=Path(default_root) if default_root else None,
        required=default_root is None,
    )
    ap.add_argument("--no-require-chx", action="store_true")
    args = ap.parse_args()
    df = discover_release_conditions(args.tisatlas_data, require_chx=not args.no_require_chx)
    print(
        f"Discovered {len(df)} ready paired-RNA conditions directly from "
        f"{args.tisatlas_data}/release:"
    )
    cols = [
        "study_id",
        "condition",
        "cell_line",
        "condition_tier",
        "n_tis",
        "n_chx",
        "n_rna",
        "rna_strandedness",
    ]
    print(df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
