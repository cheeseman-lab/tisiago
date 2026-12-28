"""Ingest a ``tisatlas`` input hand-off into a multi-condition transcript cache.

Reads ``conditions.tsv``, ``manifest.tsv``, ``rna_pairing.tsv``, ``psite_check.tsv``,
``truth_starts.parquet`` and ``annotation/transcripts_gencode_v50.parquet`` from a hand-off
directory (``--handoff-dir`` or ``$TISIAGO_HANDOFF_DIR``):

- asserts canonical 0-offset P-sites on both strands (no ``RIBOTISH_MINUS_SHIFT``);
- pools multi-replicate ``TIS`` and ``CHX`` bigWigs for public conditions without shipped pools;
- flips sense/antisense strands for ``reverse``-stranded public RNA 5'-end libraries;
- aligns GENCODE v50 MANE transcripts with an existing Stage-1 embedding cache (reusing ``emb.npy``,
  ``seq.npy`` and ``pca.npz`` strictly on exon-identical ``train``/``val`` transcripts);
- computes leak-free global trans-regulator cell-state vectors strictly from ``train``-chromosome
  gene RNA counts standardised on training conditions only.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from tisiago.tracks.track_io import require_pybigwig
from tisiago.tracks.txcache import (
    CACHE_VERSION,
    CONFIG,
    INDEX,
    PCA_FILE,
    SITES,
    TEST_SPLIT,
    _save_npy,
    _write_json,
    fit_pca,
    junctions_of,
    shard_dir,
    shard_sizes,
    unit_of,
)
from tisiago.truth.differential import all_differential_starts, usage_shares
from tisiago.truth.load import load_annotation, load_truth
from tisiago.truth.schema import cds_tx_bounds, parse_blocks

RNA_REFERENCE_DEPTH = 5e7


STATE_FILE = "state.npz"
TRUTH_VAL_FILE = "truth_val.parquet"
DIFF_VAL_FILE = "differential_val.parquet"

DEFAULT_HELDOUT_CONDITIONS = (
    "K562",
    "Huh7_SRP530258",
    "HBL-1_PRJNA647736",
    "MRC5_GSE252692",
)
RPE1_STATE_CONDITIONS = ("RPE1_Async", "RPE1_Que", "RPE1_Sen")

# Curated human translation-initiation, scanning, stringency, ISR, re-initiation & RBP factors.
# Only genes residing on ``train`` chromosomes ever enter the cell-state vector.
TRANS_REGULATOR_GENES = (
    "EIF1",
    "EIF1B",
    "EIF1AX",
    "EIF5",
    "BZW1",
    "BZW2",
    "EIF2S1",
    "EIF2S2",
    "EIF2S3",
    "EIF2B1",
    "EIF2B2",
    "EIF2B3",
    "EIF2B4",
    "EIF2B5",
    "EIF2AK2",
    "EIF2AK3",
    "EIF2AK4",
    "ATF4",
    "PPP1R15A",
    "EIF4E",
    "EIF4E2",
    "EIF4EBP1",
    "EIF4EBP2",
    "EIF4G1",
    "EIF4G2",
    "EIF4G3",
    "EIF4A1",
    "EIF4A2",
    "EIF4B",
    "EIF4H",
    "DDX3X",
    "DHX29",
    "EIF3A",
    "EIF3B",
    "EIF3C",
    "EIF3D",
    "EIF3E",
    "EIF3G",
    "EIF3I",
    "RPS26",
    "RPL41",
    "DENR",
    "MCTS1",
    "ABCE1",
    "ETF1",
    "GSPT1",
    "PABPC1",
    "LARP1",
    "MTOR",
    # Physiological proliferation/quiescence/senescence/ISR/RBP RNA sensors (train-chrs only)
    "MKI67",
    "PCNA",
    "TOP2A",
    "CDK1",
    "CCNB1",
    "MYC",
    "CDKN1A",
    "CDKN2A",
    "CDKN1B",
    "GADD45A",
    "DDIT3",
    "SESN2",
    "SQSTM1",
    "YBX1",
    "ELAVL1",
    "FMR1",
)


def verify_handoff_psites(handoff_dir: str | Path) -> pd.DataFrame:
    """Assert every Ribo-seq track in ``psite_check.tsv`` has canonical 0-offset P-sites."""
    path = Path(handoff_dir) / "psite_check.tsv"
    table = pd.read_csv(path, sep="\t")
    for col in ("plus_offset", "minus_offset", "minus_genomic_shift"):
        if col in table.columns and (table[col].to_numpy(int) != 0).any():
            bad = table[table[col].to_numpy(int) != 0]
            raise ValueError(f"{path}: {len(bad)} tracks have non-zero {col}")
    if "ok" in table.columns and not table["ok"].astype(bool).all():
        raise ValueError(f"{path}: one or more tracks failed check_psite_convention")
    return table


def condition_track_plan(
    handoff_dir: str | Path,
    exclude_sets: Sequence[str] = ("public_train_only",),
    rna_reference_depth: float = RNA_REFERENCE_DEPTH,
) -> dict[str, dict]:
    """Build per-condition Ribo-seq (rep1, rep2, pooled) and strand-aware RNA track specifications.

    For ``reverse``-stranded RNA libraries (``strand_label == 'reverse'`` in ``rna_pairing.tsv``),
    ``strand_flip`` is set to ``True`` so genomic plus/minus tracks map to antisense/sense mRNA.
    """
    root = Path(handoff_dir)
    conds_df = pd.read_csv(root / "conditions.tsv", sep="\t").fillna("")
    manifest = pd.read_csv(root / "manifest.tsv", sep="\t").fillna("")
    pairing = pd.read_csv(root / "rna_pairing.tsv", sep="\t").fillna("")

    if exclude_sets:
        conds_df = conds_df[~conds_df["set"].astype(str).isin(set(exclude_sets))]
    conds_df = conds_df.reset_index(drop=True)

    rna_rows = manifest[manifest["kind"].astype(str).str.startswith("RNA")].drop_duplicates(
        "library_id"
    )
    rna_totals = (
        pd.to_numeric(rna_rows.set_index("library_id")["total_psites"], errors="coerce")
        .fillna(0.0)
        .to_dict()
    )

    plans: dict[str, dict] = {}
    for crow in conds_df.itertuples():
        cond = str(crow.condition)
        sub_m = manifest[manifest["condition"].astype(str) == cond]
        ribo_plan: dict[str, dict] = {}
        for kind, key in (("TIS", "tis"), ("CHX", "chx")):
            rows_k = sub_m[sub_m["kind"].astype(str) == kind]
            by_rep = {
                str(r.replicate): (str(r.plus_bw), str(r.minus_bw)) for r in rows_k.itertuples()
            }
            if "1" not in by_rep or "2" not in by_rep:
                raise ValueError(
                    f"{cond} {kind}: missing rep1 or rep2 tracks (got {sorted(by_rep)})"
                )
            if "pooled" in by_rep:
                pooled = [by_rep["pooled"]]
            else:
                numeric_reps = sorted((r for r in by_rep if r.isdigit()), key=lambda x: int(x))
                pooled = [by_rep[r] for r in numeric_reps]
            ribo_plan[key] = {
                "rep1": [by_rep["1"]],
                "rep2": [by_rep["2"]],
                "pooled": pooled,
            }

        sub_p = pairing[
            (pairing["condition"].astype(str) == cond)
            & (pairing["rna_bam_present"].astype(str).str.lower() == "true")
        ]
        # For inhouse same-lysate libraries, prefer the TIS-lysate RNA tracks (matched in release);
        # if none marked, take all unique libraries.
        if (sub_p["rna_source"].astype(str) == "same_lysate_input").any():
            tis_lysate = sub_p[sub_p["rna_lysate"].astype(str) == "TIS"]
            if len(tis_lysate):
                sub_p = tis_lysate
        sub_p = sub_p.drop_duplicates("rna_library_id")
        if sub_p.empty:
            raise ValueError(f"{cond}: no present RNA 5'-end tracks in rna_pairing.tsv")

        rna_libs = []
        total_rna = 0.0
        for r in sub_p.itertuples():
            lib_id = str(r.rna_library_id)
            flip = str(r.strand_label).strip().lower() == "reverse"
            tot = float(rna_totals.get(lib_id, 0.0))
            if tot <= 0:
                pybigwig = require_pybigwig()
                for p in (r.rna_plus_bw, r.rna_minus_bw):
                    bw = pybigwig.open(str(p))
                    try:
                        tot += float(bw.header()["sumData"])
                    finally:
                        bw.close()
            total_rna += tot
            rna_libs.append(
                {
                    "library_id": lib_id,
                    "plus_bw": str(r.rna_plus_bw),
                    "minus_bw": str(r.rna_minus_bw),
                    "strand_flip": flip,
                    "total_reads": tot,
                }
            )
        if total_rna <= 0:
            raise ValueError(f"{cond}: total RNA reads <= 0")
        plans[cond] = {
            "condition": cond,
            "set": str(crow.set),
            "study_id": str(crow.study_id),
            "cell_line": str(crow.cell_line),
            "tis_drug": str(crow.tis_drug),
            "chase_group": str(crow.chase_group),
            "calls_level_exact": str(crow.calls_level_exact).lower() == "true",
            "tis": ribo_plan["tis"],
            "chx": ribo_plan["chx"],
            "rna": rna_libs,
            "rna_total_reads": total_rna,
            "rna_scale": float(rna_reference_depth / total_rna),
        }
    return plans


def align_v50_index(
    base_index: pd.DataFrame, annotation_path: str | Path
) -> tuple[pd.DataFrame, dict]:
    """Keep ``base_index`` transcripts whose exon coordinates match GENCODE v50 identically.

    Returns ``(aligned_index, shard_row_slices)`` where ``shard_row_slices[shard]`` is a boolean
    mask of base-shard nucleotide positions retained in the aligned shard.
    """
    if (base_index["split"] == TEST_SPLIT).any():
        raise ValueError("refusing to build a train/val handoff cache from a test index")
    leaked = sorted(set(base_index["chrom"].astype(str)) & {"chr8", "chr9"})
    if leaked:
        raise ValueError(f"base_index contains sealed test chromosomes {leaked}")

    ann = load_annotation(annotation_path)
    ann["base_tid"] = ann["transcript_id"].str.split(".").str[0]
    ann_by_base = ann.drop_duplicates("base_tid").set_index("base_tid")

    kept_rows = []
    shard_masks: dict[str, np.ndarray] = {}
    for shard, group in base_index.groupby("shard", sort=False):
        total_len = int(group["length"].sum())
        mask = np.zeros(total_len, dtype=bool)
        for row in group.itertuples():
            base_tid = str(row.transcript_id).split(".")[0]
            if base_tid not in ann_by_base.index:
                continue
            arow = ann_by_base.loc[base_tid]
            if str(arow.chrom) != str(row.chrom) or str(arow.strand) != str(row.strand):
                continue
            v50_exons = sorted(
                zip(parse_blocks(arow.exon_starts), parse_blocks(arow.exon_ends), strict=True)
            )
            base_exons = [(int(s), int(e)) for s, e in row.exons]
            if base_exons != v50_exons:
                continue
            cds_bounds = cds_tx_bounds(
                str(arow.strand),
                v50_exons_starts(v50_exons),
                v50_exons_ends(v50_exons),
                arow.cds_start,
                arow.cds_end,
            )
            if cds_bounds is None:
                continue
            lo, hi = int(row.offset), int(row.offset) + int(row.length)
            mask[lo:hi] = True
            rec = row._asdict()
            rec.pop("Index", None)
            rec["transcript_id"] = str(arow.transcript_id)
            rec["v49_transcript_id"] = str(row.transcript_id)
            rec["exons"] = [list(e) for e in v50_exons]
            rec["cds_start"], rec["cds_end"] = int(cds_bounds[0]), int(cds_bounds[1])
            rec["junctions"] = junctions_of(unit_of(row))
            kept_rows.append(rec)
        shard_masks[str(shard)] = mask

    aligned = pd.DataFrame(kept_rows).reset_index(drop=True)
    if aligned.empty:
        raise ValueError("no exon-identical transcripts matched GENCODE v50")
    aligned["shard"] = aligned["split"] + "_" + aligned["chrom"]
    aligned["offset"] = (
        aligned.groupby("shard", sort=False)["length"].cumsum() - aligned["length"]
    ).astype(np.int64)
    return aligned, shard_masks


def v50_exons_starts(exons: Sequence[tuple[int, int]]) -> list[int]:
    """Start coordinates of ``exons``."""
    return [int(s) for s, _ in exons]


def v50_exons_ends(exons: Sequence[tuple[int, int]]) -> list[int]:
    """End coordinates of ``exons``."""
    return [int(e) for _, e in exons]


def _read_span(bw_paths: Sequence[str], chrom: str, lo: int, hi: int) -> np.ndarray:
    """Sum of 1-bp bigWigs over ``chrom:[lo, hi)``; 0 outside chromosome bounds."""
    out = np.zeros(max(0, hi - lo), dtype=np.float32)
    if hi <= lo:
        return out
    pybigwig = require_pybigwig()
    for path in bw_paths:
        bw = pybigwig.open(str(path))
        if bw is None:
            raise FileNotFoundError(path)
        try:
            size = bw.chroms().get(chrom, 0)
            a, b = max(0, lo), min(hi, size)
            if b > a:
                vals = bw.values(chrom, a, b, numpy=True)
                out[a - lo : b - lo] += np.nan_to_num(np.asarray(vals, dtype=np.float32), nan=0.0)
        finally:
            bw.close()
    return out


def _extract_transcript_slices(
    span: np.ndarray, span_lo: int, rows: pd.DataFrame, strand_sign: int
) -> np.ndarray:
    """Slice exon intervals for ``rows`` of one strand out of a contiguous chromosome ``span``."""
    out = []
    for row in rows.itertuples():
        parts = [span[int(s) - span_lo : int(e) - span_lo] for s, e in row.exons]
        vec = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
        out.append(vec if strand_sign > 0 else vec[::-1])
    return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)


def _build_handoff_shard_job(job: tuple) -> tuple[str, dict[str, list[bool]]]:
    """Worker: write ``emb.npy``, ``seq.npy``, ``rna.npy``, ``tis.npy``, ``chx.npy`` for 1 shard."""
    shard, rows, mask, base_cache, out_cache, conditions, plans, min_expr_rna = job
    base_shard = shard_dir(base_cache, shard)
    dest = shard_dir(out_cache, shard)
    dest.mkdir(parents=True, exist_ok=True)

    # Symlink frozen 1-bp DNA embeddings & sequence codes when 100% of shard positions match,
    # otherwise slice only the v50-identical transcript spans.
    for key, dtype in (("emb", np.float16), ("seq", np.int8)):
        src_file = (base_shard / f"{key}.npy").resolve()
        dst_file = dest / f"{key}.npy"
        if not src_file.exists():
            continue
        if dst_file.exists() or dst_file.is_symlink():
            dst_file.unlink()
        if bool(mask.all()):
            dst_file.symlink_to(src_file)
        else:
            arr = np.asarray(np.load(src_file, mmap_mode="r")[mask], dtype=dtype)
            _save_npy(dst_file, arr)

    chrom = str(rows["chrom"].iloc[0])
    span_lo = int(min(e[0] for ex in rows["exons"] for e in ex))
    span_hi = int(max(e[1] for ex in rows["exons"] for e in ex))
    total_nt = int(rows["length"].sum())
    n_cond = len(conditions)

    tx_meta = [
        (
            int(r.offset),
            int(r.offset) + int(r.length),
            str(r.strand),
            [(int(s), int(e)) for s, e in r.exons],
        )
        for r in rows.itertuples()
    ]
    expressed: dict[str, list[bool]] = {c: [] for c in conditions}

    # Resume fast if this shard's rna/tis/chx arrays were already written atomically
    if all((dest / f"{name}.npy").exists() for name in ("rna", "tis", "chx")):
        rna_mm = np.load(dest / "rna.npy", mmap_mode="r")
        tis_mm = np.load(dest / "tis.npy", mmap_mode="r")
        chx_mm = np.load(dest / "chx.npy", mmap_mode="r")
        if (
            rna_mm.shape == (n_cond, total_nt, 2)
            and tis_mm.shape == (n_cond, total_nt, 3)
            and chx_mm.shape == (n_cond, total_nt, 3)
        ):
            for k, cond in enumerate(conditions):
                for lo, hi, _, _ in tx_meta:
                    is_expr = bool(
                        float(rna_mm[k, lo:hi, 0].sum()) >= min_expr_rna
                        or float(tis_mm[k, lo:hi, 2].sum() + chx_mm[k, lo:hi, 2].sum()) >= 10.0
                    )
                    expressed[cond].append(is_expr)
            return shard, expressed

    rna_arr = np.zeros((n_cond, total_nt, 2), dtype=np.float32)
    tis_arr = np.zeros((n_cond, total_nt, 3), dtype=np.float32)
    chx_arr = np.zeros((n_cond, total_nt, 3), dtype=np.float32)

    for k, cond in enumerate(conditions):
        plan = plans[cond]
        # 1. RNA 5'-end tracks (sense, antisense), flipping strands when strand_flip is True
        plus_rna = np.zeros(span_hi - span_lo, dtype=np.float32)
        minus_rna = np.zeros(span_hi - span_lo, dtype=np.float32)
        for lib in plan["rna"]:
            p_bw = lib["minus_bw"] if lib["strand_flip"] else lib["plus_bw"]
            m_bw = lib["plus_bw"] if lib["strand_flip"] else lib["minus_bw"]
            plus_rna += _read_span([p_bw], chrom, span_lo, span_hi)
            minus_rna += _read_span([m_bw], chrom, span_lo, span_hi)
        scale = float(plan["rna_scale"])
        plus_rna *= scale
        minus_rna *= scale

        for lo, hi, strand, exons in tx_meta:
            sense_src = plus_rna if strand == "+" else minus_rna
            anti_src = minus_rna if strand == "+" else plus_rna
            s_vec = np.concatenate([sense_src[s - span_lo : e - span_lo] for s, e in exons])
            a_vec = np.concatenate([anti_src[s - span_lo : e - span_lo] for s, e in exons])
            if strand == "-":
                s_vec = s_vec[::-1]
                a_vec = a_vec[::-1]
            rna_arr[k, lo:hi, 0] = s_vec
            rna_arr[k, lo:hi, 1] = a_vec
        del plus_rna, minus_rna

        # 2. TIS & CHX canonical P-sites: stream one replicate span at a time (~2 GB/worker cap)
        for lib_key, target_arr in (("tis", tis_arr), ("chx", chx_arr)):
            rep1_2_pairs = plan[lib_key]["rep1"] + plan[lib_key]["rep2"]
            reuse_sum = plan[lib_key]["pooled"] == rep1_2_pairs
            for r_idx, rep_key in enumerate(("rep1", "rep2", "pooled")):
                if rep_key == "pooled" and reuse_sum:
                    target_arr[k, :, 2] = target_arr[k, :, 0] + target_arr[k, :, 1]
                    continue
                pairs = plan[lib_key][rep_key]
                p_span = _read_span([p for p, _ in pairs], chrom, span_lo, span_hi)
                m_span = _read_span([m for _, m in pairs], chrom, span_lo, span_hi)
                for lo, hi, strand, exons in tx_meta:
                    r_src = p_span if strand == "+" else m_span
                    r_vec = np.concatenate([r_src[s - span_lo : e - span_lo] for s, e in exons])
                    if strand == "-":
                        r_vec = r_vec[::-1]
                    target_arr[k, lo:hi, r_idx] = r_vec
                del p_span, m_span

        for lo, hi, _, _ in tx_meta:
            is_expr = bool(
                float(rna_arr[k, lo:hi, 0].sum()) >= min_expr_rna
                or float(tis_arr[k, lo:hi, 2].sum() + chx_arr[k, lo:hi, 2].sum()) >= 10.0
            )
            expressed[cond].append(is_expr)

    _save_npy(dest / "rna.npy", rna_arr)
    _save_npy(dest / "tis.npy", tis_arr)
    _save_npy(dest / "chx.npy", chx_arr)
    return shard, expressed


def compute_trans_state(
    cache_dir: str | Path,
    train_conditions: Sequence[str],
    regulator_genes: Sequence[str] = TRANS_REGULATOR_GENES,
    n_pca: int = 8,
    clip_z: float = 4.0,
) -> dict[str, np.ndarray]:
    """Compute leak-free global trans-regulator + transcriptome PCA cell-state vectors.

    Strictly sums sense ``rna.npy`` over ``train`` shards only (never ``val`` or ``test``) and fits
    all z-score / PCA parameters exclusively on ``train_conditions``.
    """
    cache_path = Path(cache_dir)
    cfg = json.loads((cache_path / CONFIG).read_text())
    conditions = list(cfg["conditions"])
    index = pd.read_parquet(cache_path / INDEX)
    train_rows = index[index["split"] == "train"].reset_index(drop=True)
    if train_rows.empty:
        raise ValueError(f"{cache_path}: no train rows for trans-state computation")
    leaked = sorted(set(train_rows["chrom"].astype(str)) & {"chr7", "chr8", "chr9"})
    if leaked:
        raise ValueError(f"train rows contain held-out chromosomes {leaked}")

    train_idx = [conditions.index(c) for c in train_conditions]
    if len(train_idx) < 2:
        raise ValueError("need at least 2 train_conditions to standardise trans-state")

    gene_counts = np.zeros((len(conditions), len(train_rows)), dtype=np.float64)
    pos_by_id = {int(r.Index): i for i, r in enumerate(train_rows.itertuples())}
    for shard, group in train_rows.groupby("shard", sort=False):
        rna = np.load(shard_dir(cache_path, shard) / "rna.npy", mmap_mode="r")
        for r in group.itertuples():
            col = pos_by_id[int(r.Index)]
            lo, hi = int(r.offset), int(r.offset) + int(r.length)
            # Length-normalised log1p expression (depth already scaled to 5e7)
            kb = max(float(r.length) / 1000.0, 0.25)
            gene_counts[:, col] = np.log1p(np.maximum(rna[:, lo:hi, 0].sum(axis=1), 0.0) / kb)

    gene_names = train_rows["gene_name"].astype(str).to_numpy()
    name_to_col = {name: i for i, name in enumerate(gene_names)}
    present_regs = [g for g in regulator_genes if g in name_to_col]
    if not present_regs:
        raise ValueError("none of regulator_genes found on train chromosomes")
    reg_cols = np.array([name_to_col[g] for g in present_regs], dtype=np.int64)
    raw_reg = gene_counts[:, reg_cols]
    reg_mean = raw_reg[train_idx].mean(axis=0, keepdims=True)
    reg_std = np.maximum(raw_reg[train_idx].std(axis=0, keepdims=True), 0.1)
    z_reg = np.clip((raw_reg - reg_mean) / reg_std, -clip_z, clip_z).astype(np.float32)

    k_pca = min(int(n_pca), len(train_idx) - 1, gene_counts.shape[1])
    if k_pca > 0:
        pca_fit = fit_pca(gene_counts[train_idx], dim=k_pca)
        proj = (gene_counts - pca_fit["mean"]) @ pca_fit["components"].T
        proj_std = np.maximum(proj[train_idx].std(axis=0, keepdims=True), 0.1)
        z_pca = np.clip(proj / proj_std, -clip_z, clip_z).astype(np.float32)
    else:
        z_pca = np.zeros((len(conditions), 0), dtype=np.float32)

    combined = np.concatenate([z_reg, z_pca], axis=1).astype(np.float32)
    payload = {
        "regulators": z_reg,
        "pca": z_pca,
        "combined": combined,
        "regulator_names": np.array(present_regs, dtype="U32"),
        "conditions": np.array(conditions, dtype="U64"),
        "train_conditions": np.array(list(train_conditions), dtype="U64"),
    }
    tmp = cache_path / f".{STATE_FILE}.{os.getpid()}.tmp.npz"
    np.savez(tmp, **payload)
    os.replace(tmp, cache_path / STATE_FILE)
    return payload


def build_val_truth_and_differential(
    handoff_dir: str | Path,
    aligned_index: pd.DataFrame,
    conditions: Sequence[str],
    out_cache: str | Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Write ``sites.parquet``, ``truth_val.parquet`` and ``differential_val.parquet`` (val)."""
    root = Path(handoff_dir)
    ann_path = root / "annotation" / "transcripts_gencode_v50.parquet"
    truth_path = root / "truth_starts.parquet"

    truth = load_truth(truth_path, ann_path, exclude_sets=("public_train_only",))
    val_truth = truth[(truth["split"] == "val") & (truth["condition"].isin(set(conditions)))].copy()
    val_truth = val_truth.reset_index(drop=True)

    # Map reproducible truth starts onto aligned val MANE transcripts for fastloop sites.parquet
    val_idx = aligned_index[aligned_index["split"] == "val"].reset_index(drop=True)
    lookup: dict[tuple[str, str, int], tuple[str, int]] = {}
    for row in val_idx.itertuples():
        for i, gpos in enumerate(unit_of(row).positions.tolist()):
            lookup.setdefault(
                (str(row.chrom), str(row.strand), int(gpos)), (str(row.transcript_id), i)
            )

    tistype_map = {
        "utr5": "5'UTR",
        "annotated": "Annotated",
        "cds_inframe": "CDS_inframe",
        "cds_outframe": "CDS_outframe",
        "other": "3'UTR",
    }
    site_rows = []
    for r in val_truth[val_truth["reproducible"]].itertuples():
        hit = lookup.get((str(r.chrom), str(r.strand), int(r.gpos)))
        if hit is not None:
            site_rows.append(
                (str(r.condition), hit[0], int(hit[1]), str(r.codon), tistype_map[str(r.region)])
            )
    sites_df = pd.DataFrame(
        site_rows, columns=["condition", "transcript_id", "tx_pos", "codon", "tistype"]
    ).drop_duplicates(["condition", "transcript_id", "tx_pos"])

    # Differential starts (M2) on val from rep1_c / rep2_c
    raw_cols = pd.read_parquet(
        truth_path, columns=["condition", "chrom", "strand", "gpos", "rep1_c", "rep2_c"]
    )
    merged = val_truth.merge(raw_cols, on=["condition", "chrom", "strand", "gpos"], how="left")
    parts = []
    for rep_num, col in ((1, "rep1_c"), (2, "rep2_c")):
        part = merged[["condition", "gene", "chrom", "strand", "gpos", col]].rename(
            columns={col: "count"}
        )
        part["count"] = part["count"].fillna(0.0).astype(float)
        part["rep"] = rep_num
        parts.append(part)
    shares = usage_shares(pd.concat(parts, ignore_index=True), group="gene")
    rpe1_present = [c for c in RPE1_STATE_CONDITIONS if c in set(conditions)]
    ood_present = [c for c in DEFAULT_HELDOUT_CONDITIONS if c in set(conditions)]
    diff_frames = []
    if len(rpe1_present) >= 2:
        d_rpe1 = all_differential_starts(shares, conditions=rpe1_present)
        if len(d_rpe1):
            d_rpe1["axis"] = "rpe1_state"
            diff_frames.append(d_rpe1)
    if len(ood_present) >= 2:
        d_ood = all_differential_starts(shares, conditions=ood_present)
        if len(d_ood):
            d_ood["axis"] = "ood_lines"
            diff_frames.append(d_ood)
    diff_df = (
        pd.concat(diff_frames, ignore_index=True)
        if diff_frames
        else pd.DataFrame(
            columns=[
                "condition_a",
                "condition_b",
                "chrom",
                "strand",
                "gpos",
                "delta",
                "direction",
                "axis",
            ]
        )
    )

    out = Path(out_cache)
    sites_df.to_parquet(out / SITES, index=False)
    val_truth.to_parquet(out / TRUTH_VAL_FILE, index=False)
    diff_df.to_parquet(out / DIFF_VAL_FILE, index=False)
    return sites_df, val_truth, diff_df


def build_handoff_txcache(
    handoff_dir: str | Path,
    base_cache: str | Path,
    out_cache: str | Path,
    *,
    heldout: Sequence[str] = DEFAULT_HELDOUT_CONDITIONS,
    exclude_sets: Sequence[str] = ("public_train_only",),
    min_expr_rna: float = 5.0,
    workers: int = 8,
) -> Path:
    """Build a GENCODE-v50-aligned, multi-condition ``TxCache`` from ``handoff_dir``."""
    t0 = time.time()
    handoff_dir, base_cache, out_cache = Path(handoff_dir), Path(base_cache), Path(out_cache)
    verify_handoff_psites(handoff_dir)
    plans = condition_track_plan(handoff_dir, exclude_sets=exclude_sets)
    conditions = list(plans)
    train_conditions = [c for c in conditions if c not in set(heldout)]
    if not train_conditions:
        raise ValueError("no training conditions remain outside heldout")

    base_index = pd.read_parquet(base_cache / INDEX)
    ann_path = handoff_dir / "annotation" / "transcripts_gencode_v50.parquet"
    aligned, shard_masks = align_v50_index(base_index, ann_path)

    # Drop old expressed_<C> columns; recompute cleanly for all 17 conditions
    drop_expr = [c for c in aligned.columns if c.startswith("expressed_")]
    aligned = aligned.drop(columns=drop_expr)

    out_cache.mkdir(parents=True, exist_ok=True)
    if (base_cache / PCA_FILE).exists():
        shutil.copyfile(base_cache / PCA_FILE, out_cache / PCA_FILE)

    shards = list(shard_sizes(aligned))
    jobs = [
        (
            s,
            aligned[aligned["shard"] == s].reset_index(drop=True),
            shard_masks[s],
            base_cache,
            out_cache,
            conditions,
            plans,
            float(min_expr_rna),
        )
        for s in shards
    ]

    shard_expr: dict[str, dict[str, list[bool]]] = {}
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            for s, expr in pool.map(_build_handoff_shard_job, jobs):
                shard_expr[s] = expr
                print(f"built shard {s} ({time.time() - t0:.1f}s)", flush=True)
    else:
        for job in jobs:
            s, expr = _build_handoff_shard_job(job)
            shard_expr[s] = expr
            print(f"built shard {s} ({time.time() - t0:.1f}s)", flush=True)

    # Attach expressed_<C> aligned with shard order
    for cond in conditions:
        flags = np.zeros(len(aligned), dtype=bool)
        for s in shards:
            loc = aligned["shard"].to_numpy() == s
            flags[loc] = np.asarray(shard_expr[s][cond], dtype=bool)
        aligned[f"expressed_{cond}"] = flags

    aligned.to_parquet(out_cache / INDEX, index=False)
    sites_df, val_truth, diff_df = build_val_truth_and_differential(
        handoff_dir, aligned, conditions, out_cache
    )

    base_cfg = json.loads((base_cache / CONFIG).read_text())
    split_counts = aligned.groupby("split").agg(
        transcripts=("length", "size"), positions=("length", "sum")
    )
    meta = {
        "version": CACHE_VERSION,
        "conditions": conditions,
        "heldout_default": list(heldout),
        "train_conditions_default": train_conditions,
        "handoff_dir": str(handoff_dir),
        "base_cache": str(base_cache),
        "forbidden_chroms": ["chr8", "chr9"],
        "psite_minus_shift": 0,
        "rna_reference_depth": RNA_REFERENCE_DEPTH,
        "rna_depth_scales": {c: plans[c]["rna_scale"] for c in conditions},
        "condition_metadata": {
            c: {
                k: plans[c][k]
                for k in (
                    "set",
                    "study_id",
                    "cell_line",
                    "tis_drug",
                    "chase_group",
                    "calls_level_exact",
                )
            }
            for c in conditions
        },
        "splits": {s: {k: int(v) for k, v in r.items()} for s, r in split_counts.iterrows()},
        "shards": shard_sizes(aligned),
        "sites": int(len(sites_df)),
        "val_truth_rows": int(len(val_truth)),
        "val_differential_rows": int(len(diff_df)),
        "pca": base_cfg.get("pca"),
        "checkpoint": base_cfg.get("checkpoint"),
        "arm": base_cfg.get("arm"),
        "head": base_cfg.get("head"),
        "seconds": {"build_handoff": time.time() - t0},
    }
    _write_json(out_cache / CONFIG, meta)
    state = compute_trans_state(out_cache, train_conditions)
    print(
        f"handoff cache ready at {out_cache}: {len(aligned)} transcripts, "
        f"{len(conditions)} conditions ({len(train_conditions)} train, {len(heldout)} heldout), "
        f"state dim={state['combined'].shape[1]}, {time.time() - t0:.1f}s",
        flush=True,
    )
    return out_cache


def build_parser() -> argparse.ArgumentParser:
    """CLI parser."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--handoff-dir",
        type=Path,
        default=os.environ.get("TISIAGO_HANDOFF_DIR"),
        required=os.environ.get("TISIAGO_HANDOFF_DIR") is None,
    )
    ap.add_argument("--base-cache", type=Path, required=True)
    ap.add_argument("--out-cache", type=Path, required=True)
    ap.add_argument("--heldout", nargs="+", default=list(DEFAULT_HELDOUT_CONDITIONS))
    ap.add_argument("--workers", type=int, default=8)
    return ap


def main() -> None:
    """CLI entry point."""
    args = build_parser().parse_args()
    build_handoff_txcache(
        args.handoff_dir,
        args.base_cache,
        args.out_cache,
        heldout=args.heldout,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
