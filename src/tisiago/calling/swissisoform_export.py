"""Export synthetic 1-bp ``tisiago`` starts in ``swissisoform_starts.parquet`` schema.

Bridges the ``tisiago`` cell-state GLM predicting 1-bp TIS + CHX tracks for any unmeasured human
cell type or primary tissue directly into ``swissisoform`` protein isoform modeling and clinical
variant evaluation with zero intermediate conversion steps.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd

from tisiago.tracks.txcache import unit_of
from tisiago.truth.schema import BASE_CHARS, START_CODONS, STOP_CODONS

NEAR_COGNATE_CODONS = START_CODONS
CODE_TO_BASE = BASE_CHARS

CODON_TABLE = {
    "TTT": "F",
    "TTC": "F",
    "TTA": "L",
    "TTG": "L",
    "TCT": "S",
    "TCC": "S",
    "TCA": "S",
    "TCG": "S",
    "TAT": "Y",
    "TAC": "Y",
    "TAA": "*",
    "TAG": "*",
    "TGT": "C",
    "TGC": "C",
    "TGA": "*",
    "TGG": "W",
    "CTT": "L",
    "CTC": "L",
    "CTA": "L",
    "CTG": "L",
    "CCT": "P",
    "CCC": "P",
    "CCA": "P",
    "CCG": "P",
    "CAT": "H",
    "CAC": "H",
    "CAA": "Q",
    "CAG": "Q",
    "CGT": "R",
    "CGC": "R",
    "CGA": "R",
    "CGG": "R",
    "ATT": "I",
    "ATC": "I",
    "ATA": "I",
    "ATG": "M",
    "ACT": "T",
    "ACC": "T",
    "ACA": "T",
    "ACG": "T",
    "AAT": "N",
    "AAC": "N",
    "AAA": "K",
    "AAG": "K",
    "AGT": "S",
    "AGC": "S",
    "AGA": "R",
    "AGG": "R",
    "GTT": "V",
    "GTC": "V",
    "GTA": "V",
    "GTG": "V",
    "GCT": "A",
    "GCC": "A",
    "GCA": "A",
    "GCG": "A",
    "GAT": "D",
    "GAC": "D",
    "GAA": "E",
    "GAG": "E",
    "GGT": "G",
    "GGC": "G",
    "GGA": "G",
    "GGG": "G",
}

SWISSISOFORM_COLUMNS = (
    "line",
    "Gid",
    "Tid",
    "Symbol",
    "GenomePos",
    "StartCodon",
    "Start",
    "Stop",
    "TisType",
    "RecatTISType",
    "TISCounts",
    "TISPvalue",
    "RiboPvalue",
    "FisherQvalue",
    "AALen",
    "Seq",
    "AASeq",
    "Chromosome",
    "Strand",
    "Locus",
    "MANE_Select",
    "transcript_support_level",
    "gene_type",
    "transcript_type",
    "Imputed",
    "SiteKey",
    "InitSite",
    "tisatlas_site_id",
    "tisatlas_view",
    "tisatlas_k_units",
    "tisatlas_frame_units",
    "tisatlas_A1",
    "tisatlas_A2",
    "tisatlas_family_calibrated",
    "tisatlas_family_fdr_est",
    "tisatlas_max_use_ratio",
    "tisatlas_units_detected",
    "tisatlas_n_units_with_tie",
    "tisatlas_median_tie",
    "tisatlas_max_tie",
    "tisatlas_median_tie_anchored",
)


def translate_orf(seq: str, start: int) -> tuple[int, str, str]:
    """Find the first in-frame stop codon from ``start`` and translate (initial residue = ``M``)."""
    n = len(seq)
    stop = n
    aa = []
    for pos in range(start, n - 2, 3):
        cod = seq[pos : pos + 3]
        if pos > start and cod in STOP_CODONS:
            stop = pos + 3
            break
        if pos == start:
            aa.append("M")
        else:
            aa.append(CODON_TABLE.get(cod, "X"))
    return stop, seq[start:stop], "".join(aa)


def classify_tis_type(seq: str, pos: int, cds_start: int, cds_end: int) -> tuple[str, str]:
    """Map transcript start coordinate ``pos`` to ``(TisType, RecatTISType)`` conventions."""
    if pos == cds_start:
        return "Annotated", "Annotated"
    if pos < cds_start:
        if (cds_start - pos) % 3 == 0:
            has_stop = any(seq[p : p + 3] in STOP_CODONS for p in range(pos + 3, cds_start, 3))
            if not has_stop:
                return "5'UTR:Extended", "Extended"
        return "5'UTR", "5'UTR"
    if cds_start < pos < cds_end:
        if (pos - cds_start) % 3 == 0:
            return "CDS:Truncated", "Truncated"
        return "CDS:Internal", "Internal"
    return "3'UTR", "Other"


def export_synthetic_swissisoform_starts(
    index_rows: pd.DataFrame,
    seq_by_tid: Mapping[str, np.ndarray],
    preds_by_tid: Mapping[str, np.ndarray],
    *,
    line_name: str,
    min_share: float = 0.03,
    min_local_enrich: float = 3.0,
    min_aa_len: int = 5,
    exclude_drug_pause_codons: bool = True,
    out_path: str | Path | None = None,
) -> pd.DataFrame:
    """Convert 1-bp ``(L, 2)`` ``[TIS, CHX]`` predictions into ``swissisoform_starts.parquet``."""
    allowed_codons = (
        NEAR_COGNATE_CODONS - {"AAG", "AGG"} if exclude_drug_pause_codons else NEAR_COGNATE_CODONS
    )
    records = []
    site_id = 1
    for row in index_rows.itertuples():
        tid = str(row.transcript_id)
        if tid not in preds_by_tid or tid not in seq_by_tid:
            continue
        arr = np.asarray(preds_by_tid[tid], dtype=np.float32)
        tis = np.maximum(arr[:, 0], 0.0)
        chx = np.maximum(arr[:, 1], 0.0)
        tot_tis = float(tis.sum())
        if tot_tis <= 1e-4:
            continue
        seq_codes = np.clip(np.asarray(seq_by_tid[tid], dtype=np.int8), 0, 4)
        seq_str = "".join(CODE_TO_BASE[seq_codes])
        L = len(seq_str)
        cds_s, cds_e = int(row.cds_start), int(row.cds_end)
        if hasattr(row, "cds"):
            gpos_arr = unit_of(row).positions
        else:
            parts = [np.arange(int(s), int(e), dtype=np.int64) for s, e in row.exons]
            gpos_arr = np.concatenate(parts) if parts else np.zeros(0, dtype=np.int64)
            if str(row.strand) == "-":
                gpos_arr = gpos_arr[::-1]
        chrom = str(row.chrom)
        strand = str(row.strand)
        gene_id = str(getattr(row, "gene_id", row.gene_name))
        symbol = str(row.gene_name)

        shares = tis / tot_tis
        cand_pos = np.flatnonzero(shares >= min_share)
        for p in cand_pos.tolist():
            if p + 3 > L:
                continue
            codon = seq_str[p : p + 3]
            if codon not in allowed_codons:
                continue
            lo_w, hi_w = max(0, p - 15), min(L, p + 16)
            enrich = float(tis[p]) / max(float(tis[lo_w:hi_w].mean()), 1e-6)
            if p != cds_s and enrich < min_local_enrich:
                continue
            stop, nt_seq, aa_seq = translate_orf(seq_str, p)
            if len(aa_seq) < min_aa_len:
                continue
            tis_type, recat = classify_tis_type(seq_str, p, cds_s, cds_e)
            g_start = int(gpos_arr[p])
            g_stop = int(gpos_arr[min(stop - 1, L - 1)])
            g_lo, g_hi = min(g_start, g_stop), max(g_start, g_stop)

            # Downstream 3-nt CHX periodicity check
            chx_win = chx[p : min(L, p + 90)]
            chx_frame = float(chx_win[0::3].sum() / max(float(chx_win.sum()), 1e-6))

            records.append(
                {
                    "line": line_name,
                    "Gid": gene_id,
                    "Tid": tid,
                    "Symbol": symbol,
                    "GenomePos": f"{chrom}:{g_lo}-{g_hi}:{strand}",
                    "StartCodon": codon,
                    "Start": int(p),
                    "Stop": int(stop),
                    "TisType": tis_type,
                    "RecatTISType": recat,
                    "TISCounts": int(round(float(tis[p]))),
                    "TISPvalue": float(np.exp(-min(enrich, 30.0))),
                    "RiboPvalue": float(max(0.0, 1.0 - chx_frame)),
                    "FisherQvalue": float(np.exp(-min(enrich, 30.0))),
                    "AALen": int(len(aa_seq)),
                    "Seq": nt_seq,
                    "AASeq": aa_seq,
                    "Chromosome": chrom,
                    "Strand": strand,
                    "Locus": g_start,
                    "MANE_Select": True,
                    "transcript_support_level": "1",
                    "gene_type": "protein_coding",
                    "transcript_type": "protein_coding",
                    "Imputed": True,
                    "SiteKey": f"{chrom}:{g_start}:{strand}",
                    "InitSite": f"{chrom}:{g_start}:{strand}:{codon}",
                    "tisatlas_site_id": site_id,
                    "tisatlas_view": (
                        "synthetic_confident" if shares[p] >= 0.05 else "synthetic_candidate"
                    ),
                    "tisatlas_k_units": 1,
                    "tisatlas_frame_units": 1 if chx_frame >= 0.50 else 0,
                    "tisatlas_A1": "synthetic_glm",
                    "tisatlas_A2": "synthetic_glm",
                    "tisatlas_family_calibrated": False,
                    "tisatlas_family_fdr_est": float("nan"),
                    "tisatlas_max_use_ratio": float(shares[p]),
                    "tisatlas_units_detected": 1,
                    "tisatlas_n_units_with_tie": 1,
                    "tisatlas_median_tie": float(tis[p]),
                    "tisatlas_max_tie": float(tis[p]),
                    "tisatlas_median_tie_anchored": float(shares[p]),
                }
            )
            site_id += 1

    df = pd.DataFrame(records, columns=list(SWISSISOFORM_COLUMNS))
    if out_path is not None:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(out_p, index=False)
    return df
