"""Unit tests for ``tisiago.tracks.handoff`` ingestion, alignment, and leak-free trans-state."""

import json

import numpy as np
import pandas as pd
import pytest

from tisiago.tracks.handoff import (
    align_v50_index,
    compute_trans_state,
    condition_track_plan,
    verify_handoff_psites,
)


def test_verify_handoff_psites_rejects_nonzero_offset(tmp_path):
    good = pd.DataFrame(
        {
            "condition": ["HeLa", "K562"],
            "plus_offset": [0, 0],
            "minus_offset": [0, 0],
            "minus_genomic_shift": [0, 0],
            "ok": [True, True],
        }
    )
    good.to_csv(tmp_path / "psite_check.tsv", sep="\t", index=False)
    out = verify_handoff_psites(tmp_path)
    assert len(out) == 2

    bad = good.copy()
    bad.loc[1, "minus_genomic_shift"] = 1
    bad.to_csv(tmp_path / "psite_check.tsv", sep="\t", index=False)
    with pytest.raises(ValueError, match="minus_genomic_shift"):
        verify_handoff_psites(tmp_path)


def test_condition_track_plan_flips_reverse_rna_and_excludes_train_only(tmp_path):
    pd.DataFrame(
        {
            "condition": ["HeLa", "Huh7_SRP530258", "iPSC_GSE131650"],
            "set": ["inhouse", "public_truth", "public_train_only"],
            "study_id": ["inhouse", "SRP530258", "GSE131650"],
            "cell_line": ["HeLa", "Huh7", "iPSC"],
            "tis_drug": ["Harr", "LTM", "Harr"],
            "chase_group": ["no_chx", "chx_chase", "chx_chase"],
            "calls_level_exact": [True, True, False],
        }
    ).to_csv(tmp_path / "conditions.tsv", sep="\t", index=False)

    manifest_rows = [
        ("HeLa", "TIS", "1", "h_t1+.bw", "h_t1-.bw", 1000),
        ("HeLa", "TIS", "2", "h_t2+.bw", "h_t2-.bw", 1000),
        ("HeLa", "TIS", "pooled", "h_tp+.bw", "h_tp-.bw", 2000),
        ("HeLa", "CHX", "1", "h_c1+.bw", "h_c1-.bw", 1000),
        ("HeLa", "CHX", "2", "h_c2+.bw", "h_c2-.bw", 1000),
        ("HeLa", "CHX", "pooled", "h_cp+.bw", "h_cp-.bw", 2000),
        ("HeLa", "RNA", "1", "h_r1+.bw", "h_r1-.bw", 25_000_000),
        ("Huh7_SRP530258", "TIS", "1", "u_t1+.bw", "u_t1-.bw", 1000),
        ("Huh7_SRP530258", "TIS", "2", "u_t2+.bw", "u_t2-.bw", 1000),
        ("Huh7_SRP530258", "CHX", "1", "u_c1+.bw", "u_c1-.bw", 1000),
        ("Huh7_SRP530258", "CHX", "2", "u_c2+.bw", "u_c2-.bw", 1000),
        ("Huh7_SRP530258", "RNA", "1", "u_r1+.bw", "u_r1-.bw", 50_000_000),
        ("iPSC_GSE131650", "RNA", "1", "", "", ""),
    ]
    pd.DataFrame(
        manifest_rows,
        columns=["condition", "kind", "replicate", "plus_bw", "minus_bw", "total_psites"],
    ).to_csv(tmp_path / "manifest.tsv", sep="\t", index=False)

    pd.DataFrame(
        {
            "condition": ["HeLa", "Huh7_SRP530258", "iPSC_GSE131650"],
            "rna_library_id": ["HeLa_RNA_1", "Huh7_SRP530258_RNA_1", "iPSC_GSE131650_RNA_1"],
            "rna_bam_present": [True, True, False],
            "rna_source": ["same_lysate_input", "matched_rnaseq", "none"],
            "rna_lysate": ["TIS", "", ""],
            "strand_label": ["forward", "reverse", ""],
            "rna_plus_bw": ["h_r1+.bw", "u_r1+.bw", ""],
            "rna_minus_bw": ["h_r1-.bw", "u_r1-.bw", ""],
        }
    ).to_csv(tmp_path / "rna_pairing.tsv", sep="\t", index=False)
    # Match library_id in manifest
    mf = pd.read_csv(tmp_path / "manifest.tsv", sep="\t")
    mf["library_id"] = [f"{r.condition}_{r.kind}_{r.replicate}" for r in mf.itertuples()]
    mf.to_csv(tmp_path / "manifest.tsv", sep="\t", index=False)

    plans = condition_track_plan(tmp_path)
    assert list(plans) == ["HeLa", "Huh7_SRP530258"]
    assert plans["HeLa"]["rna"][0]["strand_flip"] is False
    assert plans["HeLa"]["rna_scale"] == pytest.approx(2.0)
    assert plans["Huh7_SRP530258"]["rna"][0]["strand_flip"] is True
    assert len(plans["Huh7_SRP530258"]["tis"]["pooled"]) == 2


def test_align_v50_index_slices_matching_transcripts_and_blocks_sealed(tmp_path):
    ann = pd.DataFrame(
        {
            "transcript_id": ["ENST0001.2", "ENST0002.1"],
            "gene_id": ["ENSG1", "ENSG2"],
            "gene_name": ["EIF1", "ATF4"],
            "chrom": ["chr1", "chr1"],
            "strand": ["+", "+"],
            "cds_start": [120, 520],
            "cds_end": [180, 590],
            "exon_starts": ["100", "500"],
            "exon_ends": ["200", "620"],
        }
    )
    ann_path = tmp_path / "v50.parquet"
    ann.to_parquet(ann_path, index=False)

    base = pd.DataFrame(
        {
            "transcript_id": ["ENST0001.1", "ENST0002.1"],
            "gene_id": ["ENSG1", "ENSG2"],
            "gene_name": ["EIF1", "ATF4"],
            "chrom": ["chr1", "chr1"],
            "strand": ["+", "+"],
            "split": ["train", "train"],
            "start": [100, 500],
            "end": [200, 600],
            "length": [100, 100],
            "cds_start": [20, 20],
            "cds_end": [80, 90],
            "exons": [[[100, 200]], [[500, 600]]],  # second differs from v50 (600 vs 620)
            "cds": [[[120, 180]], [[520, 590]]],
            "junctions": [[], []],
            "shard": ["train_chr1", "train_chr1"],
            "offset": [0, 100],
        }
    )
    aligned, masks = align_v50_index(base, ann_path)
    assert list(aligned["transcript_id"]) == ["ENST0001.2"]
    assert masks["train_chr1"].sum() == 100
    assert masks["train_chr1"][:100].all() and not masks["train_chr1"][100:].any()

    leaked = base.copy()
    leaked["chrom"] = "chr8"
    with pytest.raises(ValueError, match="chr8"):
        align_v50_index(leaked, ann_path)


def test_compute_trans_state_standardises_strictly_on_train_conditions(tmp_path):
    conditions = ["HeLa", "U2OS", "RPE1_Async", "K562"]
    (tmp_path / "cache.json").write_text(json.dumps({"conditions": conditions}))
    idx = pd.DataFrame(
        {
            "transcript_id": ["T1", "T2", "T3"],
            "gene_name": ["EIF1", "ATF4", "VALGENE"],
            "chrom": ["chr1", "chr2", "chr7"],
            "split": ["train", "train", "val"],
            "shard": ["train_chr1", "train_chr1", "val_chr7"],
            "offset": [0, 100, 0],
            "length": [100, 100, 100],
        }
    )
    idx.to_parquet(tmp_path / "index.parquet", index=False)

    for shard, rna_vals in (
        ("train_chr1", np.array([1.0, 2.0, 3.0, 50.0], dtype=np.float32)),
        ("val_chr7", np.array([999.0, 999.0, 999.0, 999.0], dtype=np.float32)),
    ):
        d = tmp_path / "shards" / shard
        d.mkdir(parents=True)
        arr = np.zeros((4, 200 if shard == "train_chr1" else 100, 2), dtype=np.float32)
        for k, v in enumerate(rna_vals):
            arr[k, :, 0] = v
        np.save(d / "rna.npy", arr)

    state = compute_trans_state(
        tmp_path,
        train_conditions=["HeLa", "U2OS", "RPE1_Async"],
        regulator_genes=("EIF1", "ATF4"),
        n_pca=2,
    )
    # Train conditions (0, 1, 2) must have ~0 mean despite extreme K562 (index 3)
    assert np.allclose(state["regulators"][:3].mean(axis=0), 0.0, atol=1e-5)
    assert (state["regulators"][3] > 2.0).all()
