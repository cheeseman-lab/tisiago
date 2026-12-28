"""Unit tests for fastloop primitives, release_ingest, swissisoform_export, and tisatlas-bench."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tisiago.calling.swissisoform_export import (
    SWISSISOFORM_COLUMNS,
    classify_tis_type,
    export_synthetic_swissisoform_starts,
    translate_orf,
)
from tisiago.tracks import fastloop
from tisiago.tracks.release_ingest import discover_release_conditions


def test_promoted_fastloop_primitives_neutral_silence() -> None:
    """cond_dipole + position_wald + phase_conv run cleanly with neutral silence."""
    jax = pytest.importorskip("jax")

    cfg = fastloop.resolve_config(
        {
            "inputs": ["embedding", "rna", "onehot", "position_wald"],
            "model": {
                "trunk": {
                    "kind": "phase_conv",
                    "hidden": 32,
                    "channels": 16,
                    "dilations": [3, 6],
                },
                "chx_trunk": {
                    "kind": "phase_conv",
                    "hidden": 32,
                    "channels": 16,
                    "dilations": [3],
                },
                "conditioning": {
                    "kind": "cond_dipole",
                    "source": "regulators",
                    "where": "both",
                    "rank": 4,
                    "tis_only": True,
                },
                "tis": {"kind": "factorised", "block": 32},
                "chx": {"kind": "factorised", "block": 32},
            },
        }
    )
    model = fastloop.make_model(cfg, {"emb_dim": 8})
    seq_len = 64
    batch = {
        "emb": np.zeros((2, seq_len, 8), dtype=np.float32),
        "rna": np.ones((2, seq_len, 2), dtype=np.float32),
        "seq": np.zeros((2, seq_len), dtype=np.int8),
        "valid": np.ones((2, seq_len), dtype=bool),
        "pos": np.broadcast_to(np.arange(seq_len, dtype=np.int32)[None, :], (2, seq_len)).copy(),
        "length": np.array([seq_len, seq_len], dtype=np.int32),
        "strand": np.array([0, 1], dtype=np.int32),
        "rna_tx": np.array([[64.0, 64.0], [64.0, 64.0]], dtype=np.float32),
        "state_reg": np.zeros((2, 6), dtype=np.float32),
        "state_all": np.zeros((2, 6), dtype=np.float32),
    }
    params = model.init(jax.random.PRNGKey(0), batch)
    out, _ = model.apply(params, batch)
    assert out.shape == (2, seq_len, 2)
    assert np.all(np.isfinite(np.asarray(out)))


def test_swissisoform_export_schema_and_classification(tmp_path: Path) -> None:
    """Synthetic exporter emits exact 41-column swissisoform_starts.parquet with extensions."""
    # 5'UTR with in-frame CTG extension at pos=6 (+3 aa) before annotated ATG at 15, stop TAA at 36
    seq = "AAAAAA" + "CTGGCCAAA" + "ATGGCCAAACCCGGGTTTTAA" + "AAA"
    code_map = {"A": 0, "C": 1, "G": 2, "T": 3}
    codes = np.array([code_map[c] for c in seq], dtype=np.int8)
    assert classify_tis_type(seq, 6, 15, 36) == ("5'UTR:Extended", "Extended")
    assert classify_tis_type(seq, 15, 15, 36) == ("Annotated", "Annotated")
    stop, _, aa = translate_orf(seq, 6)
    assert stop == 36
    assert aa.startswith("MAK")

    idx = pd.DataFrame(
        [
            {
                "transcript_id": "ENST000001.1",
                "gene_id": "ENSG000001.1",
                "gene_name": "TEST1",
                "chrom": "chr7",
                "strand": "+",
                "exons": [[1000, 1000 + len(seq)]],
                "length": len(seq),
                "cds_start": 15,
                "cds_end": 36,
            }
        ]
    )
    pred = np.zeros((len(seq), 2), dtype=np.float32)
    pred[6, 0] = 20.0
    pred[15, 0] = 80.0
    pred[6:36:3, 1] = 10.0

    out_pq = tmp_path / "synthetic_neuron_starts.parquet"
    df = export_synthetic_swissisoform_starts(
        idx,
        {"ENST000001.1": codes},
        {"ENST000001.1": pred},
        line_name="synthetic_neuron_KCl6h",
        min_share=0.05,
        min_local_enrich=2.0,
        out_path=out_pq,
    )
    assert tuple(df.columns) == SWISSISOFORM_COLUMNS
    assert out_pq.exists()
    assert set(df["TisType"]) == {"5'UTR:Extended", "Annotated"}
    ext = df[df["TisType"] == "5'UTR:Extended"].iloc[0]
    assert ext["StartCodon"] == "CTG"
    assert bool(ext["Imputed"])
    assert int(ext["tisatlas_frame_units"]) == 1


def test_discover_release_conditions_and_bench_import(tmp_path: Path) -> None:
    """Release discovery finds complete bigWig bundles and tisatlas-bench script imports cleanly."""
    rel = tmp_path / "release"
    rel.mkdir()
    for run in ("TIS1", "CHX1", "RNA1"):
        tdir = tmp_path / "STUDY1" / run / "tracks"
        tdir.mkdir(parents=True)
        (tdir / f"{run}.plus.bw").write_bytes(b"")
        (tdir / f"{run}.minus.bw").write_bytes(b"")
    pd.DataFrame(
        [
            {
                "study_id": "STUDY1",
                "condition": "LineA_ctrl",
                "cell_line": "LineA",
                "condition_tier": "tier1",
                "tis_samples": "TIS1",
                "chx_samples": "CHX1",
                "rna_runs": "RNA1",
                "rna_strandedness": "reverse",
                "tis_bw_ready": True,
                "chx_bw_ready": True,
                "rna_bw_ready": True,
            },
            {
                "study_id": "STUDY1",
                "condition": "LineA_nochx",
                "cell_line": "LineA",
                "condition_tier": "tier1",
                "tis_samples": "TIS1",
                "chx_samples": "",
                "rna_runs": "RNA1",
                "rna_strandedness": "forward",
                "tis_bw_ready": True,
                "chx_bw_ready": False,
                "rna_bw_ready": True,
            },
        ]
    ).to_csv(rel / "units_metadata.tsv", sep="\t", index=False)

    found = discover_release_conditions(tmp_path)
    assert list(found["condition"]) == ["LineA_ctrl"]
    assert list(found["rna_strandedness"]) == ["reverse"]

    found_all = discover_release_conditions(tmp_path, require_chx=False)
    assert list(found_all["condition"]) == ["LineA_ctrl", "LineA_nochx"]
    assert list(found_all["rna_strandedness"]) == ["reverse", "forward"]

    bench_path = (
        Path(__file__).resolve().parents[1]
        / "benchmarks"
        / "tisatlas_bench"
        / "evaluate_external.py"
    )
    spec = importlib.util.spec_from_file_location("tisatlas_bench_eval", bench_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert callable(mod.score_external_npz)
