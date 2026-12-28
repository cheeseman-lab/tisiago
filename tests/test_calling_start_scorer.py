"""Tests for the 1-bp start scorer, Koo-style ISM panel, and differentiable fastloop extensions."""

import json

import numpy as np
import pandas as pd
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("haiku")
pytest.importorskip("optax")

from tisiago.calling.start_scorer import (  # noqa: E402
    build_split_candidates,
    evaluate_start_calling,
    run_ism_panel,
    score_candidates_from_tracks,
)
from tisiago.tracks import fastloop  # noqa: E402
from tisiago.tracks.txcache import TxCache  # noqa: E402


def _synthetic_cache_with_state(tmp_path):
    rng = np.random.default_rng(7)
    conditions = ("HeLa", "U2OS", "RPE1_Async", "RPE1_Que", "K562")
    root = tmp_path / "cache"
    # Build a synthetic mRNA with a uATG -> stop in 5'UTR and an annotated CDS ATG -> stop
    # 0..19 leader, uATG at 24..26, in-frame TAA at 42..44, CDS ATG at 90..92, CDS TAA at 177..179,
    # plus ~20 silent near-cognate CTG decoys in 5'UTR and 3'UTR like real human mRNAs
    base_seq = list("ACACTGCAAACTGCAAACAA" * 16)  # 320 nt, ~32 CTG decoys, no accidental stops
    for p, motif in ((18, "GCCACCATGG"), (42, "TAA"), (96, "GCCACCATGG"), (189, "TAA")):
        for i, ch in enumerate(motif):
            base_seq[p + i] = ch
    code_map = {"A": 0, "C": 1, "G": 2, "T": 3}
    seq_codes = np.array([code_map[ch] for ch in base_seq], dtype=np.int8)
    length = len(seq_codes)

    rows = []
    for split, chrom, tid in (("train", "chr1", "TX_TR"), ("val", "chr7", "TX_VAL")):
        shard = f"{split}_{chrom}"
        d = root / "shards" / shard
        d.mkdir(parents=True)
        np.save(d / "emb.npy", rng.normal(size=(length, 12)).astype(np.float16))
        np.save(d / "seq.npy", seq_codes)
        rna = np.ones((len(conditions), length, 2), dtype=np.float32) * 2.0
        tis = np.full((len(conditions), length, 3), 0.05, dtype=np.float32)
        chx = np.full((len(conditions), length, 3), 0.1, dtype=np.float32)
        # Put sharp 1-bp TIS spikes at uATG (24) and CDS ATG (90), plus 3-nt periodic CHX
        for k in range(len(conditions)):
            u_share = 6.0 if k % 2 == 0 else 1.5
            c_share = 3.0 if k % 2 == 0 else 8.0
            tis[k, 24, :] = [u_share, u_share, 2 * u_share]
            tis[k, 102, :] = [c_share, c_share, 2 * c_share]
            chx[k, 24:45:3, :] = [u_share, u_share, 2 * u_share]
            chx[k, 102:192:3, :] = [c_share, c_share, 2 * c_share]
        np.save(d / "rna.npy", rna)
        np.save(d / "tis.npy", tis)
        np.save(d / "chx.npy", chx)
        rows.append(
            {
                "transcript_id": tid,
                "gene_id": f"G_{tid}",
                "gene_name": f"GENE_{tid}",
                "chrom": chrom,
                "strand": "+",
                "split": split,
                "start": 1000,
                "end": 1000 + length,
                "length": length,
                "cds_start": 102,
                "cds_end": 192,
                "exons": [[1000, 1000 + length]],
                "cds": [[1102, 1192]],
                "junctions": [],
                **{f"expressed_{c}": True for c in conditions},
                "shard": shard,
                "offset": 0,
            }
        )

    pd.DataFrame(rows).to_parquet(root / "index.parquet", index=False)
    (root / "cache.json").write_text(json.dumps({"conditions": list(conditions)}))
    np.savez(
        root / "state.npz",
        regulators=rng.normal(size=(len(conditions), 6)).astype(np.float32),
        pca=rng.normal(size=(len(conditions), 2)).astype(np.float32),
        combined=rng.normal(size=(len(conditions), 8)).astype(np.float32),
    )

    truth_rows = []
    for cond in conditions:
        for tx_p, reg in ((24, "utr5"), (102, "annotated")):
            truth_rows.append(
                {
                    "condition": cond,
                    "line": cond.split("_")[0],
                    "transcript_id": "TX_VAL",
                    "gene": "GENE_TX_VAL",
                    "chrom": "chr7",
                    "strand": "+",
                    "gpos": 1000 + tx_p,
                    "tx_pos": tx_p,
                    "codon": "ATG",
                    "codon_class": "AUG",
                    "region": reg,
                    "pause": pd.NA,
                    "rep1": True,
                    "rep2": True,
                    "reproducible": True,
                    "split": "val",
                }
            )
    truth = pd.DataFrame(truth_rows)
    diff = pd.DataFrame(
        {
            "condition_a": ["RPE1_Async", "RPE1_Async"],
            "condition_b": ["RPE1_Que", "RPE1_Que"],
            "chrom": ["chr7", "chr7"],
            "strand": ["+", "+"],
            "gpos": [1024, 1102],
            "delta": [0.5, -0.5],
            "direction": [1, -1],
            "axis": ["rpe1_state", "rpe1_state"],
        }
    )
    return TxCache(root), truth, diff


def test_1bp_track_scorer_detects_starts_and_null_holds(tmp_path):
    cache, truth, diff = _synthetic_cache_with_state(tmp_path)
    cands = build_split_candidates(cache, truth, cache.conditions, split="val")
    assert cands["is_truth"].sum() == 10

    # Perfect 1-bp tracks (from cache pooled targets)
    row = cache.rows("val").iloc[0]
    tis = np.asarray(cache.array(row.shard, "tis")[:, :, 2])
    chx = np.asarray(cache.array(row.shard, "chx")[:, :, 2])
    preds = {row.transcript_id: np.stack([tis, chx], axis=-1)}

    train_conds = ("HeLa", "U2OS", "RPE1_Async", "RPE1_Que")
    scored, info = score_candidates_from_tracks(cache, cands, preds, train_conds)
    assert set(info["weights"]) == {
        "tis_spike_0",
        "tis_local_enrich",
        "tis_sharp_ratio",
        "chx_inframe_step",
        "chx_periodicity_margin",
    }
    metrics = evaluate_start_calling(scored, truth, heldout=("K562",), differential=diff)
    assert metrics["ood_noncanonical_auprc"] > 0.95
    assert metrics["ood_m1_recall_k2"] == 1.0
    assert metrics["m2_rpe1_accuracy"] == 1.0

    # Shuffled null sits near prevalence
    null_vals = []
    for s in range(20):
        sc_null, _ = score_candidates_from_tracks(
            cache, cands, preds, train_conds, shuffle_seed=100 + s
        )
        m_null = evaluate_start_calling(sc_null, truth, heldout=("K562",))
        null_vals.append(m_null["ood_noncanonical_auprc"])
    assert abs(float(np.mean(null_vals)) - metrics["ood_noncanonical_chance"]) < 0.15


@pytest.mark.parametrize(
    ("trunk_kind", "cond_cfg"),
    [
        ("phase_conv", {"kind": "film", "source": "regulators", "where": "trunk"}),
        ("gated_scan", {"kind": "cond_lora", "source": "combined", "where": "both", "rank": 4}),
    ],
)
def test_new_differentiable_trunks_conditioning_and_ism(tmp_path, trunk_kind, cond_cfg):
    cache, _, _ = _synthetic_cache_with_state(tmp_path)
    raw = {
        "cache": str(cache.path),
        "heldout": ["K562"],
        "data": {"crop": 128, "batch": 4, "preload": False},
        "inputs": ["embedding", "rna", "onehot"],
        "model": {
            "trunk": {"kind": trunk_kind, "hidden": 32, "layers": 2},
            "chx_trunk": {"kind": "phase_conv", "hidden": 32, "channels": 16, "dilations": [3, 6]},
            "conditioning": cond_cfg,
            "tis": {"kind": "factorised", "block": 64},
            "chx": {"kind": "factorised", "block": 64},
            "tis_sharpen": {"width": 7, "init": 0.0},
            "chx_flux": {
                "mode": "replace",
                "stop_codons": "learned",
                "learned_hazard": True,
                "frame_kernel": 3,
                "stop_onehot": {"channels": 16, "width": 9, "layers": 2, "init_scale": 0.1},
                "dwell_codon": {"channels": 16},
            },
        },
        "losses": [
            {"kind": "poisson", "scope": "sample", "weight": 1.0},
            {"kind": "multinomial", "scope": "local", "block": 32, "weight": 50.0},
        ],
        "train": {"steps": 3, "lr": 1e-3, "warmup": 1, "log_every": 3},
        "eval": {"min_bucket": 256, "max_length": 256},
    }
    cfg = fastloop.resolve_config(raw)
    model, params, hist, _ = fastloop.train(cfg, cache, log=lambda *_: None)
    assert np.isfinite(hist[-1]["loss"])

    # Verify non-zero step-1 gradient flows into learned stop-codon sequence conv (no fixed stops!)
    batch = fastloop._device_batch(fastloop.Sampler(cache, cfg).batch())

    def _loss_fn(p):
        pred, aux = model.apply(p, batch)
        return fastloop.total_loss(pred, batch, aux, cfg["losses"])[0]

    grads = jax.grad(_loss_fn)(params)
    codon_grad_norm = float(np.linalg.norm(np.asarray(grads["chx_flux_codon"]["w"])))
    assert codon_grad_norm > 0.0

    # Run ISM panel end-to-end on the pure differentiable model
    apply_fn = jax.jit(lambda b: model.apply(params, b)[0])
    ism = run_ism_panel(apply_fn, cache, condition="K562", n_sites=2, crop_size=256)
    assert set(ism) == {"ism_kozak_pass", "ism_uaug_pass", "ism_stop_pass", "ism_causal_pass_rate"}
    assert all(0.0 <= v <= 1.0 for v in ism.values())
