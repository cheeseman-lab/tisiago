"""Standardized CLI scorer for evaluating external TIS models on ``tisatlas-bench``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from tisiago.calling.start_scorer import (
    build_split_candidates,
    evaluate_start_calling,
    score_candidates_from_tracks,
)
from tisiago.tracks.handoff import DEFAULT_HELDOUT_CONDITIONS, DIFF_VAL_FILE, TRUTH_VAL_FILE
from tisiago.tracks.txcache import TxCache


def score_external_npz(
    preds_npz: Path,
    cache_dir: Path,
    *,
    split: str = "val",
    heldout: tuple[str, ...] = DEFAULT_HELDOUT_CONDITIONS,
) -> dict[str, float]:
    """Score either static ``(L,)`` or condition-specific ``(C, L, 2)`` predictions on ``split``."""
    cache = TxCache(cache_dir)
    truth_name = TRUTH_VAL_FILE if split == "val" else "truth_test.parquet"
    diff_name = DIFF_VAL_FILE if split == "val" else "differential_test.parquet"
    truth = pd.read_parquet(cache_dir / truth_name)
    diff = pd.read_parquet(cache_dir / diff_name)
    cands = build_split_candidates(cache, truth, cache.conditions, split=split)

    with np.load(preds_npz) as d:
        preds = {k: np.asarray(d[k], dtype=np.float32) for k in d.files}
    if not preds:
        raise ValueError(f"{preds_npz}: empty prediction archive")
    sample = next(iter(preds.values()))

    if sample.ndim == 3:
        train_conds = [c for c in cache.conditions if c not in set(heldout)]
        scored, _ = score_candidates_from_tracks(cache, cands, preds, train_conds)
    elif sample.ndim == 1:
        scores = np.zeros(len(cands), dtype=np.float64)
        for tid, idx in cands.groupby("transcript_id", sort=False).indices.items():
            arr = preds.get(str(tid))
            if arr is not None:
                tx_pos = cands["tx_pos"].to_numpy(np.int64)[idx]
                scores[idx] = arr[np.clip(tx_pos, 0, len(arr) - 1)]
        scored = cands.copy()
        scored["eval_label"] = cands["is_truth"].to_numpy(bool)
        scored["score"] = scores
        scored["prob"] = np.clip(scores, 0.0, 1.0)
        scored["pred_tis_flux"] = scores
    else:
        raise ValueError(f"Expected 1D (L,) or 3D (C, L, 2) arrays; got shape {sample.shape}")

    return evaluate_start_calling(scored, truth, heldout=list(heldout), differential=diff)


def main() -> None:
    """CLI entrypoint."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--preds", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--split", choices=("val", "test"), default="val")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    metrics = score_external_npz(args.preds, args.cache_dir, split=args.split)
    text = json.dumps(metrics, indent=2)
    print(text)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)


if __name__ == "__main__":
    main()
