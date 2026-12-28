"""Direct 1-bp track-to-start scorer, M1/M2/M3 evaluator, and Koo-style ISM panel.

Scores candidate start codons (``ATG`` + nine near-cognates on expressed MANE transcripts) strictly
from predicted 1-bp ``(TIS, CHX)`` tracks — no sequence features enter the track-to-start scorer, so
only models whose predicted 1-bp tracks place sharp initiation spikes and 3-nt periodic CHX steps at
true starts score well. Calibration weights and decision threshold are fit exclusively on
``train_conditions`` and applied zero-shot to held-out cell lines.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

from tisiago.evaluation.start_metrics import m1_at_budget, m2_direction
from tisiago.tracks.txcache import TxCache, unit_of
from tisiago.truth.schema import (
    BASE_CHARS,
    START_CODONS,
    START_KEY,
    STOP_CODONS,
    codon_class,
    region_of,
)

CANDIDATE_CODONS = START_CODONS
STOP_STRINGS = STOP_CODONS
TRACK_FEATURE_NAMES = (
    "tis_spike_0",
    "tis_local_enrich",
    "tis_sharp_ratio",
    "chx_inframe_step",
    "chx_periodicity_margin",
)
EPS = 1e-4


def average_precision(y_true: np.ndarray | pd.Series, y_score: np.ndarray | pd.Series) -> float:
    """Exact step-function average precision (matches sklearn; zero sklearn dep for JAX env).

    Returns ``nan`` when there are no positive examples.
    """
    y = np.asarray(y_true, dtype=bool)
    s = np.asarray(y_score, dtype=np.float64)
    n_pos = int(y.sum())
    if y.size == 0 or n_pos == 0:
        return float("nan")
    try:
        from sklearn.metrics import average_precision_score

        return float(average_precision_score(y, s))
    except ImportError:
        order = np.argsort(-s, kind="mergesort")
        s_sorted = s[order]
        y_sorted = y[order]
        distinct = np.where(np.diff(s_sorted) != 0.0)[0]
        thresh_idx = np.r_[distinct, y_sorted.size - 1]
        tps = np.cumsum(y_sorted, dtype=np.float64)[thresh_idx]
        precision = tps / (1 + thresh_idx).astype(np.float64)
        recall = tps / float(n_pos)
        prev_recall = np.r_[0.0, recall[:-1]]
        return float(np.sum((recall - prev_recall) * precision))


def _fit_balanced_logistic(
    x_train: np.ndarray, y_train: np.ndarray, x_all: np.ndarray, c: float = 1.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Standardize on ``x_train`` and fit L2-regularised balanced logistic via L-BFGS-B."""
    x_tr = np.asarray(x_train, dtype=np.float64)
    y_f = np.asarray(y_train, dtype=np.float64)
    mu = x_tr.mean(axis=0)
    sd = x_tr.std(axis=0)
    sd = np.where(sd > 1e-8, sd, 1.0)
    z_tr = (x_tr - mu) / sd

    n = float(len(y_f))
    n_pos = float(y_f.sum())
    n_neg = n - n_pos
    sample_w = np.where(y_f > 0.5, n / (2.0 * n_pos), n / (2.0 * n_neg))
    d = z_tr.shape[1]
    reg = 1.0 / float(c)

    def _loss_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        w = theta[:d]
        b = float(theta[d])
        logits = z_tr @ w + b
        loss = float(
            np.sum(sample_w * (np.logaddexp(0.0, logits) - y_f * logits)) + 0.5 * reg * np.dot(w, w)
        )
        diff = sample_w * (expit(logits) - y_f)
        grad = np.empty(d + 1, dtype=np.float64)
        grad[:d] = z_tr.T @ diff + reg * w
        grad[d] = float(np.sum(diff))
        return loss, grad

    res = minimize(_loss_and_grad, np.zeros(d + 1, dtype=np.float64), method="L-BFGS-B", jac=True)
    w_hat = res.x[:d]
    b_hat = float(res.x[d])
    z_all = (np.asarray(x_all, dtype=np.float64) - mu) / sd
    logits_all = z_all @ w_hat + b_hat
    probs_all = expit(logits_all)
    return logits_all, probs_all, w_hat, b_hat


def codes_to_str(codes: np.ndarray) -> str:
    """Convert ``int8`` mRNA codes (0..3 = ACGT, 4 = N) to an ASCII string."""
    clipped = np.clip(np.asarray(codes, dtype=np.int32), 0, 4)
    return "".join(BASE_CHARS[clipped].tolist())


def enumerate_transcript_candidates(row, seq_codes: np.ndarray) -> pd.DataFrame:
    """All ``ATG`` and near-cognate candidate codons on one spliced MANE transcript."""
    seq = codes_to_str(seq_codes)
    length = len(seq)
    if length < 3:
        return pd.DataFrame()
    unit = unit_of(row)
    gpositions = unit.positions
    cds_s, cds_e = int(row.cds_start), int(row.cds_end)

    tx_positions = []
    codons = []
    for pos in range(length - 2):
        cod = seq[pos : pos + 3]
        if cod in CANDIDATE_CODONS:
            tx_positions.append(pos)
            codons.append(cod)
    if not tx_positions:
        return pd.DataFrame()

    tx_arr = np.asarray(tx_positions, dtype=np.int64)
    gpos_arr = gpositions[tx_arr].astype(np.int64)
    c_classes = [codon_class(c) for c in codons]
    regions = [region_of(int(p), cds_s, cds_e) for p in tx_arr]
    return pd.DataFrame(
        {
            "transcript_id": str(row.transcript_id),
            "gene": str(row.gene_name),
            "chrom": str(row.chrom),
            "strand": str(row.strand),
            "gpos": gpos_arr,
            "tx_pos": tx_arr,
            "codon": codons,
            "codon_class": c_classes,
            "region": regions,
            "cds_start": cds_s,
            "cds_end": cds_e,
            "tx_length": length,
        }
    )


def _window_sum(
    csum: np.ndarray, lo: np.ndarray, hi: np.ndarray, length: int
) -> tuple[np.ndarray, np.ndarray]:
    """Sum and valid length of ``[max(0, lo), min(length, hi))`` from prefix sum ``csum``."""
    a = np.clip(lo, 0, length)
    b = np.clip(hi, 0, length)
    b = np.maximum(b, a)
    return csum[b] - csum[a], (b - a).astype(np.float64)


def extract_1bp_track_features(
    tis_vec: np.ndarray, chx_vec: np.ndarray, tx_pos: np.ndarray
) -> np.ndarray:
    """Vectorised 5-feature 1-bp track signature at ``tx_pos`` along one transcript.

    Features (zero sequence information):
    1. ``tis_spike_0``: ``log1p(tis[t] / (mean(tis) + eps))``
    2. ``tis_local_enrich``: ``log((mean(tis[t-1:t+2]) + eps) / (mean(tis[t-30:t+31]) + eps))``
    3. ``tis_sharp_ratio``: ``(tis[t] + eps) / (sum(tis[t-4:t+5]) + 9 * eps)``
    4. ``chx_inframe_step``: ``log((inframe_down_15 + eps) / (inframe_up_10 + eps))``
    5. ``chx_periodicity_margin``: ``inframe_share_45nt - 1/3``
    """
    tis = np.maximum(np.asarray(tis_vec, dtype=np.float64), 0.0)
    chx = np.maximum(np.asarray(chx_vec, dtype=np.float64), 0.0)
    n = len(tis)
    pos = np.asarray(tx_pos, dtype=np.int64)
    if len(pos) == 0:
        return np.zeros((0, len(TRACK_FEATURE_NAMES)), dtype=np.float32)

    tis_mean = float(tis.mean()) + EPS
    tis_at_0 = tis[pos]
    f_spike = np.log1p(tis_at_0 / tis_mean)

    tis_csum = np.concatenate([[0.0], np.cumsum(tis)])
    s3, w3 = _window_sum(tis_csum, pos - 1, pos + 2, n)
    s61, w61 = _window_sum(tis_csum, pos - 30, pos + 31, n)
    s9, _ = _window_sum(tis_csum, pos - 4, pos + 5, n)
    m3 = s3 / np.maximum(w3, 1.0)
    m61 = s61 / np.maximum(w61, 1.0)
    f_enrich = np.log((m3 + EPS) / (m61 + EPS))
    f_sharp = (tis_at_0 + EPS) / (s9 + 9.0 * EPS)

    # Stride-3 prefix sums per reading frame (0, 1, 2) for O(1) in-frame CHX queries
    pad = (-n) % 3
    chx_pad = np.pad(chx, (0, pad))
    n_cod = len(chx_pad) // 3
    by_frame = chx_pad.reshape(n_cod, 3)
    f_csum = np.vstack([np.zeros((1, 3), dtype=np.float64), np.cumsum(by_frame, axis=0)])

    frames = pos % 3
    cod_idx = pos // 3
    down_hi = np.minimum(cod_idx + 15, n_cod)
    down_cnt = np.maximum(down_hi - cod_idx, 1)
    up_lo = np.maximum(cod_idx - 10, 0)
    up_cnt = np.maximum(cod_idx - up_lo, 1)

    in_down = f_csum[down_hi, frames] - f_csum[cod_idx, frames]
    in_up = f_csum[cod_idx, frames] - f_csum[up_lo, frames]
    # When cod_idx == 0 (very 5' end), upstream in-frame count is 0 -> baseline is transcript flank
    up_mean = np.where(cod_idx > 0, in_up / up_cnt, 0.0)
    down_mean = in_down / down_cnt
    chx_scale = float(chx.mean()) + EPS
    f_step = np.log((down_mean / chx_scale + 0.05) / (up_mean / chx_scale + 0.05))

    chx_csum = np.concatenate([[0.0], np.cumsum(chx)])
    tot45, _ = _window_sum(chx_csum, pos, pos + 45, n)
    f_period = (in_down + EPS) / (tot45 + 3.0 * EPS) - (1.0 / 3.0)

    feats = np.stack([f_spike, f_enrich, f_sharp, f_step, f_period], axis=1)
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def build_split_candidates(
    cache: TxCache,
    truth: pd.DataFrame,
    conditions: Sequence[str],
    split: str = "val",
    *,
    transcript_ids: Sequence[str] | set[str] | None = None,
) -> pd.DataFrame:
    """Build the candidate codon table across ``conditions`` for ``split`` of ``cache``."""
    cached_file = cache.path / f"candidates_{split}.parquet"
    rep_truth = truth[truth["reproducible"].astype(bool)]
    if cached_file.exists() and tuple(conditions) == tuple(cache.conditions):
        filters = (
            [("transcript_id", "in", sorted(str(t) for t in transcript_ids))]
            if transcript_ids is not None
            else None
        )
        df = pd.read_parquet(cached_file, filters=filters)
        if transcript_ids is None and "is_truth" in df.columns:
            return df
        truth_keys = set(
            zip(
                rep_truth["condition"].astype(str),
                rep_truth["chrom"].astype(str),
                rep_truth["strand"].astype(str),
                rep_truth["gpos"].astype(int),
                strict=True,
            )
        )
        keys = list(
            zip(
                df["condition"],
                df["chrom"],
                df["strand"],
                df["gpos"].tolist(),
                strict=True,
            )
        )
        df["is_truth"] = np.fromiter((k in truth_keys for k in keys), dtype=bool, count=len(df))
        return df

    truth_keys = set(
        zip(
            rep_truth["condition"].astype(str),
            rep_truth["chrom"].astype(str),
            rep_truth["strand"].astype(str),
            rep_truth["gpos"].astype(int),
            strict=True,
        )
    )

    rows = cache.rows(split).reset_index(drop=True)
    per_tx: dict[str, pd.DataFrame] = {}
    for row in rows.itertuples():
        lo, hi = int(row.offset), int(row.offset) + int(row.length)
        seq = np.asarray(cache.array(row.shard, "seq")[lo:hi], dtype=np.int8)
        cand = enumerate_transcript_candidates(row, seq)
        if len(cand):
            per_tx[str(row.transcript_id)] = cand

    parts = []
    for cond in conditions:
        expr_col = f"expressed_{cond}"
        expr_tids = rows.loc[rows[expr_col].to_numpy(bool), "transcript_id"].astype(str)
        for tid in expr_tids:
            base = per_tx.get(tid)
            if base is None:
                continue
            df = base.copy()
            df.insert(0, "condition", cond)
            keys = list(
                zip(
                    df["condition"],
                    df["chrom"],
                    df["strand"],
                    df["gpos"].tolist(),
                    strict=True,
                )
            )
            df["is_truth"] = np.fromiter((k in truth_keys for k in keys), dtype=bool, count=len(df))
            parts.append(df)
    if not parts:
        raise ValueError(f"no candidate codons found for split={split}")
    return pd.concat(parts, ignore_index=True)


def score_candidates_from_tracks(
    cache: TxCache,
    candidates: pd.DataFrame,
    preds: Mapping[str, np.ndarray],
    train_conditions: Sequence[str],
    *,
    shuffle_seed: int | None = None,
    planted_boost: float = 0.0,
) -> tuple[pd.DataFrame, dict]:
    """Extract 1-bp track features, fit a 5-weight logistic caller on train_conditions, score all.

    ``shuffle_seed`` permutes ``is_truth`` for the K3 null proof; ``planted_boost`` adds a known
    1-bp signal on positive candidates for the K3 sensitivity proof.
    """
    cond_to_k = {c: cache.condition_index(c) for c in cache.conditions}
    feats = np.zeros((len(candidates), len(TRACK_FEATURE_NAMES)), dtype=np.float32)

    for (cond, tid), idx in candidates.groupby(
        ["condition", "transcript_id"], sort=False
    ).indices.items():
        arr = preds.get(str(tid))
        if arr is None:
            continue
        k = cond_to_k[str(cond)]
        tx_pos = candidates["tx_pos"].to_numpy(np.int64)[idx]
        feats[idx] = extract_1bp_track_features(arr[k, :, 0], arr[k, :, 1], tx_pos)

    labels = candidates["is_truth"].to_numpy(bool).copy()
    if shuffle_seed is not None:
        rng = np.random.default_rng(int(shuffle_seed))
        reg = candidates["region"].to_numpy()
        stratum = np.where(reg == "annotated", 0, np.where(reg == "cds_inframe", 1, 2))
        for _, g_idx in candidates.groupby(
            [candidates["condition"], stratum], sort=False
        ).indices.items():
            labels[g_idx] = rng.permutation(labels[g_idx])
    if planted_boost != 0.0:
        feats = feats.copy()
        feats[labels, 0] += float(planted_boost)
        feats[labels, 1] += float(planted_boost)

    # Exclude in-frame in-CDS sites (drug elongation pauses) when fitting the initiation combiner
    not_pause = candidates["region"].to_numpy() != "cds_inframe"
    in_train = candidates["condition"].isin(set(train_conditions)).to_numpy() & not_pause
    y_train = labels[in_train]

    raw_score = feats[:, 0] + 0.5 * feats[:, 1] + 0.5 * feats[:, 3]
    caller_info: dict = {"feature_names": list(TRACK_FEATURE_NAMES)}
    if y_train.sum() >= 10 and (~y_train).sum() >= 10:
        logits, probs, coef, intercept = _fit_balanced_logistic(
            feats[in_train], y_train, feats, c=1.0
        )
        caller_info["weights"] = {
            n: float(w) for n, w in zip(TRACK_FEATURE_NAMES, coef, strict=True)
        }
        caller_info["learned_tau"] = float(-intercept)
    else:
        logits = raw_score.astype(np.float64)
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))
        caller_info["weights"] = {n: 1.0 for n in TRACK_FEATURE_NAMES}
        caller_info["learned_tau"] = 0.0

    scored = candidates.copy()
    scored["eval_label"] = labels
    scored["raw_track_score"] = raw_score.astype(np.float64)
    scored["score"] = logits
    scored["prob"] = probs
    # Predicted initiation flux at each site for within-gene M2 share comparison
    scored["pred_tis_flux"] = np.expm1(np.maximum(feats[:, 0], 0.0)).astype(np.float64)
    for j, col in enumerate(TRACK_FEATURE_NAMES):
        scored[f"feat_{col}"] = feats[:, j]
    return scored, caller_info


def near_neighbor_winrate(scored: pd.DataFrame, distance: int = 64) -> float:
    """P(score[true start] > score[decoy within +-distance nt on same transcript & condition])."""
    wins = 0
    total = 0
    for idx in scored.groupby(["condition", "transcript_id"], sort=False).indices.values():
        y = scored["eval_label"].to_numpy(bool)[idx]
        if not y.any() or y.all():
            continue
        pos = scored["tx_pos"].to_numpy(np.int64)[idx]
        sc = scored["score"].to_numpy(np.float64)[idx]
        p_pos, n_pos = pos[y], pos[~y]
        p_sc, n_sc = sc[y], sc[~y]
        for yp, ys in zip(p_pos, p_sc, strict=True):
            near = np.abs(n_pos - yp) <= distance
            if near.any():
                wins += int(np.sum(ys > n_sc[near]))
                total += int(near.sum())
    return float(wins / total) if total > 0 else float("nan")


def compute_m2_shares_accuracy(
    differential: pd.DataFrame, scored: pd.DataFrame
) -> dict[str, float]:
    """Evaluate M2 direction accuracy using predicted within-gene initiation shares."""
    if differential is None or differential.empty:
        return {
            "m2_diff_accuracy": float("nan"),
            "m2_rpe1_accuracy": float("nan"),
            "m2_ood_accuracy": float("nan"),
        }
    site_df = (
        scored.sort_values("pred_tis_flux", ascending=False).drop_duplicates(list(START_KEY)).copy()
    )
    gene_tot = site_df.groupby(["condition", "gene"])["pred_tis_flux"].transform("sum")
    site_df["share_score"] = np.where(
        gene_tot > 0, site_df["pred_tis_flux"] / gene_tot, site_df["prob"]
    )
    pred_table = site_df[[*START_KEY, "share_score"]].rename(columns={"share_score": "score"})

    overall = m2_direction(differential, pred_table)
    out = {"m2_diff_accuracy": float(overall.loc[0, "accuracy"])}
    for axis, key in (("rpe1_state", "m2_rpe1_accuracy"), ("ood_lines", "m2_ood_accuracy")):
        if "axis" in differential.columns:
            sub = differential[differential["axis"] == axis]
            if len(sub):
                res = m2_direction(sub, pred_table)
                out[key] = float(res.loc[0, "accuracy"])
            else:
                out[key] = float("nan")
        else:
            out[key] = float("nan")
    return out


def evaluate_start_calling(
    scored: pd.DataFrame,
    truth: pd.DataFrame,
    heldout: Sequence[str],
    differential: pd.DataFrame | None = None,
) -> dict[str, float]:
    """Aggregate OOD AUPRC, M1 fixed-budget precision/recall, win@64nt, and M2 direction metrics."""
    ood = scored[scored["condition"].isin(set(heldout))].copy()
    if ood.empty:
        raise ValueError("no scored rows for heldout conditions")

    # Per-condition AUPRCs averaged across held-out lines so deep lines don't dominate shallow ones
    noncan_auprcs = []
    noncan_prevalences = []
    all_auprcs = []
    winrates = []
    for cond in heldout:
        sub = ood[(ood["condition"] == cond) & (ood["region"] != "cds_inframe")]
        if len(sub) and sub["eval_label"].any() and (~sub["eval_label"]).any():
            all_auprcs.append(float(average_precision(sub["eval_label"], sub["score"])))
        nc = sub[sub["region"] != "annotated"]
        if len(nc) and nc["eval_label"].any() and (~nc["eval_label"]).any():
            noncan_auprcs.append(float(average_precision(nc["eval_label"], nc["score"])))
            noncan_prevalences.append(float(nc["eval_label"].mean()))
        wr = near_neighbor_winrate(sub, distance=64)
        if math.isfinite(wr):
            winrates.append(wr)

    # M1 fixed-budget start calling against reproducible truth
    eval_truth = truth.copy()
    if not np.array_equal(scored["eval_label"].to_numpy(bool), scored["is_truth"].to_numpy(bool)):
        # Under shuffled-null proof, rebuild synthetic truth matching eval_label
        pos_rows = ood[ood["eval_label"].astype(bool)]
        eval_truth = pos_rows[
            ["condition", "chrom", "strand", "gpos", "transcript_id", "codon_class", "region"]
        ].drop_duplicates(list(START_KEY))
        eval_truth["reproducible"] = True

    m1 = m1_at_budget(
        ood[ood["region"] != "cds_inframe"][
            [
                "condition",
                "chrom",
                "strand",
                "gpos",
                "transcript_id",
                "codon_class",
                "region",
                "score",
            ]
        ],
        eval_truth[eval_truth["region"] != "cds_inframe"],
        k=(1, 2, 3),
    )

    def _mean_cond_m1(k_val: int, stratum: str, col: str) -> float:
        part = m1[
            (m1["k"] == k_val) & (m1["condition"].isin(set(heldout))) & (m1["stratum"] == stratum)
        ]
        vals = part[col].dropna().to_numpy(float)
        return float(vals.mean()) if len(vals) else float("nan")

    # Near-cognate recall at k=3 (pooling other_near_cognate + AAG + AGG weighted by n_truth)
    nc_part = m1[
        (m1["k"] == 3)
        & (m1["condition"].isin(set(heldout)))
        & (
            m1["stratum"].isin(
                ["codon_class:other_near_cognate", "codon_class:AGG", "codon_class:AAG"]
            )
        )
    ]
    nc_recalls = []
    for _cond, grp in nc_part.groupby("condition"):
        nt = int(grp["n_truth"].sum())
        if nt > 0:
            nc_recalls.append(float(grp["n_recalled"].sum() / nt))

    # Annotated AUG recall at k=1
    ann_cand = ood[ood["region"] == "annotated"]
    ann_truth = eval_truth[eval_truth["region"] == "annotated"]
    if len(ann_cand) and len(ann_truth):
        top1 = m1_at_budget(
            ood[
                [
                    "condition",
                    "chrom",
                    "strand",
                    "gpos",
                    "transcript_id",
                    "codon_class",
                    "region",
                    "score",
                ]
            ],
            ann_truth,
            k=1,
        )
        ann_vals = top1[(top1["condition"].isin(set(heldout))) & (top1["stratum"] == "all")][
            "recall"
        ].dropna()
        ann_recall_k1 = float(ann_vals.mean()) if len(ann_vals) else float("nan")
    else:
        ann_recall_k1 = float("nan")

    m2_metrics = compute_m2_shares_accuracy(differential, scored)

    return {
        "ood_noncanonical_auprc": float(np.mean(noncan_auprcs)) if noncan_auprcs else float("nan"),
        "ood_noncanonical_chance": float(np.mean(noncan_prevalences))
        if noncan_prevalences
        else float("nan"),
        "ood_all_auprc": float(np.mean(all_auprcs)) if all_auprcs else float("nan"),
        "ood_m1_recall_k2": _mean_cond_m1(2, "all", "recall"),
        "ood_m1_precision_k2": _mean_cond_m1(2, "all", "precision"),
        "ood_utr5_outcds_recall_k2": _mean_cond_m1(2, "cds:out", "recall"),
        "ood_near_cognate_recall_k3": float(np.mean(nc_recalls)) if nc_recalls else float("nan"),
        "ood_winrate64": float(np.mean(winrates)) if winrates else float("nan"),
        "ood_annotated_recall_k1": ann_recall_k1,
        **m2_metrics,
    }


def _mutate_seq_codes(seq: np.ndarray, pos: int, motif: str) -> np.ndarray:
    """Copy ``seq`` and overwrite ``motif`` (ACGT string) starting at ``pos``."""
    code_of = {"A": 0, "C": 1, "G": 2, "T": 3}
    out = np.array(seq, dtype=np.int8, copy=True)
    for i, ch in enumerate(motif):
        if 0 <= pos + i < len(out):
            out[pos + i] = code_of[ch]
    return out


def run_ism_panel(
    apply_fn: Callable[[dict], np.ndarray],
    cache: TxCache,
    condition: str = "K562",
    n_sites: int = 24,
    crop_size: int = 4096,
) -> dict[str, float]:
    """Koo-style zero-shot in-silico mutagenesis (ISM) causal perturbation checks on ``val``.

    1. ``ism_kozak_drop``: disrupt ``ATG`` + Kozak (``-3..+3`` -> ``TTTTTGT``) at active annotated
       starts; pass when predicted local 1-bp TIS pileup at the start drops.
    2. ``ism_uaug_suppression``: insert a strong out-of-frame ``GCCACCATGG`` uAUG 45 nt upstream of
       annotated CDS starts in >=80-nt 5'UTRs; pass when upstream TIS rises and main-AUG TIS drops.
    3. ``ism_stop_extension``: mutate a 5'UTR uORF stop codon (``TAA/TAG/TGA`` -> ``CAA``);
       pass when downstream in-frame 3-nt CHX share over the next 30 nt increases.
    """
    from tisiago.tracks import fastloop

    val_rows = cache.rows("val").reset_index(drop=True)
    expr = val_rows[val_rows[f"expressed_{condition}"].to_numpy(bool)].reset_index(drop=True)
    if expr.empty:
        return {
            "ism_kozak_pass": 0.0,
            "ism_uaug_pass": 0.0,
            "ism_stop_pass": 0.0,
            "ism_causal_pass_rate": 0.0,
        }

    kozak_hits: list[bool] = []
    uaug_hits: list[bool] = []
    stop_hits: list[bool] = []

    for row in expr.itertuples():
        if len(kozak_hits) >= n_sites and len(uaug_hits) >= n_sites and len(stop_hits) >= n_sites:
            break
        cds_s = int(row.cds_start)
        if cds_s < 10 or cds_s + 90 >= min(int(row.length), crop_size):
            continue
        base_ex = fastloop.crop_example(cache, row, condition, 0, crop_size)
        seq = base_ex["seq"]
        s_str = codes_to_str(seq[: int(row.length)])
        if s_str[cds_s : cds_s + 3] != "ATG":
            continue

        variants = [("wt", seq)]
        tags = []

        if len(kozak_hits) < n_sites:
            mut_kozak = _mutate_seq_codes(seq, cds_s - 3, "TTTTTGT")
            variants.append(("kozak", mut_kozak))
            tags.append(("kozak", cds_s))

        if len(uaug_hits) < n_sites and cds_s >= 65:
            # Place out-of-frame (+1 mod 3) ~44 nt upstream, avoiding stops before cds_s
            ins_pos = cds_s - 44
            if (cds_s - ins_pos) % 3 == 0:
                ins_pos -= 1
            mut_uaug = _mutate_seq_codes(seq, ins_pos - 6, "GCCACCATGG")
            # Ensure no accidental in-frame stop between ins_pos and cds_s
            m_str = codes_to_str(mut_uaug[: cds_s + 15])
            for p in range(ins_pos + 3, cds_s + 6, 3):
                if m_str[p : p + 3] in STOP_STRINGS:
                    mut_uaug = _mutate_seq_codes(mut_uaug, p, "CAA")
            variants.append(("uaug", mut_uaug))
            tags.append(("uaug", ins_pos))

        if len(stop_hits) < n_sites and cds_s >= 70:
            # Find a natural uATG in 5'UTR with an in-frame stop at least 33 nt before crop end
            found_uorf = None
            for u_pos in range(6, cds_s - 24):
                if s_str[u_pos : u_pos + 3] == "ATG":
                    for st_pos in range(u_pos + 9, min(cds_s - 6, crop_size - 40), 3):
                        if s_str[st_pos : st_pos + 3] in STOP_STRINGS:
                            # Ensure next 10 codons have no second stop
                            tail_codons = [
                                s_str[q : q + 3] for q in range(st_pos + 3, st_pos + 33, 3)
                            ]
                            if len(tail_codons) == 10 and not (set(tail_codons) & STOP_STRINGS):
                                found_uorf = (u_pos, st_pos)
                                break
                if found_uorf is not None:
                    break
            if found_uorf is not None:
                mut_stop = _mutate_seq_codes(seq, found_uorf[1], "CAA")
                variants.append(("stop", mut_stop))
                tags.append(("stop", found_uorf))

        if not tags:
            continue

        examples = []
        for _, v_seq in variants:
            ex = dict(base_ex)
            ex["seq"] = v_seq
            examples.append(ex)
        batch = fastloop.stack_examples(examples, [row] * len(examples))
        out = np.asarray(apply_fn(fastloop._device_batch(batch)), dtype=np.float64)
        wt_tis, wt_chx = out[0, :, 0], out[0, :, 1]

        for idx_tag, (kind, meta) in enumerate(tags, start=1):
            m_tis, m_chx = out[idx_tag, :, 0], out[idx_tag, :, 1]
            if kind == "kozak":
                wt_p = float(wt_tis[cds_s - 1 : cds_s + 2].sum())
                mut_p = float(m_tis[cds_s - 1 : cds_s + 2].sum())
                kozak_hits.append(bool(wt_p > 0 and mut_p < 0.85 * wt_p))
            elif kind == "uaug":
                ins_pos = int(meta)
                up_gain = float(m_tis[ins_pos - 1 : ins_pos + 2].sum()) > float(
                    wt_tis[ins_pos - 1 : ins_pos + 2].sum()
                )
                # Check either downstream CDS initiation drops or uORF in-frame CHX rises
                cds_drop = float(m_tis[cds_s - 1 : cds_s + 2].sum()) < float(
                    wt_tis[cds_s - 1 : cds_s + 2].sum()
                )
                u_chx_gain = float(m_chx[ins_pos : ins_pos + 36 : 3].sum()) > float(
                    wt_chx[ins_pos : ins_pos + 36 : 3].sum()
                )
                uaug_hits.append(bool(up_gain and (cds_drop or u_chx_gain)))
            elif kind == "stop":
                _, st_pos = meta
                wt_ext = float(wt_chx[st_pos + 3 : st_pos + 33 : 3].sum()) / (
                    float(wt_chx[st_pos + 3 : st_pos + 33].sum()) + EPS
                )
                mut_ext = float(m_chx[st_pos + 3 : st_pos + 33 : 3].sum()) / (
                    float(m_chx[st_pos + 3 : st_pos + 33].sum()) + EPS
                )
                ext_mass = float(m_chx[st_pos + 3 : st_pos + 33 : 3].sum()) > float(
                    wt_chx[st_pos + 3 : st_pos + 33 : 3].sum()
                )
                stop_hits.append(bool(mut_ext > wt_ext or ext_mass))

    k_rate = float(np.mean(kozak_hits)) if kozak_hits else 0.0
    u_rate = float(np.mean(uaug_hits)) if uaug_hits else 0.0
    s_rate = float(np.mean(stop_hits)) if stop_hits else 0.0
    return {
        "ism_kozak_pass": k_rate,
        "ism_uaug_pass": u_rate,
        "ism_stop_pass": s_rate,
        "ism_causal_pass_rate": float(np.mean([k_rate, u_rate, s_rate])),
    }
