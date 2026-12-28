"""Fast-loop trainer and scorer over a transcript cache (loss / structure screening).

Usage::

    python -m tisiago.tracks.fastloop configs/tracks/spliced_flux_pos.yaml [more.yaml ...]
    python -m tisiago.tracks.fastloop --reference      # score the checkpoint's own predictions
    python -m tisiago.tracks.fastloop --predict data/tracks/fastloop/export/<name> \
        --cache data/tracks/txcache/<x>_test --split test --i-am-final \
        --export-dir data/tracks/fastloop/export_test     # final: score a saved head on test, once

A config (YAML or JSON) is merged into :data:`DEFAULTS` and composes registered components:

- ``inputs``: names from :data:`INPUTS` (``embedding``, ``embedding_white``, ``rna``,
  ``rna_sense``, ``rna_onesided``, ``rna_onset``, ``rna_relative``, ``position``, ``exon``
  (spliced exon structure), ``onehot`` (mRNA base; needs ``seq.npy`` in the cache)),
  concatenated per position.
- ``model.trunk``: :data:`TRUNKS` (``mlp``, ``conv``, ``dilated``, ``attention``).
- ``model.tis`` / ``model.chx``: output parameterisations from :data:`OUTPUTS`: ``softplus``
  rate; ``factorised`` amount x softmax within blocks (``block`` int, two grids averaged, or
  ``"crop"``; ``temperature``); ``hazard`` scanning: ``P(start at i) = h_i prod_{j<i}(1 - h_j)``
  times the crop's summed amount. ``model.strand_heads`` gives each genomic strand its own
  output layer (the genomic head predicts both strands from one embedding); ``model.
  split_trunk`` gives CHX its own trunk (TIS keeps the first; ``model.chx_trunk`` sets
  its config); ``model.tis_context`` stacks a trunk on the shared one for TIS only (e.g. a
  dilated stack for 5'UTR-scale context; ``causal: up`` sees only the 5' side, ``down`` only
  the 3' side); ``model.tis_onehot`` (``width``, ``channels``, ``layers``) adds a one-hot
  sequence conv branch to the TIS head input (``into: context``: to the TIS context input);
  ``model.tis_exon`` feeds the ``exon`` features to the TIS branch only; ``model.chx_contrast``
  feeds log ratios of the gradient-stopped CHX prediction to the TIS output;
  ``model.chx_onehot`` (as ``tis_onehot``; needs ``chx_trunk``) adds a one-hot sequence conv
  branch to the CHX trunk input and ``model.chx_context`` stacks a trunk on the CHX trunk
  (uORF-scale frame context); ``model.chx_flux`` (``mode`` logit / replace,
  ``stop_gradient_init``, ``frame_kernel`` 1 (none) / 3 / 5, ``init_beta``,
  ``stop_onehot: {channels}`` a learned codon one-hot MLP added to the stop hazard,
  ``stop_codons: fixed`` terminates at
  in-frame TAA/TAG/TGA from ``seq.npy`` (the one allowed codon rule), ``learned_hazard: false``
  drops the learned hazard; ``dwell_codon: {channels}`` makes the dwell also a learned function
  of the P- and A-site codons from the one-hot sequence, :func:`codon_dwell`; factorised CHX
  only) builds CHX from the in-frame ribosome flux of the predicted TIS (:func:`flux_chx_output`);
  ``model.tis_leak`` (``init``) adds a learned share of the model's own CHX to its TIS output
  (:func:`tis_leak`; harringtonine leaves ribosomes stalled at pauses).
- ``losses``: list of ``{kind, weight, ...}`` from :data:`LOSSES`: ``poisson`` (deviance of
  totals; ``scope`` sample / global), ``multinomial`` (``scope`` global = the batch, one
  condition, like a genomic window; sample = the transcript crop; local = blocks of ``block``,
  optional ``count_power`` block weights n^p, ``target_power`` tempered observed profile and
  ``offset`` grid shift),
  ``frame`` (codon-phase KL on CHX), ``poisson_nt`` / ``nb`` (per-nucleotide likelihoods;
  NB with a learned per-library dispersion), ``coupling`` (predicted TIS profile vs the rise of
  the gradient-stopped predicted CHX). ``libraries`` selects ``tis`` / ``chx``.

Training: batches of ``data.batch`` (transcript, condition) pairs, one condition per batch
(``data.batch_condition: single``) drawn from the training conditions (default every cached
condition not in ``heldout``) with the transcript expressed there, cropped/padded to
``data.crop`` (random crop, or the 5' end with ``crop_mode: start``), transcripts weighted by
length. AdamW, warmup-cosine, global-norm clipping; numpy and JAX seeded by ``seed``.

Scoring (val transcripts, every cached condition, held-out ones marked): full-length
predictions, then exactly the scorecard's metrics (:func:`scorecard.library_rows`: gene,
gene_mrna, bin30, codon, nt as percent of replicate 1 vs 2; CHX frame) and the TIS peak share
at real Ribo-TISH starts (meta share at the start nt, per-site argmax at the start; sites with
real pooled signal within +-30 nt), also per start class (``atg`` / ``nc`` = any other codon at
the real call) with the real data's values (``_real``). ``primary2`` (phase 2) is the mean of the
held-out TIS nt percent and its near-cognate argmax-at-start as percent of real (cap 100),
appended after the phase-1 columns. Phase 3 appends reproducible-start columns: at real starts
whose replicate 2 argmax (+-30 nt) is within 1 nt of the start, ``rep_hit`` = P(prediction
argmax within 1 nt) and ``rep_ref`` = P(replicate 1 argmax within 1 nt), per start class, overall
and split by first vs later exon (``_first`` / ``_later``); ``rep_both`` = P(prediction hit |
both replicates hit); ``primary3`` = mean of held-out TIS nt percent and
``100 x min(1, rep_hit_nc / rep_ref_nc)``. Sharpness columns (appended last) give, per start
class (``atg`` / ``nc`` / ``utr5``), the per-site share of the +-15 nt window at the start nt and
argmax at the start, predicted and real (:func:`sharp_summary`), and whole-transcript TIS
peakiness ``top1`` (share of mass in the top 1% positions; :func:`peakiness_summary`), also on
the prediction resampled at the real read count. Pause columns (appended after them) split every
``rep_*`` start column into ``_incds`` (in frame inside the annotated CDS past its start: pause-like
sites; annotation used for metrics only) and ``_outcds``, and give ``chx_pause_{pred,ref,ratio,n}``,
the depth-matched predicted vs replicate-1 CHX peak height at replicate-2 codon peaks in the CDS
(:func:`chx_pause_summary`). The checkpoint's own predictions (``ckpt.npy``) are
scored alongside as ``ckpt``. ``--export-dir`` writes each config's val predictions as genomic
float bigWigs (:func:`export_bigwigs`) plus its parameters. One row per config is appended to
``--results`` (:data:`RESULT_COLUMNS`) and the full record written to
``--runs-dir/<name>-<hash>.json``.

``--predict <export_dir>/<name>`` rebuilds a saved head (``params.npz`` + ``config.json``; the
parameter tree must match the config's model exactly), predicts every transcript of ``--split``
of ``--cache`` (``test`` needs a test cache, :mod:`txcache` ``--test``, and ``--i-am-final``),
scores it with the same scorer (the split's rows in place of val), appends the row to
``--results`` (default ``data/tracks/fastloop/results_test.tsv``; never the main ``results.tsv``),
writes ``<runs-dir>/<name>-<hash>-<split>.json`` and, with ``--export-dir``, the split's genomic
bigWigs to ``<export-dir>/<name>/``. No training.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import queue
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from tisiago.tracks.scorecard import (
    FRAME,
    MIN_FRAME_READS,
    MIN_READS,
    SCALES,
    library_rows,
)
from tisiago.tracks.txcache import TxCache

LIBRARIES = ("tis", "chx")
CHANNEL = {"tis": 0, "chx": 1}
FLANK = 30
EPS = 1e-7
PRIMARY_SCALES = ("codon", "nt")
START_CLASSES = ("atg", "nc")
EXON_REGIONS = ("", "_first", "_later")
REP_STATS = ("hit", "ref", "ratio", "n")
UTR5_TYPE = "5'UTR"
UTR5_STATS = (
    "tis_rep_hit",
    "tis_rep_ref",
    "tis_rep_ratio",
    "tis_rep_n",
    "orf_frame",
    "orf_framed",
    "orf_n",
    "orf_frame_real",
    "orf_framed_real",
)
UTR5_MIN_ORF_READS = 10.0
SHARP_FLANK = 15
SHARP_CLASSES = ("atg", "nc", "utr5")
SHARP_STATS = ("share15", "argmax15")
TOP_FRACTION = 0.01
CDS_PARTS = ("_incds", "_outcds")
PAUSE_FLANK = 30
PAUSE_MIN_HEIGHT = 5.0
PAUSE_MIN_READS = 5.0
PAUSE_STATS = ("pred", "ref", "ratio", "n")
TOP_MIN_READS = 50.0
STOP_CODES = frozenset({(3, 0, 0), (3, 0, 2), (3, 2, 0)})  # TAA TAG TGA, A C G T = 0..3
RNA_HEAD = 129
DEFAULTS: dict = {
    "name": None,
    "seed": 0,
    "cache": "data/tracks/txcache/genomic_fc2d_k562",
    "heldout": ["K562"],
    "train_conditions": None,
    "data": {
        "crop": 4096,
        "crop_mode": "random",
        "batch": 16,
        "batch_condition": "single",
        "sample_weight": "length",
        "preload": True,
        "tis_target": "pooled",
    },
    "inputs": ["embedding", "rna"],
    "model": {
        "trunk": {"kind": "mlp", "hidden": 256, "layers": 1},
        "strand_heads": True,
        "chx_contrast": False,
        "tis": {"kind": "softplus"},
        "chx": {"kind": "softplus"},
    },
    "losses": [
        {"kind": "poisson", "scope": "global", "weight": 1.0},
        {"kind": "multinomial", "scope": "global", "weight": 5.0},
    ],
    "train": {
        "steps": 10000,
        "lr": 1e-3,
        "weight_decay": 1e-4,
        "warmup": 100,
        "clip": 1.0,
        "log_every": 100,
    },
    "eval": {"max_length": 32768, "min_bucket": 4096},
}


def deep_merge(base: Mapping, override: Mapping) -> dict:
    """``base`` updated recursively with ``override`` (lists and scalars are replaced)."""
    out = copy.deepcopy(dict(base))
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), Mapping):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(path: str | Path) -> dict:
    """A YAML / JSON config merged into :data:`DEFAULTS`; ``name`` defaults to the file stem."""
    path = Path(path)
    text = path.read_text()
    if path.suffix == ".json":
        raw = json.loads(text)
    else:
        import yaml

        raw = yaml.safe_load(text) or {}
    config = resolve_config(raw)
    config["name"] = config["name"] or path.stem
    return config


def resolve_config(raw: Mapping) -> dict:
    """``raw`` merged into :data:`DEFAULTS` and checked against the registries."""
    config = deep_merge(DEFAULTS, raw)
    unknown = sorted(set(config) - set(DEFAULTS))
    if unknown:
        raise ValueError(f"unknown config keys {unknown}")
    for name in config["inputs"]:
        if name not in INPUTS:
            raise ValueError(f"unknown input {name!r}; choose from {sorted(INPUTS)}")
    if config["model"].get("chx_onehot") and not config["model"].get("chx_trunk"):
        raise ValueError("model.chx_onehot needs model.chx_trunk")
    for key in ("trunk", "chx_trunk", "tis_context", "chx_context"):
        kind = (config["model"].get(key) or {"kind": "mlp"})["kind"]
        if kind not in TRUNKS:
            raise ValueError(f"unknown {key} {kind!r}")
    flux = config["model"].get("chx_flux")
    if flux:
        if config["model"]["chx"]["kind"] != "factorised":
            raise ValueError("model.chx_flux needs a factorised CHX output (model.chx.kind)")
        if config["model"].get("chx_contrast"):
            raise ValueError("model.chx_flux and model.chx_contrast cannot be combined")
        if flux.get("mode", "logit") not in ("logit", "replace"):
            raise ValueError(f"unknown model.chx_flux mode {flux.get('mode')!r}")
        if flux.get("stop_codons", "learned") not in ("learned", "fixed"):
            raise ValueError("model.chx_flux.stop_codons must be learned or fixed")
        if not flux.get("learned_hazard", True) and flux.get("stop_onehot"):
            raise ValueError("model.chx_flux.stop_onehot needs learned_hazard")
        if int(flux.get("frame_kernel", 3)) not in (1, 3, 5):
            raise ValueError("model.chx_flux.frame_kernel must be 1, 3 or 5")
        if flux.get("dwell_codon") is not None and not isinstance(flux["dwell_codon"], Mapping):
            raise ValueError("model.chx_flux.dwell_codon must be a mapping ({channels: N})")
    leak = config["model"].get("tis_leak")
    if leak is not None and not isinstance(leak, Mapping):
        raise ValueError("model.tis_leak must be a mapping ({init: float})")
    cond_cfg = config["model"].get("conditioning")
    if cond_cfg is not None:
        if not isinstance(cond_cfg, Mapping):
            raise ValueError("model.conditioning must be a mapping")
        if cond_cfg.get("kind", "film") not in ("film", "cond_lora", "cond_dipole"):
            raise ValueError("model.conditioning.kind must be film, cond_lora or cond_dipole")
        if cond_cfg.get("source", "regulators") not in ("regulators", "combined"):
            raise ValueError("model.conditioning.source must be regulators or combined")
        if cond_cfg.get("where", "trunk") not in ("head", "trunk", "both"):
            raise ValueError("model.conditioning.where must be head, trunk or both")
    for library in LIBRARIES:
        kind = config["model"][library]["kind"]
        if kind not in OUTPUTS:
            raise ValueError(f"unknown {library} output {kind!r}; choose from {sorted(OUTPUTS)}")
    for loss in config["losses"]:
        if loss.get("kind") not in LOSSES:
            raise ValueError(f"unknown loss {loss.get('kind')!r}; choose from {sorted(LOSSES)}")
    return config


def config_hash(config: Mapping) -> str:
    """12-hex digest of the resolved config without its ``name``."""
    payload = {k: v for k, v in config.items() if k != "name"}
    text = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def train_conditions_of(config: Mapping, conditions: Sequence[str]) -> tuple[str, ...]:
    """``train_conditions`` or every cached condition not held out; never a held-out one."""
    heldout = set(config["heldout"])
    chosen = config["train_conditions"] or [c for c in conditions if c not in heldout]
    leaked = sorted(set(chosen) & heldout)
    if leaked:
        raise ValueError(f"training conditions {leaked} are held out")
    missing = sorted(set(chosen) - set(conditions))
    if missing:
        raise ValueError(f"conditions {missing} are not in the cache")
    return tuple(chosen)


SEQ_N = 4  # ``seq.npy`` code of N / no sequence (A, C, G, T = 0..3)
EXON_FEATURES = 5
JUNCTION_CAP = 10000


def optional_array(cache: TxCache, shard: str, key: str) -> np.ndarray | None:
    """``cache.array(shard, key)`` or None when the file is absent (absence memoised)."""
    missing = cache.__dict__.setdefault("_fastloop_missing", set())
    if (shard, key) in missing:
        return None
    try:
        return cache.array(shard, key)
    except FileNotFoundError:
        missing.add((shard, key))
        return None


def exon_features(junctions: Sequence[int], positions: np.ndarray, length: int) -> np.ndarray:
    """``(n, 5)`` spliced exon structure at mRNA ``positions``.

    Columns: log1p(exon index) / 3, first exon (0/1), log1p(distance from the exon's 5' end, the
    cap for the first exon) / 10, log1p(distance to the next exon start or the mRNA end) / 10,
    log1p(distance to the nearest exon junction, capped at ``JUNCTION_CAP``) / 10.
    """
    j = np.asarray(junctions, np.int64).reshape(-1)
    pos = np.asarray(positions, np.int64)
    idx = np.searchsorted(j, pos, side="right")
    if len(j):
        exon_start = np.where(idx > 0, j[np.maximum(idx - 1, 0)], 0)
        exon_next = np.where(idx < len(j), j[np.minimum(idx, len(j) - 1)], int(length))
    else:
        exon_start, exon_next = np.zeros_like(pos), np.full_like(pos, int(length))
    up, down = pos - exon_start, exon_next - pos
    near = np.minimum(
        np.where(idx > 0, up, JUNCTION_CAP), np.where(idx < len(j), down, JUNCTION_CAP)
    )
    return np.stack(
        [
            np.log1p(idx) / 3.0,
            (idx == 0).astype(float),
            np.log1p(np.maximum(up, 0)) / 10.0,
            np.log1p(np.maximum(down, 0)) / 10.0,
            np.log1p(np.minimum(near, JUNCTION_CAP)) / 10.0,
        ],
        axis=-1,
    ).astype(np.float32)


def _cache_states(cache: TxCache) -> tuple[np.ndarray, np.ndarray]:
    """Memoised ``(regulators, combined)`` state matrices ``(C, D)`` from ``state.npz``."""
    cached = cache.__dict__.get("_fastloop_states")
    if cached is not None:
        return cached
    path = cache.path / "state.npz"
    n_cond = len(cache.conditions)
    if path.exists():
        with np.load(path) as data:
            reg = np.asarray(data["regulators"], dtype=np.float32)
            comb = np.asarray(data["combined"], dtype=np.float32)
    else:
        reg = np.zeros((n_cond, 1), dtype=np.float32)
        comb = np.zeros((n_cond, 1), dtype=np.float32)
    cache.__dict__["_fastloop_states"] = (reg, comb)
    return reg, comb


def crop_example(
    cache: TxCache, row, condition: str, start: int, crop: int, tis_target: str = "pooled"
) -> dict[str, np.ndarray]:
    """One transcript ``[start, start + crop)`` of ``condition``, zero-padded to ``crop``.

    Also ``exon`` (:func:`exon_features`) and ``seq`` (``seq.npy`` codes when the cache has
    them, else ``SEQ_N``). ``tis_target``: ``pooled`` (rep1 + rep2), ``min`` (2 x min(rep1,
    rep2): only replicate-reproducible signal) or ``geo`` (2 x sqrt(rep1 x rep2)).
    """
    k = cache.condition_index(condition)
    n = max(0, min(crop, int(row.length) - start))
    lo = int(row.offset) + start
    st_reg, st_all = _cache_states(cache)
    out = {
        "emb": np.zeros((crop, cache.array(row.shard, "emb").shape[1]), np.float16),
        "rna": np.zeros((crop, 2), np.float32),
        "target": np.zeros((crop, 2), np.float32),
        "valid": np.zeros(crop, bool),
        "pos": np.zeros(crop, np.int32),
        "exon": np.zeros((crop, EXON_FEATURES), np.float32),
        "seq": np.full(crop, SEQ_N, np.int8),
        "state_reg": st_reg[k],
        "state_all": st_all[k],
    }
    out["exon"][:n] = exon_features(
        getattr(row, "junctions", ()), np.arange(start, start + n), int(row.length)
    )
    seq = optional_array(cache, row.shard, "seq")
    if seq is not None:
        out["seq"][:n] = seq[lo : lo + n]
    tx = cache.array(row.shard, "rna")[k, int(row.offset) : int(row.offset) + int(row.length), 0]
    out["rna_tx"] = np.array(
        [tx[:RNA_HEAD].mean() if len(tx) else 0.0, tx.mean() if len(tx) else 0.0], np.float32
    )
    out["emb"][:n] = cache.array(row.shard, "emb")[lo : lo + n]
    out["rna"][:n] = cache.array(row.shard, "rna")[k, lo : lo + n]
    tis = cache.array(row.shard, "tis")[k, lo : lo + n]
    if tis_target == "pooled":
        out["target"][:n, 0] = tis[:, 2]
    elif tis_target == "min":
        out["target"][:n, 0] = 2.0 * np.minimum(tis[:, 0], tis[:, 1])
    elif tis_target == "geo":
        out["target"][:n, 0] = 2.0 * np.sqrt(np.maximum(tis[:, 0] * tis[:, 1], 0.0))
    else:
        raise ValueError(f"tis_target must be pooled, min or geo, not {tis_target!r}")
    out["target"][:n, 1] = cache.array(row.shard, "chx")[k, lo : lo + n, 2]
    out["valid"][:n] = True
    out["pos"][:n] = np.arange(start, start + n)
    return out


def stack_examples(examples: Sequence[dict], rows: Sequence) -> dict[str, np.ndarray]:
    """Batch of :func:`crop_example` dicts plus per-sample ``strand`` (0 +, 1 -), ``length``."""
    batch = {k: np.stack([e[k] for e in examples]) for k in examples[0]}
    batch["strand"] = np.array([0 if r.strand == "+" else 1 for r in rows], np.int32)
    batch["length"] = np.array([int(r.length) for r in rows], np.int32)
    return batch


class Sampler:
    """Seeded training batches of (transcript, condition) crops from a cache's train split."""

    def __init__(self, cache: TxCache, config: Mapping):
        """Candidate transcripts per training condition (expressed there)."""
        self.cache = cache
        data = config["data"]
        self.crop, self.size = int(data["crop"]), int(data["batch"])
        self.tis_target = data.get("tis_target", "pooled")
        self.mode, self.single = data["crop_mode"], data["batch_condition"] == "single"
        if self.mode not in ("random", "start"):
            raise ValueError(f"crop_mode must be random or start, not {self.mode!r}")
        self.anchor_frac = float(data.get("anchor_frac", 0.0))
        self.jitter = int(data.get("jitter", 0))
        self.rng = np.random.default_rng(int(config["seed"]))
        self.emb_drop_prob = float(data.get("emb_drop_prob", 0.0))
        self.drop_rng = np.random.default_rng(int(config["seed"]) + 7919)
        self.rows = cache.rows("train").reset_index(drop=True)
        self.records = list(self.rows.itertuples(index=False))
        self.conditions = train_conditions_of(config, cache.conditions)
        self.pools = {}
        for c in self.conditions:
            idx = np.flatnonzero(self.rows[f"expressed_{c}"].to_numpy(bool))
            if not len(idx):
                continue
            w = self.rows.length.to_numpy(float)[idx]
            if data["sample_weight"] == "uniform":
                w = np.ones_like(w)
            self.pools[c] = (idx, w / w.sum())
        if not self.pools:
            raise ValueError("no training transcripts expressed in the training conditions")
        sizes = np.array([len(self.pools[c][0]) for c in self.pools], float)
        self.names = list(self.pools)
        self.condition_p = sizes / sizes.sum()

    def draw(self) -> tuple[list, list[str], list[int]]:
        """Rows, conditions and crop starts of one batch."""
        if self.single:
            conditions = [self.names[self.rng.choice(len(self.names), p=self.condition_p)]]
            conditions *= self.size
        else:
            picks = self.rng.choice(len(self.names), size=self.size, p=self.condition_p)
            conditions = [self.names[i] for i in picks]
        rows, starts = [], []
        for c in conditions:
            idx, p = self.pools[c]
            row = self.records[int(idx[self.rng.choice(len(idx), p=p)])]
            extra = int(row.length) - self.crop
            if extra > 0 and self.mode == "random":
                if self.anchor_frac > 0.0 and float(self.drop_rng.random()) < self.anchor_frac:
                    hi = min(extra, max(0, self.jitter))
                    start = int(self.drop_rng.integers(0, hi + 1)) if hi > 0 else 0
                else:
                    start = int(self.rng.integers(0, extra + 1))
            else:
                start = 0
            rows.append(row)
            starts.append(start)
        return rows, conditions, starts

    def batch(self) -> dict[str, np.ndarray]:
        """One training batch."""
        rows, conditions, starts = self.draw()
        examples = [
            crop_example(self.cache, r, c, s, self.crop, self.tis_target)
            for r, c, s in zip(rows, conditions, starts, strict=True)
        ]
        if self.emb_drop_prob > 0.0:
            for ex in examples:
                if "emb" in ex and float(self.drop_rng.random()) < self.emb_drop_prob:
                    ex["emb"] = np.zeros_like(ex["emb"])
                for sk in ("state_reg", "state_all"):
                    if sk in ex:
                        st = np.asarray(ex[sk], dtype=np.float32)
                        keep = (self.drop_rng.random(st.shape) >= 0.15).astype(np.float32)
                        noise = self.drop_rng.normal(0.0, 0.08, size=st.shape).astype(np.float32)
                        ex[sk] = st * keep + noise
        return stack_examples(examples, rows)


def prefetched(make: Callable[[], dict], n: int, depth: int = 4):
    """Yield ``n`` results of ``make()`` produced (in order) by one daemon thread."""
    out: queue.Queue = queue.Queue(maxsize=depth)
    stop = threading.Event()

    def work():
        try:
            for _ in range(n):
                if stop.is_set():
                    return
                item = make()
                while not stop.is_set():
                    try:
                        out.put(item, timeout=0.1)
                        break
                    except queue.Full:
                        continue
        except BaseException as exc:  # noqa: BLE001 - re-raised in the consumer
            out.put(exc)

    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    try:
        for _ in range(n):
            item = out.get()
            if isinstance(item, BaseException):
                raise item
            yield item
    finally:
        stop.set()
        thread.join(timeout=5)


INPUTS: dict[str, Callable] = {}
TRUNKS: dict[str, Callable] = {}
OUTPUTS: dict[str, tuple[int, Callable]] = {}
LOSSES: dict[str, Callable] = {}


def register(registry: dict, name: str, *extra):
    """Decorator: ``registry[name] = fn`` (or ``(*extra, fn)``)."""

    def wrap(fn):
        registry[name] = (*extra, fn) if extra else fn
        return fn

    return wrap


@register(INPUTS, "embedding")
def _input_embedding(batch, ctx):
    import jax.numpy as jnp

    return batch["emb"].astype(jnp.float32)


@register(INPUTS, "embedding_white")
def _input_embedding_white(batch, ctx):
    import jax.numpy as jnp

    return batch["emb"].astype(jnp.float32) / ctx["emb_std"]


@register(INPUTS, "rna")
def _input_rna(batch, ctx):
    from tisiago.tracks.rna_features import rna_features

    return rna_features(batch["rna"])


@register(INPUTS, "rna_sense")
def _input_rna_sense(batch, ctx):
    import jax.numpy as jnp

    from tisiago.tracks.rna_features import rna_features

    sense = batch["rna"][..., :1]
    return rna_features(jnp.concatenate([sense, sense], axis=-1))[..., :5]


@register(INPUTS, "rna_onesided")
def _input_rna_onesided(batch, ctx):
    from tisiago.tracks.rna_features import onesided_features

    return onesided_features(batch["rna"])


@register(INPUTS, "rna_onset")
def _input_rna_onset(batch, ctx):
    """Sharpness of RNA 5' ends per strand: ``log1p(x) - log1p(box_w(x))`` (w 3, 9, 33)."""
    import jax.numpy as jnp

    from tisiago.tracks.rna_features import box_mean

    rna = jnp.maximum(batch["rna"].astype(jnp.float32), 0.0)
    feats = [jnp.log1p(rna) - jnp.log1p(box_mean(rna, w)) for w in (3, 9, 33)]
    return jnp.concatenate(feats, axis=-1)


@register(INPUTS, "rna_relative")
def _input_rna_relative(batch, ctx):
    """Sense RNA relative to the transcript's own 5' end (first ``RNA_HEAD`` nt) and mean."""
    import jax.numpy as jnp

    from tisiago.tracks.rna_features import box_mean

    sense = jnp.maximum(batch["rna"][..., :1].astype(jnp.float32), 0.0)
    head = jnp.log1p(batch["rna_tx"][:, None, :1])
    mean = jnp.log1p(batch["rna_tx"][:, None, 1:])
    b33, b129 = jnp.log1p(box_mean(sense, 33)), jnp.log1p(box_mean(sense, 129))
    return jnp.concatenate([b33 - head, b129 - head, b33 - mean, b129 - mean], axis=-1)


@register(INPUTS, "exon")
def _input_exon(batch, ctx):
    """Spliced exon structure (:func:`exon_features`): index, first, distances."""
    import jax.numpy as jnp

    return batch["exon"].astype(jnp.float32)


def _onehot(batch):
    import jax
    import jax.numpy as jnp

    seq = batch["seq"].astype(jnp.int32)
    return jax.nn.one_hot(seq, 4) * (seq < 4)[..., None]


@register(INPUTS, "onehot")
def _input_onehot(batch, ctx):
    """One-hot mRNA base (A, C, G, T; N = 0)."""
    return _onehot(batch)


@register(INPUTS, "position")
def _input_position(batch, ctx):
    import jax.numpy as jnp

    pos = batch["pos"].astype(jnp.float32)
    length = batch["length"][:, None].astype(jnp.float32)
    to_end = jnp.maximum(length - 1.0 - pos, 0.0)
    return jnp.stack(
        [
            jnp.log1p(pos / 200.0) / 4.0,
            jnp.log1p(to_end / 200.0) / 4.0,
            pos / jnp.maximum(length, 1.0),
        ],
        axis=-1,
    )


@register(INPUTS, "position_wald")
def _input_position_wald(batch, ctx):
    """Empirical TSS-anchored Fokker-Planck Wald arrival and telescoping 43S coordinates."""
    import jax.numpy as jnp

    pos = jnp.maximum(batch["pos"].astype(jnp.float32), 0.0)
    length = jnp.maximum(batch["length"][:, None].astype(jnp.float32), 1.0)
    to_end = jnp.maximum(length - 1.0 - pos, 0.0)

    surv_18 = jnp.exp(-pos / 18.0)
    surv_75 = jnp.exp(-pos / 75.0)
    surv_300 = jnp.exp(-pos / 300.0)
    cap_occluded = surv_18
    leader_window = surv_300 - surv_18

    if "rna" in batch:
        rna_cov = jnp.maximum(batch["rna"].astype(jnp.float32), 0.0)
        if rna_cov.ndim == 3:
            rna_cov = rna_cov[..., 0]
        mask = (pos < length).astype(jnp.float32)
        rna_masked = rna_cov * mask
        cum_rna = jnp.cumsum(rna_masked, axis=1)
        tot_rna = jnp.sum(rna_masked, axis=1, keepdims=True)
        frac_rna = cum_rna / (tot_rna + 1e-4)
        tss_onset = frac_rna / (frac_rna + 0.03)
        active_leader = tss_onset * jnp.exp(-frac_rna / 0.22)
        u_wald = (frac_rna + 0.025) / 0.163
        wald_raw = jnp.power(u_wald, -1.5) * jnp.exp(-2.0 * jnp.square(u_wald - 1.0) / u_wald)
        wald_peak = (0.6930007**-1.5) * jnp.exp(-2.0 * ((0.6930007 - 1.0) ** 2) / 0.6930007)
        wald_post_tss = tss_onset * jnp.clip(wald_raw / wald_peak, 0.0, 1.0)
    else:
        tss_onset = 1.0 - surv_18
        active_leader = surv_300 - surv_75
        u_wald = (pos + 24.0) / 160.0
        wald_raw = jnp.power(u_wald, -1.5) * jnp.exp(-2.0 * jnp.square(u_wald - 1.0) / u_wald)
        wald_peak = (0.6930007**-1.5) * jnp.exp(-2.0 * ((0.6930007 - 1.0) ** 2) / 0.6930007)
        wald_post_tss = jnp.clip(wald_raw / wald_peak, 0.0, 1.0)

    return jnp.stack(
        [
            jnp.log1p(pos / 200.0) / 4.0,
            jnp.log1p(to_end / 200.0) / 4.0,
            pos / length,
            cap_occluded,
            leader_window,
            tss_onset,
            active_leader,
            wald_post_tss,
        ],
        axis=-1,
    )


@register(TRUNKS, "mlp")
def _trunk_mlp(x, valid, cfg):
    import haiku as hk
    import jax

    h = x
    for i in range(int(cfg.get("layers", 1))):
        h = jax.nn.relu(hk.Linear(int(cfg.get("hidden", 256)), name=f"hidden{i}")(h))
    return h


@register(TRUNKS, "conv")
def _trunk_conv(x, valid, cfg):
    import haiku as hk
    import jax

    width = int(cfg.get("width", 31))
    h = x
    for i in range(int(cfg.get("layers", 1))):
        conv = hk.Conv1D(int(cfg.get("hidden", 256)), width, padding="SAME", name=f"conv{i}")
        h = jax.nn.relu(conv(h)) * valid[..., None]
    return h


@register(TRUNKS, "dilated")
def _trunk_dilated(x, valid, cfg):
    import haiku as hk
    import jax

    zeros = hk.initializers.Constant(0.0)
    h = jax.nn.relu(hk.Linear(int(cfg.get("hidden", 256)), name="hidden0")(x)) * valid[..., None]
    causal = cfg.get("causal", False)  # "up": 5' context only; "down": 3' only
    for i, rate in enumerate(cfg.get("dilations", (1, 2, 4, 8, 16, 32, 64, 128, 256, 512))):
        rate = int(rate)
        pad = {"up": ((2 * rate, 0),), "down": ((0, 2 * rate),)}.get(causal, "SAME")
        y = hk.Conv1D(int(cfg.get("channels", 128)), 3, rate=rate, padding=pad, name=f"dil{i}")(h)
        y = hk.Conv1D(h.shape[-1], 1, w_init=zeros, b_init=zeros, name=f"dil{i}_out")(
            jax.nn.relu(y)
        )
        h = (h + y) * valid[..., None]
    return h


def _block_attention(h, valid, offset: int, block: int, heads: int, dim: int, name: str):
    import haiku as hk
    import jax
    import jax.numpy as jnp

    batch, length, width = h.shape
    per_head = dim // heads
    padded = -(-(length + offset) // block) * block
    pad = [(0, 0), (offset, padded - length - offset), (0, 0)]
    x = jnp.pad(h, pad)
    keys = jnp.pad(valid, pad[:2]).reshape(batch, padded // block, 1, 1, block)

    def project(tag):
        y = hk.Linear(dim, name=f"{name}_{tag}")(x)
        return y.reshape(batch, padded // block, block, heads, per_head)

    q, k, v = project("q"), project("k"), project("v")
    scores = jnp.einsum("bnqhd,bnkhd->bnhqk", q, k) / math.sqrt(per_head)
    table = hk.get_parameter(
        f"{name}_rel_bias", (heads, 2 * block - 1), init=hk.initializers.Constant(0.0)
    )
    rel = jnp.arange(block)[:, None] - jnp.arange(block)[None, :] + block - 1
    scores = jnp.where(keys, scores + table[:, rel][None, None], -1e30)
    att = jax.nn.softmax(scores, axis=-1)
    out = jnp.einsum("bnhqk,bnkhd->bnqhd", att, v).reshape(batch, padded, dim)
    zeros = hk.initializers.Constant(0.0)
    out = hk.Linear(width, w_init=zeros, b_init=zeros, name=f"{name}_out")(out)
    return out[:, offset : offset + length]


@register(TRUNKS, "attention")
def _trunk_attention(x, valid, cfg):
    import haiku as hk
    import jax

    block = int(cfg.get("block", 1024))
    h = jax.nn.relu(hk.Linear(int(cfg.get("hidden", 256)), name="hidden0")(x)) * valid[..., None]
    for layer in range(int(cfg.get("layers", 2))):
        norm = hk.LayerNorm(-1, create_scale=True, create_offset=True, name=f"attn{layer}_norm")
        y = _block_attention(
            norm(h),
            valid,
            (block // 2) * (layer % 2),
            block,
            int(cfg.get("heads", 4)),
            int(cfg.get("dim", 64)),
            f"attn{layer}",
        )
        h = (h + y) * valid[..., None]
    return h


@register(TRUNKS, "phase_conv")
def _trunk_phase_conv(x, valid, cfg):
    """1-bp local + reading-frame-locked (mod-3 dilation) residual trunk.

    Alternates narrow 1-bp local convolutions with frame-preserving dilations ``3, 6, 12, 24, ...``
    so 3-nt codon phase is propagated without pooling or cross-frame aliasing.
    """
    import haiku as hk
    import jax

    hidden = int(cfg.get("hidden", 192))
    channels = int(cfg.get("channels", 96))
    local_w = int(cfg.get("width", 5))
    causal = cfg.get("causal", False)
    rates = cfg.get("dilations", (3, 6, 12, 24, 48))
    zeros = hk.initializers.Constant(0.0)
    h = (
        jax.nn.silu(hk.Conv1D(hidden, local_w, padding="SAME", name="phase_in")(x))
        * valid[..., None]
    )
    for i, rate in enumerate(rates):
        rate = int(rate)
        pad = {"up": ((2 * rate, 0),), "down": ((0, 2 * rate),)}.get(causal, "SAME")
        y_frame = hk.Conv1D(channels, 3, rate=rate, padding=pad, name=f"phase_dil{i}")(h)
        y_loc = hk.Conv1D(channels, 3, rate=1, padding="SAME", name=f"phase_loc{i}")(h)
        gated = jax.nn.silu(y_frame) * jax.nn.sigmoid(y_loc)
        out = hk.Conv1D(hidden, 1, w_init=zeros, b_init=zeros, name=f"phase_out{i}")(gated)
        h = (h + out) * valid[..., None]
    return h


@register(TRUNKS, "gated_scan")
def _trunk_gated_scan(x, valid, cfg):
    """Differentiable 5'->3' dual scanning (stride-1) and reading-frame (stride-3) recurrence."""
    import haiku as hk
    import jax
    import jax.numpy as jnp

    hidden = int(cfg.get("hidden", 192))
    layers = int(cfg.get("layers", 2))
    zeros = hk.initializers.Constant(0.0)
    h = jax.nn.silu(hk.Conv1D(hidden, int(cfg.get("width", 7)), padding="SAME", name="scan_in")(x))
    h = h * valid[..., None]
    half = hidden // 2

    def _lin_scan(a, b):
        def combine(lhs, rhs):
            return lhs[0] * rhs[0], rhs[0] * lhs[1] + rhs[1]

        return jax.lax.associative_scan(combine, (a, b), axis=1)[1]

    for i in range(layers):
        norm = hk.LayerNorm(-1, create_scale=True, create_offset=True, name=f"scan{i}_ln")(h)
        gates = jax.nn.sigmoid(
            hk.Conv1D(hidden, 3, padding=((2, 0),), name=f"scan{i}_gate")(norm) + 1.5
        )
        vals = jax.nn.silu(hk.Conv1D(hidden, 3, padding=((2, 0),), name=f"scan{i}_val")(norm))
        gates = jnp.where(valid[..., None], gates, 0.0)
        vals = jnp.where(valid[..., None], vals, 0.0)

        # Stride-1 5'->3' scanning channels
        s1 = _lin_scan(gates[..., :half], vals[..., :half])

        # Stride-3 reading-frame-locked channels
        bsz, seqlen, _ = h.shape
        rem = (-seqlen) % 3
        pad_cfg = [(0, 0), (0, rem), (0, 0)]
        g3 = jnp.pad(gates[..., half:], pad_cfg).reshape(bsz, -1, 3, hidden - half)
        v3 = jnp.pad(vals[..., half:], pad_cfg).reshape(bsz, -1, 3, hidden - half)
        s3 = _lin_scan(g3, v3).reshape(bsz, -1, hidden - half)[:, :seqlen]

        merged = jnp.concatenate([s1, s3], axis=-1)
        proj = hk.Linear(hidden, w_init=zeros, b_init=zeros, name=f"scan{i}_out")(merged)
        h = (h + proj) * valid[..., None]
    return h


@register(TRUNKS, "brownian_ratchet")
def _trunk_brownian_ratchet(x, valid, cfg):
    """Bidirectional 43S Brownian sliding partition & eIF5B/eRF1 subunit-joining ratchet trunk."""
    import haiku as hk
    import jax
    import jax.numpy as jnp

    hidden = int(cfg.get("hidden", 256))
    channels = int(cfg.get("channels", max(64, hidden // 2)))
    rates = tuple(cfg.get("dilations", (3, 6, 12, 24, 48)))
    n_scan = 32
    zeros = hk.initializers.Constant(0.0)
    small_init = hk.initializers.TruncatedNormal(stddev=0.02)

    x_f = x.astype(jnp.float32)
    mask = valid[..., None].astype(jnp.float32)

    c_codon = hidden // 2
    c_kozak = hidden // 4
    c_chan = hidden - c_codon - c_kozak
    h_codon = jax.nn.silu(hk.Conv1D(c_codon, 3, padding="SAME", name="codon_in")(x_f))
    h_kozak = jax.nn.silu(hk.Conv1D(c_kozak, 9, padding="SAME", name="kozak_in")(x_f))
    h_chan = jax.nn.silu(hk.Conv1D(c_chan, 17, padding="SAME", name="chan_in")(x_f))
    h = jnp.concatenate([h_codon, h_kozak, h_chan], axis=-1) * mask

    def _lin_scan_op(left, right):
        a_l, b_l = left
        a_r, b_r = right
        return a_r * a_l, a_r * b_l + b_r

    def _sliding_ratchet_stage(h_in, stage_name: str):
        bsz, seq_len, width = h_in.shape
        z_well = hk.Conv1D(n_scan, 7, padding="SAME", with_bias=False, name=f"{stage_name}_well")(
            h_in
        )
        u_well = 2.5 * jnp.tanh(jax.nn.relu(z_well)) * mask
        lam_back = 1.0 + 5.0 * jax.nn.sigmoid(
            hk.get_parameter(
                f"{stage_name}_lam_back", (1, n_scan), init=hk.initializers.Constant(-0.4)
            )
        )
        lam_fwd = 2.0 + 8.0 * jax.nn.sigmoid(
            hk.get_parameter(
                f"{stage_name}_lam_fwd", (1, n_scan), init=hk.initializers.Constant(0.0)
            )
        )
        deltas = jnp.arange(-9, 10, dtype=jnp.float32)[:, None]
        decay = jnp.where(deltas < 0.0, jnp.abs(deltas) / lam_back, deltas / lam_fwd)
        k_slide = jnp.exp(-decay)
        k_slide = k_slide / jnp.sum(k_slide, axis=0, keepdims=True)
        k_dw = k_slide[:, None, :].astype(h_in.dtype)

        ex_u = (jnp.exp(u_well) - 1.0) * mask
        z_part = 1.0 + jax.lax.conv_general_dilated(
            ex_u,
            k_dw,
            window_strides=(1,),
            padding="SAME",
            dimension_numbers=("NWC", "WIO", "NWC"),
            feature_group_count=n_scan,
        )
        phi_slide = ((1.0 + ex_u) / jnp.maximum(z_part, 1e-6)) * mask

        shift_nt = min(14, seq_len)
        pad_ds = jnp.zeros((bsz, shift_nt, width), dtype=h_in.dtype)
        h_ds = jnp.concatenate([h_in[:, shift_nt:, :], pad_ds], axis=1)
        z_pore = hk.Conv1D(n_scan, 7, padding="SAME", with_bias=False, name=f"{stage_name}_pore")(
            h_ds
        )
        u_pore = jnp.tanh(jax.nn.relu(z_pore)) * mask
        alpha_dwell = jax.nn.softplus(
            hk.get_parameter(
                f"{stage_name}_alpha_dwell", (1, 1, n_scan), init=hk.initializers.Constant(-0.4)
            )
        )
        dwell_gain = 1.0 + alpha_dwell * u_pore

        z_cog = hk.Conv1D(n_scan, 3, padding="SAME", with_bias=False, name=f"{stage_name}_cog")(
            h_in
        )
        q_cog = jax.nn.relu(z_cog) * mask
        theta_mm = jax.nn.softplus(
            hk.get_parameter(
                f"{stage_name}_theta_mm", (1, 1, n_scan), init=hk.initializers.Constant(-0.8)
            )
        )
        alpha_ncog = jax.nn.sigmoid(
            hk.get_parameter(
                f"{stage_name}_alpha_ncog", (1, 1, n_scan), init=hk.initializers.Constant(0.0)
            )
        )
        z_ncog = hk.Conv1D(n_scan, 5, padding="SAME", with_bias=False, name=f"{stage_name}_ncog")(
            h_in
        )
        q_ncog = alpha_ncog * jax.nn.relu(z_ncog - theta_mm) * dwell_gain * mask

        k_60s = jax.nn.softplus(
            hk.get_parameter(
                f"{stage_name}_k_60s", (1, 1, n_scan), init=hk.initializers.Constant(0.2)
            )
        )
        r_48s = k_60s * phi_slide * (q_cog + q_ncog)
        p_commit = (0.86 * r_48s / (1.0 + r_48s)) * mask

        z_cand = hk.Conv1D(n_scan, 3, padding="SAME", with_bias=False, name=f"{stage_name}_cand")(
            h_in
        )
        c_cand = jax.nn.silu(z_cand) * phi_slide * dwell_gain * mask

        gamma_scan = jax.nn.sigmoid(
            hk.get_parameter(
                f"{stage_name}_gamma_scan", (1, 1, n_scan), init=hk.initializers.Constant(4.8)
            )
        )
        a_scan = jnp.where(mask > 0.5, gamma_scan * (1.0 - p_commit), 1.0)
        ones_1 = jnp.ones((bsz, 1, n_scan), dtype=h_in.dtype)
        zeros_1 = jnp.zeros((bsz, 1, n_scan), dtype=h_in.dtype)
        a_shift = jnp.concatenate([ones_1, a_scan[:, :-1, :]], axis=1)
        b_shift = jnp.concatenate([zeros_1, p_commit[:, :-1, :]], axis=1)
        _, d_occ = jax.lax.associative_scan(_lin_scan_op, (a_shift, b_shift), axis=1)
        d_occ = d_occ * mask

        sigma_occ = jax.nn.sigmoid(
            hk.get_parameter(
                f"{stage_name}_sigma_occ", (1, 1, n_scan), init=hk.initializers.Constant(1.0)
            )
        )
        s_prim = 1.0 - sigma_occ * d_occ
        j_prim = p_commit * s_prim * mask

        theta_rf = jax.nn.softplus(
            hk.get_parameter(
                f"{stage_name}_theta_rf", (1, 1, n_scan), init=hk.initializers.Constant(-0.9)
            )
        )
        z_rf = hk.Conv1D(n_scan, 5, padding="SAME", with_bias=False, name=f"{stage_name}_rf")(h_in)
        p_rf = 0.98 * jnp.tanh(jax.nn.relu(z_rf - theta_rf)) * mask
        gamma_elong = jax.nn.sigmoid(
            hk.get_parameter(
                f"{stage_name}_gamma_elong", (1, 1, n_scan), init=hk.initializers.Constant(4.8)
            )
        )
        a_elong = gamma_elong * (1.0 - p_rf) * mask

        pad_len = (3 - (seq_len % 3)) % 3
        if pad_len > 0:
            pad_e = jnp.zeros((bsz, pad_len, n_scan), dtype=h_in.dtype)
            a_pad = jnp.concatenate([a_elong, pad_e], axis=1)
            j_pad = jnp.concatenate([j_prim, pad_e], axis=1)
            prf_pad = jnp.concatenate([p_rf, pad_e], axis=1)
        else:
            a_pad, j_pad, prf_pad = a_elong, j_prim, p_rf

        n_codons = (seq_len + pad_len) // 3
        a_f = a_pad.reshape(bsz, n_codons, 3, n_scan)
        j_f = j_pad.reshape(bsz, n_codons, 3, n_scan)
        prf_f = prf_pad.reshape(bsz, n_codons, 3, n_scan)
        _, e_f = jax.lax.associative_scan(_lin_scan_op, (a_f, j_f), axis=1)
        rho_f = jnp.tanh(e_f)
        delta_frame_f = 1.5 * (rho_f - jnp.mean(rho_f, axis=2, keepdims=True))

        zeros_c1 = jnp.zeros((bsz, 1, 3, n_scan), dtype=h_in.dtype)
        rho_prev_f = jnp.concatenate([zeros_c1, rho_f[:, :-1, :, :]], axis=1)
        j_term_f = prf_f * rho_prev_f

        rho_80s = rho_f.reshape(bsz, seq_len + pad_len, n_scan)[:, :seq_len, :] * mask
        delta_frame = delta_frame_f.reshape(bsz, seq_len + pad_len, n_scan)[:, :seq_len, :] * mask
        j_term = j_term_f.reshape(bsz, seq_len + pad_len, n_scan)[:, :seq_len, :] * mask

        f_recycle = jax.nn.sigmoid(
            hk.get_parameter(
                f"{stage_name}_f_recycle", (1, 1, n_scan), init=hk.initializers.Constant(-0.4)
            )
        )
        gamma_rescan = jax.nn.sigmoid(
            hk.get_parameter(
                f"{stage_name}_gamma_rescan", (1, 1, n_scan), init=hk.initializers.Constant(4.2)
            )
        )
        a_resc = jnp.where(mask > 0.5, gamma_rescan * (1.0 - p_commit), 1.0)
        b_resc = f_recycle * j_term
        a_resc_s = jnp.concatenate([ones_1, a_resc[:, :-1, :]], axis=1)
        b_resc_s = jnp.concatenate([zeros_1, b_resc[:, :-1, :]], axis=1)
        _, r_pool = jax.lax.associative_scan(_lin_scan_op, (a_resc_s, b_resc_s), axis=1)
        r_surv = jnp.tanh(r_pool) * mask

        beta_reinit = jax.nn.sigmoid(
            hk.get_parameter(
                f"{stage_name}_beta_reinit", (1, 1, n_scan), init=hk.initializers.Constant(-0.5)
            )
        )
        s_tot = s_prim + beta_reinit * (1.0 - s_prim) * r_surv
        c_avail = c_cand * s_tot
        c_reinit = c_cand * (1.0 - s_prim) * r_surv
        j_tot = p_commit * s_tot * mask

        kin_feats = jnp.concatenate([c_avail, c_reinit, j_tot, rho_80s, delta_frame], axis=-1)
        dh = hk.Conv1D(width, 1, with_bias=False, w_init=small_init, name=f"{stage_name}_out")(
            kin_feats
        )
        return (h_in + dh) * mask

    mid_idx = max(0, len(rates) // 2)
    for i, rate in enumerate(rates):
        rate = int(rate)
        y_frame = hk.Conv1D(channels, 3, rate=rate, padding="SAME", name=f"phase_dil{i}")(h)
        y_loc = hk.Conv1D(channels, 3, rate=1, padding="SAME", name=f"phase_loc{i}")(h)
        gated = jax.nn.silu(y_frame) * jax.nn.sigmoid(y_loc)
        out = hk.Conv1D(hidden, 1, with_bias=False, w_init=zeros, name=f"phase_out{i}")(gated)
        h = (h + out) * mask
        if i == mid_idx:
            h = _sliding_ratchet_stage(h, "slide_ratchet_mid")

    h = _sliding_ratchet_stage(h, "slide_ratchet_out")
    return h


def apply_state_modulation(h, batch: Mapping, valid, cond_cfg: Mapping, name: str):
    """Apply FiLM, conditional LoRA, or coupled sliding-clamp/TC-dipole cell-state modulation."""
    import haiku as hk
    import jax
    import jax.numpy as jnp

    key = "state_reg" if cond_cfg.get("source", "regulators") == "regulators" else "state_all"
    z = batch[key].astype(jnp.float32)
    width = h.shape[-1]
    zeros = hk.initializers.Constant(0.0)
    kind = cond_cfg.get("kind", "film")
    if kind == "film":
        z_hid = int(cond_cfg.get("hidden", 64))
        scale = float(cond_cfg.get("scale", 1.0))
        zh = jax.nn.silu(hk.Linear(z_hid, name=f"{name}_z0")(z))
        gb = hk.Linear(2 * width, w_init=zeros, b_init=zeros, name=f"{name}_film")(zh)
        gamma, beta = jnp.split(gb, 2, axis=-1)
        mod = h * (1.0 + scale * jnp.tanh(gamma)[:, None, :]) + scale * beta[:, None, :]
        nl_init = hk.initializers.TruncatedNormal(stddev=0.02)
        nl_delta = hk.Linear(width, w_init=nl_init, b_init=zeros, name=f"{name}_nl")(
            jax.nn.silu(mod) - jax.nn.silu(h)
        )
        out = mod + nl_delta
    elif kind == "cond_dipole":
        gamma_phys = 0.40 * jax.nn.sigmoid(
            hk.get_parameter(
                f"{name}_gamma_phys", (1, z.shape[-1]), init=hk.initializers.Constant(-0.4)
            )
        )
        mu_pca = 3.5 * jnp.tanh(z / 3.5) + gamma_phys * jnp.tanh(1.25 * z)
        if "rna_tx" in batch:
            rna_tx = jnp.maximum(batch["rna_tx"].astype(jnp.float32), 0.0)
            delta_mu_rna = jnp.tanh(0.5 * (jnp.log1p(rna_tx[:, :1]) - jnp.log1p(rna_tx[:, 1:])))
        else:
            delta_mu_rna = jnp.zeros((z.shape[0], 1), dtype=jnp.float32)

        mu = jnp.concatenate([mu_pca, delta_mu_rna], axis=-1)
        n_inputs = mu.shape[-1]
        n_modes = int(cond_cfg.get("rank", 12))
        scale = float(cond_cfg.get("scale", 0.42))

        e0_grid = jnp.linspace(0.30, 3.10, n_modes)[None, :]
        k0_grid = jnp.exp(jnp.linspace(-1.15, 1.15, n_modes))[None, :]

        w_init = hk.initializers.TruncatedNormal(stddev=1.0 / math.sqrt(max(n_inputs, 1)))
        w_fid_raw = hk.get_parameter(f"{name}_w_fid", (n_inputs, n_modes), init=w_init)
        w_fid_unit = w_fid_raw / (jnp.linalg.norm(w_fid_raw, axis=0, keepdims=True) + 1e-6)
        w_tc_raw = hk.get_parameter(f"{name}_w_tc", (n_inputs, n_modes), init=w_init)
        w_tc_unit = w_tc_raw / (jnp.linalg.norm(w_tc_raw, axis=0, keepdims=True) + 1e-6)

        beta_fid = jax.nn.softplus(
            hk.get_parameter(
                f"{name}_beta_fid_raw", (1, n_modes), init=hk.initializers.Constant(-0.6)
            )
        )
        beta_tc = jax.nn.softplus(
            hk.get_parameter(
                f"{name}_beta_tc_raw", (1, n_modes), init=hk.initializers.Constant(-0.6)
            )
        )
        j_raw = hk.get_parameter(
            f"{name}_j_allostery", (n_modes, n_modes), init=hk.initializers.Constant(0.0)
        )
        j_sym = 0.5 * (j_raw + jnp.swapaxes(j_raw, 0, 1))
        off_diag = 1.0 - jnp.eye(n_modes, dtype=jnp.float32)
        j_coup = (1.6 / float(max(n_modes - 1, 1))) * jnp.tanh(j_sym) * off_diag

        dg_fid = jnp.clip(beta_fid * jnp.matmul(mu, w_fid_unit), -3.2, 3.2)
        dy_fid = jax.nn.sigmoid(dg_fid - e0_grid) - jax.nn.sigmoid(-e0_grid)
        dg_tc = jnp.clip(
            beta_tc * jnp.matmul(mu, w_tc_unit) + jnp.matmul(dy_fid, j_coup), -3.2, 3.2
        )
        k_tc_state = k0_grid * jnp.exp(dg_tc)
        dy_tc = k_tc_state / (1.0 + k_tc_state) - k0_grid / (1.0 + k0_grid)

        if "rna" in batch:
            rna_cov = jnp.maximum(batch["rna"].astype(jnp.float32), 0.0)
            if rna_cov.ndim == 3:
                rna_cov = rna_cov[..., 0]
            rna_valid = jnp.where(valid, rna_cov, 0.0)
            cum_rna = jnp.cumsum(rna_valid, axis=1)
            tot_rna = jnp.sum(rna_valid, axis=1, keepdims=True)
            frac_rna = cum_rna / (tot_rna + 1e-4)
            tss_active = frac_rna / (frac_rna + 0.025)
            cap_zone = tss_active * jnp.exp(-frac_rna / 0.09)
            trans_zone = tss_active * (frac_rna / 0.22) * jnp.exp(1.0 - frac_rna / 0.22)
            body_zone = tss_active * (1.0 - jnp.exp(-frac_rna / 0.25))
        else:
            pos = (
                jnp.maximum(batch["pos"].astype(jnp.float32), 0.0)
                if "pos" in batch
                else jnp.broadcast_to(
                    jnp.arange(h.shape[1], dtype=jnp.float32)[None, :], h.shape[:2]
                )
            )
            cap_zone = jnp.exp(-pos / 90.0)
            trans_zone = (pos / 220.0) * jnp.exp(1.0 - pos / 220.0)
            body_zone = 1.0 - jnp.exp(-pos / 250.0)

        leader_zone = jnp.clip(cap_zone + 0.5 * trans_zone, 0.0, 1.0)
        dipole_zone = leader_zone - body_zone

        kappa_fid = 0.60 * jnp.tanh(
            hk.get_parameter(
                f"{name}_kappa_fid", (1, 1, n_modes), init=hk.initializers.Constant(0.0)
            )
        )
        alpha_bulk = jax.nn.sigmoid(
            hk.get_parameter(
                f"{name}_alpha_bulk", (1, 1, n_modes), init=hk.initializers.Constant(-0.2)
            )
        )
        kappa_dipole = 0.85 * jnp.tanh(
            hk.get_parameter(
                f"{name}_kappa_dipole", (1, 1, n_modes), init=hk.initializers.Constant(0.0)
            )
        )
        env_fid = 1.0 + kappa_fid * dipole_zone[:, :, None]
        env_tc = alpha_bulk + kappa_dipole * dipole_zone[:, :, None]
        dy = dy_fid[:, None, :] * env_fid + dy_tc[:, None, :] * env_tc

        u_init = hk.initializers.TruncatedNormal(stddev=1.0 / math.sqrt(max(width, 1)))
        u_raw = hk.get_parameter(f"{name}_kr_u", (width, n_modes), init=u_init)
        u_unit = u_raw / (jnp.linalg.norm(u_raw, axis=0, keepdims=True) + 1e-6)
        v_raw = hk.get_parameter(
            f"{name}_kr_v", (n_modes, width), init=hk.initializers.TruncatedNormal(stddev=0.045)
        )
        w_diag = 0.50 * jnp.tanh(
            hk.get_parameter(
                f"{name}_kr_diag", (n_modes, width), init=hk.initializers.Constant(0.0)
            )
        )
        diag_gain = jnp.einsum("blm,mc->blc", dy, w_diag)
        lowrank_transfer = jnp.einsum("blc,cm,blm,md->bld", h, u_unit, dy, v_raw)
        out = h * (1.0 + scale * diag_gain) + scale * lowrank_transfer
    else:
        rank = int(cond_cfg.get("rank", 8))
        z_hid = int(cond_cfg.get("hidden", 32))
        scale = float(cond_cfg.get("scale", 0.35))
        z_rms = jnp.sqrt(jnp.mean(jnp.square(z), axis=-1, keepdims=True) + 1e-6)
        z_norm = z / z_rms
        if "rna_tx" in batch:
            rna_tx = jnp.maximum(batch["rna_tx"].astype(jnp.float32), 0.0)
            rna_ratio = jnp.log1p(rna_tx[:, :1]) - jnp.log1p(rna_tx[:, 1:])
        else:
            rna_ratio = jnp.zeros((z_norm.shape[0], 1), dtype=jnp.float32)
        z_in = jnp.concatenate([z_norm, rna_ratio], axis=-1)
        zh = jax.nn.silu(hk.Linear(z_hid, name=f"{name}_z0")(z_in))
        tn02 = hk.initializers.TruncatedNormal(stddev=0.02)
        tn05 = hk.initializers.TruncatedNormal(stddev=0.05)
        u_init = hk.initializers.TruncatedNormal(stddev=1.0 / math.sqrt(max(width, 1)))
        u_raw = hk.get_parameter(f"{name}_lora_u", (width, rank), init=u_init)
        u_colnorm = u_raw / (jnp.linalg.norm(u_raw, axis=0, keepdims=True) + 1e-6)
        v = hk.get_parameter(f"{name}_lora_v", (rank, width), init=tn05)
        gamma = jnp.tanh(hk.Linear(width, w_init=tn02, b_init=zeros, name=f"{name}_gamma")(zh))
        g = jnp.tanh(hk.Linear(rank, w_init=tn02, b_init=zeros, name=f"{name}_gate")(zh))
        out = h * (1.0 + scale * gamma[:, None, :]) + scale * jnp.einsum(
            "blc,cr,br,rd->bld", h, u_colnorm, g, v
        )
    return jnp.where(valid[..., None], out, 0.0)


def block_softmax(amount, logits, valid, block: int, offset: int = 0):
    """``(B, L)`` amount summed per block (grid at ``-offset``), spread by a masked softmax."""
    import jax
    import jax.numpy as jnp

    batch, length = amount.shape
    padded = -(-(length + offset) // block) * block
    pad = [(0, 0), (offset, padded - length - offset)]
    a = jnp.pad(jnp.where(valid, amount, 0.0), pad).reshape(batch, -1, block)
    lg = jnp.where(jnp.pad(valid, pad), jnp.pad(logits, pad), -1e30).reshape(batch, -1, block)
    out = a.sum(-1, keepdims=True) * jax.nn.softmax(lg, axis=-1)
    return out.reshape(batch, padded)[:, offset : offset + length]


@register(OUTPUTS, "softplus", 1)
def _output_softplus(p, valid, cfg):
    import jax
    import jax.numpy as jnp

    return jnp.where(valid, jax.nn.softplus(p[..., 0]), 0.0)


@register(OUTPUTS, "factorised", 2)
def _output_factorised(p, valid, cfg):
    import jax
    import jax.numpy as jnp

    amount = jax.nn.softplus(p[..., 0])
    logits = p[..., 1] / float(cfg.get("temperature", 1.0))
    block = cfg.get("block", 1024)
    if block == "crop":
        total = jnp.where(valid, amount, 0.0).sum(-1, keepdims=True)
        weights = jax.nn.softmax(jnp.where(valid, logits, -1e30), axis=-1)
        return jnp.where(valid, total * weights, 0.0)
    block = int(block)
    out = block_softmax(amount, logits, valid, block, 0)
    if cfg.get("two_grids", True):
        out = 0.5 * (out + block_softmax(amount, logits, valid, block, block // 2))
    return jnp.where(valid, out, 0.0)


def scan_probabilities(hazard_logits, valid):
    """``P(start at i) = h_i prod_{j<i} (1 - h_j)`` with ``h = sigmoid(logits)``, 5'->3'."""
    import jax
    import jax.numpy as jnp

    log_h = jnp.where(valid, jax.nn.log_sigmoid(hazard_logits), -jnp.inf)
    log_stay = jnp.where(valid, jax.nn.log_sigmoid(-hazard_logits), 0.0)
    before = jnp.cumsum(log_stay, axis=-1) - log_stay
    return jnp.where(valid, jnp.exp(log_h + before), 0.0)


@register(OUTPUTS, "hazard", 2)
def _output_hazard(p, valid, cfg):
    import jax
    import jax.numpy as jnp

    total = jnp.where(valid, jax.nn.softplus(p[..., 0]), 0.0).sum(-1, keepdims=True)
    return total * scan_probabilities(p[..., 1], valid)


def chx_log_ratios(chx, widths=(15, 45, 150), eps: float = 0.01):
    """``(B, L)`` sense CHX -> ``(B, L, len(widths))`` downstream/upstream log mean ratios."""
    import jax.numpy as jnp

    from tisiago.tracks.rna_features import strand_log_ratios

    both = jnp.stack([chx, chx], axis=-1)
    return strand_log_ratios(both, tuple(widths), eps)[..., : len(widths)]


FLUX_EPS = 1e-6
FLUX_STOP_BIAS = -4.0
DWELL_CODON_WIDTH = 6
TIS_LEAK_BIAS = -2.0


def flux_scan(init, stop, keep, bg, valid):
    """In-frame ribosome flux ``(B, L)`` by an associative scan over codons, 5'->3'.

    Per frame, ``f[k] = f[k-1] (1 - stop[k]) keep + init[k] + bg`` over codons ``k`` (nt
    ``3k + frame``). Padding (``~valid``) holds no flux and passes none on.
    """
    import jax
    import jax.numpy as jnp

    batch, length = init.shape
    pad = [(0, 0), (0, (-length) % 3)]
    a = jnp.pad(jnp.where(valid, (1.0 - stop) * keep, 0.0), pad).reshape(batch, -1, 3)
    b = jnp.pad(jnp.where(valid, init + bg, 0.0), pad).reshape(batch, -1, 3)

    def combine(x, y):
        return x[0] * y[0], y[0] * x[1] + y[1]

    _, flux = jax.lax.associative_scan(combine, (a, b), axis=1)
    return flux.reshape(batch, -1)[:, :length]


def frame_blur(x, weights):
    """``(B, L)`` convolved with odd-length ``weights`` centred (zero beyond the ends)."""
    import jax.numpy as jnp

    taps = weights.shape[0]
    half = taps // 2
    padded = jnp.pad(x, [(0, 0), (half, half)])
    length = x.shape[1]
    return sum(weights[j] * padded[:, j : j + length] for j in range(taps))


def codon_hazard(
    onehot, valid, channels: int, width: int = 3, layers: int = 1, init_scale: float = 0.0
):
    """Learned ``(B, L)`` termination logit from 1-bp local sequence context around each nt.

    With defaults ``(width=3, layers=1, init_scale=0.0)`` matches the legacy 3-mer conv exactly;
    wider ``width`` / ``layers >= 2`` / ``init_scale > 0`` enables gradient-rich learning of stop
    codons and 3' readthrough context without hard-coded ``STOP_CODES``.
    """
    import haiku as hk
    import jax

    if int(width) == 3 and int(layers) == 1:
        pad = ((0, 2),)
    else:
        left = max(0, (int(width) - 3) // 2)
        right = int(width) - 1 - left
        pad = ((left, right),)
    h = jax.nn.relu(hk.Conv1D(channels, int(width), padding=pad, name="chx_flux_codon")(onehot))
    for i in range(1, int(layers)):
        h = jax.nn.relu(hk.Conv1D(channels, 3, padding="SAME", name=f"chx_flux_codon_{i}")(h))
    w_init = (
        hk.initializers.Constant(0.0)
        if float(init_scale) == 0.0
        else hk.initializers.TruncatedNormal(stddev=float(init_scale))
    )
    zeros = hk.initializers.Constant(0.0)
    out = hk.Linear(1, w_init=w_init, b_init=zeros, name="chx_flux_codon_out")(h)
    return out[..., 0] * valid


def codon_dwell(onehot, valid, channels: int):
    """Learned ``(B, L)`` log dwell of the P- and A-site codons at each nt (nt i..i+5 -> MLP).

    Zero-initialised output, so a model with it starts equal to one without it.
    """
    import haiku as hk
    import jax

    zeros = hk.initializers.Constant(0.0)
    pad = ((0, DWELL_CODON_WIDTH - 1),)
    h = hk.Conv1D(channels, DWELL_CODON_WIDTH, padding=pad, name="chx_flux_dwell_codon")(onehot)
    out = hk.Linear(1, w_init=zeros, b_init=zeros, name="chx_flux_dwell_codon_out")(jax.nn.relu(h))
    return out[..., 0] * valid


def tis_leak(tis, chx, valid, init: float = 0.0):
    """``tis + lambda * chx * sum(tis) / sum(chx)`` per sample (the ratio gradient-stopped).

    ``lambda = softplus(r + TIS_LEAK_BIAS)``, ``r`` learned from ``init`` (0 -> 0.13): a share
    of the predicted elongation profile leaks into the initiation library, as ribosomes stalled
    at strong pauses that harringtonine does not release.
    """
    import haiku as hk
    import jax
    import jax.numpy as jnp

    raw = hk.get_parameter("tis_leak", (), init=hk.initializers.Constant(float(init)))
    lam = jax.nn.softplus(raw + TIS_LEAK_BIAS)
    tis_sum = jnp.where(valid, tis, 0.0).sum(-1, keepdims=True)
    chx_sum = jnp.where(valid, chx, 0.0).sum(-1, keepdims=True)
    scale = jax.lax.stop_gradient(tis_sum / (chx_sum + EPS))
    return jnp.where(valid, tis + lam * scale * chx, 0.0)


def stop_codon_starts(seq, valid):
    """``(B, L)`` bool: a sense stop codon (TAA / TAG / TGA) starts at nt ``i`` (N = no stop)."""
    import jax.numpy as jnp

    seq = seq.astype(jnp.int32)
    length = seq.shape[1]
    nxt = [jnp.pad(seq[:, j:], [(0, 0), (0, j)], constant_values=SEQ_N) for j in range(3)]
    ok = jnp.pad(valid, [(0, 0), (0, 2)])
    whole = ok[:, :length] & ok[:, 1 : length + 1] & ok[:, 2 : length + 2]
    hit = jnp.zeros(seq.shape, bool)
    for a, b, c in STOP_CODES:
        hit = hit | ((nxt[0] == a) & (nxt[1] == b) & (nxt[2] == c))
    return hit & whole


def stop_ended(seq, valid):
    """``(B, L)`` bool: the in-frame codon before nt ``i`` (nt ``i - 3``) is a stop codon.

    Used as a fixed termination: the ribosome sits on the stop codon (it keeps its flux) and
    none carries on to the next codon of that frame; out-of-frame stops are passed.
    """
    import jax.numpy as jnp

    starts = stop_codon_starts(seq, valid)
    return jnp.pad(starts, [(0, 0), (3, 0)])[:, : starts.shape[1]]


def flux_chx_output(
    p_chx, stop_logit, h_chx, tis, valid, cfg, chx_cfg, chx_fn, ended=None, onehot=None
):
    """CHX rate from the factorised CHX head ``p_chx`` and the in-frame flux of ``tis``.

    ``mode: logit`` adds ``beta log(flux_dwell + eps)`` to the within-block logits (``beta``
    learned from ``init_beta``); ``replace`` uses the normalised ``flux_dwell`` as the within-block
    profile. ``flux_dwell`` = :func:`flux_scan` (stop hazard ``sigmoid(stop_logit)``, learned
    processivity and background) blurred by a learned ``frame_kernel``-tap kernel, times a learned
    per-position dwell ``exp(d)``. ``ended`` (:func:`stop_ended`, ``stop_codons: fixed``) sets the
    hazard to 1 after in-frame stop codons; ``stop_logit`` None = no learned hazard.
    ``dwell_codon: {channels}`` adds :func:`codon_dwell` of ``onehot`` to the dwell ``d``.
    """
    import haiku as hk
    import jax
    import jax.numpy as jnp

    init = jax.lax.stop_gradient(tis) if cfg.get("stop_gradient_init", True) else tis
    if stop_logit is None:
        stop = jnp.zeros_like(tis)
    else:
        stop = jax.nn.sigmoid(stop_logit + FLUX_STOP_BIAS)
    if ended is not None:
        stop = jnp.where(ended, 1.0, stop)
    keep = jax.nn.sigmoid(hk.get_parameter("chx_flux_keep", (), init=hk.initializers.Constant(4.0)))
    bg = jax.nn.softplus(hk.get_parameter("chx_flux_bg", (), init=hk.initializers.Constant(-8.0)))
    flux = flux_scan(init, stop, keep, bg, valid)
    taps = int(cfg.get("frame_kernel", 3))
    centre = jnp.where(jnp.arange(taps) == taps // 2, 0.0, -6.0)
    kernel = hk.get_parameter("chx_flux_kernel", (taps,), init=lambda *_: centre)
    flux = frame_blur(flux, jax.nn.softmax(kernel))
    zeros = hk.initializers.Constant(0.0)
    dwell = hk.Linear(1, w_init=zeros, b_init=zeros, name="chx_flux_dwell")(h_chx)[..., 0]
    if cfg.get("dwell_codon"):
        dwell = dwell + codon_dwell(onehot, valid, int(cfg["dwell_codon"].get("channels", 32)))
    log_flux = jnp.log(jnp.where(valid, flux * jnp.exp(dwell), 0.0) + FLUX_EPS)
    mode = cfg.get("mode", "logit")
    if mode == "logit":
        beta = hk.get_parameter(
            "chx_flux_beta", (), init=hk.initializers.Constant(float(cfg.get("init_beta", 0.0)))
        )
        logits = p_chx[..., 1] + beta * log_flux
    else:
        logits = log_flux * float(chx_cfg.get("temperature", 1.0))
    return chx_fn(jnp.stack([p_chx[..., 0], logits], axis=-1), valid, chx_cfg)


def make_model(config: Mapping, ctx: Mapping, embed_proj: int | None = None):
    """Haiku ``forward(batch) -> (rate (B, L, 2) [TIS, CHX], aux)`` of ``config``.

    ``embed_proj``: ``batch["emb"]`` holds raw embeddings ``(B or 1, L, D)``, projected by a
    learned ``Linear(embed_proj)`` (module ``emb_proj``) and broadcast over the batch before the
    inputs are built (:mod:`txtrain`; in place of the cache PCA).
    """
    import haiku as hk
    import jax
    import jax.numpy as jnp

    model = config["model"]
    trunk = TRUNKS[model["trunk"]["kind"]]
    strands = 2 if model.get("strand_heads", True) else 1

    def head(h, strand, n, name):
        out = hk.Linear(n * strands, name=name)(h).astype(jnp.float32)
        out = out.reshape(*out.shape[:-1], strands, n)
        if strands == 1:
            return out[..., 0, :]
        return jnp.where((strand == 0)[:, None, None], out[..., 0, :], out[..., 1, :])

    def forward(batch):
        valid = batch["valid"]
        if embed_proj is not None:
            emb = hk.Linear(int(embed_proj), name="emb_proj")(batch["emb"].astype(jnp.float32))
            batch = {**batch, "emb": jnp.broadcast_to(emb, (*valid.shape, emb.shape[-1]))}
        x = jnp.concatenate([INPUTS[n](batch, ctx) for n in config["inputs"]], axis=-1)
        x = jnp.where(valid[..., None], x.astype(jnp.float32), 0.0)
        cond_cfg = model.get("conditioning")
        cond_where = cond_cfg.get("where", "trunk") if cond_cfg else None
        cond_tis_only = bool(cond_cfg.get("tis_only", False)) if cond_cfg else False
        h = trunk(x, valid, model["trunk"])
        if cond_cfg and cond_where in ("trunk", "both"):
            h = apply_state_modulation(h, batch, valid, cond_cfg, "cond_trunk")
        h_chx = h
        if model.get("split_trunk") or model.get("chx_trunk"):
            chx_cfg = model.get("chx_trunk") or model["trunk"]
            x_chx = x
            if model.get("chx_onehot"):
                oh_cfg = model["chx_onehot"]
                chx_seq = _onehot(batch)
                for i in range(int(oh_cfg.get("layers", 1))):
                    conv = hk.Conv1D(
                        int(oh_cfg.get("channels", 64)),
                        int(oh_cfg.get("width", 41)) if i == 0 else 3,
                        padding="SAME",
                        name=f"chx_onehot{i}",
                    )
                    chx_seq = jax.nn.relu(conv(chx_seq)) * valid[..., None]
                x_chx = jnp.concatenate([x, chx_seq], axis=-1)
            with hk.name_scope("chx_trunk"):
                h_chx = TRUNKS[chx_cfg["kind"]](x_chx, valid, chx_cfg)
            if cond_cfg and not cond_tis_only and cond_where in ("trunk", "both"):
                h_chx = apply_state_modulation(h_chx, batch, valid, cond_cfg, "cond_chx_trunk")
        if model.get("chx_context"):
            with hk.name_scope("chx_context"):
                cctx = model["chx_context"]
                h_chx = TRUNKS[cctx["kind"]](h_chx, valid, cctx)
        if cond_cfg and not cond_tis_only and cond_where in ("head", "both"):
            h_chx = apply_state_modulation(h_chx, batch, valid, cond_cfg, "cond_chx_head")
        n_chx, chx_fn = OUTPUTS[model["chx"]["kind"]]
        p_chx = head(h_chx, batch["strand"], n_chx, "chx_out")
        flux_cfg = model.get("chx_flux")
        chx = None if flux_cfg else chx_fn(p_chx, valid, model["chx"])
        tis_in = h
        seq_h = None
        seq_gate_h = None
        if model.get("tis_onehot"):
            oh_cfg = model["tis_onehot"]
            seq_h = _onehot(batch)
            for i in range(int(oh_cfg.get("layers", 1))):
                conv = hk.Conv1D(
                    int(oh_cfg.get("channels", 64)),
                    int(oh_cfg.get("width", 41)) if i == 0 else 3,
                    padding="SAME",
                    name=f"tis_onehot{i}",
                )
                seq_h = jax.nn.relu(conv(seq_h)) * valid[..., None]
            if oh_cfg.get("seq_gate", False):
                seq_gate_h = seq_h
            if oh_cfg.get("into", "head") == "context":
                tis_in, seq_h = jnp.concatenate([tis_in, seq_h], axis=-1), None
        if model.get("tis_exon"):
            tis_in = jnp.concatenate([tis_in, batch["exon"].astype(jnp.float32)], axis=-1)
        if model.get("tis_context"):
            with hk.name_scope("tis_context"):
                ctx_cfg = model["tis_context"]
                tis_in = TRUNKS[ctx_cfg["kind"]](tis_in, valid, ctx_cfg)
        if seq_h is not None:
            tis_in = jnp.concatenate([tis_in, seq_h], axis=-1)
        if cond_cfg and cond_where in ("head", "both"):
            tis_in = apply_state_modulation(tis_in, batch, valid, cond_cfg, "cond_tis_head")
        if model.get("chx_contrast"):
            ratios = chx_log_ratios(jax.lax.stop_gradient(chx))
            tis_in = jax.nn.relu(
                hk.Linear(128, name="tis_hidden")(jnp.concatenate([h, ratios], -1))
            )
        n_tis, tis_fn = OUTPUTS[model["tis"]["kind"]]
        p_tis = head(tis_in, batch["strand"], n_tis, "tis_out")
        if seq_gate_h is not None and n_tis >= 2:
            gate_logit = hk.Linear(1, name="tis_seq_gate")(seq_gate_h)[..., 0] + 2.0
            p_tis = jnp.stack(
                [p_tis[..., 0], p_tis[..., 1] + jax.nn.log_sigmoid(gate_logit)], axis=-1
            )
        if model.get("tis_sharpen") and n_tis >= 2:
            from tisiago.tracks.rna_features import box_mean

            sh_cfg = model["tis_sharpen"]
            sh_w = int(sh_cfg.get("width", 9))
            alpha = jax.nn.softplus(
                hk.get_parameter(
                    "tis_sharpen_alpha",
                    (),
                    init=hk.initializers.Constant(float(sh_cfg.get("init", 0.0))),
                )
            )
            local_bg = box_mean(p_tis[..., 1:2], sh_w)[..., 0]
            p_tis = jnp.stack([p_tis[..., 0], p_tis[..., 1] - alpha * local_bg], axis=-1)
        tis = tis_fn(p_tis, valid, model["tis"])
        log_r = hk.get_parameter("nb_log_r", (2,), init=hk.initializers.Constant(math.log(10.0)))
        if flux_cfg:
            stop_logit = None
            if flux_cfg.get("learned_hazard", True):
                stop_logit = head(h_chx, batch["strand"], 1, "chx_flux_stop")[..., 0]
                if flux_cfg.get("stop_onehot"):
                    so_cfg = flux_cfg["stop_onehot"]
                    stop_logit = stop_logit + codon_hazard(
                        _onehot(batch),
                        valid,
                        int(so_cfg.get("channels", 16)),
                        width=int(so_cfg.get("width", 3)),
                        layers=int(so_cfg.get("layers", 1)),
                        init_scale=float(so_cfg.get("init_scale", 0.0)),
                    )
            ended = None
            if flux_cfg.get("stop_codons") == "fixed":
                ended = stop_ended(batch["seq"], valid)
            chx = flux_chx_output(
                p_chx,
                stop_logit,
                h_chx,
                tis,
                valid,
                flux_cfg,
                model["chx"],
                chx_fn,
                ended,
                _onehot(batch) if flux_cfg.get("dwell_codon") else None,
            )
        if model.get("tis_leak"):
            tis = tis_leak(tis, chx, valid, float(model["tis_leak"].get("init", 0.0)))
        return jnp.stack([tis, chx], axis=-1), {"nb_log_r": log_r}

    return hk.without_apply_rng(hk.transform(forward))


def _xlogy(x, y):
    import jax.numpy as jnp

    return jnp.where(x > 0, x * jnp.log(jnp.maximum(y, EPS)), 0.0)


def _channels(loss: Mapping, default=LIBRARIES) -> tuple[int, ...]:
    return tuple(CHANNEL[lib] for lib in loss.get("libraries", default))


def _grouped(pred, target, mask, scope: str):
    """``(G, N, C)`` groups: the whole batch (``global``) or each sample (``sample``)."""
    if scope == "global":
        shape = (1, -1, pred.shape[-1])
        return pred.reshape(shape), target.reshape(shape), mask.reshape(shape)
    if scope in ("sample", "transcript"):
        return pred, target, mask
    raise ValueError(f"scope must be global or sample, not {scope!r}")


def _masked(pred, target, valid, channels):
    import jax.numpy as jnp

    idx = jnp.asarray(channels)
    mask = jnp.broadcast_to(valid[..., None], (*valid.shape, len(channels)))
    pred = jnp.where(mask, pred[..., idx].astype(jnp.float32), 0.0)
    target = jnp.where(mask, jnp.maximum(target[..., idx].astype(jnp.float32), 0.0), 0.0)
    return pred, target, mask


@register(LOSSES, "poisson")
def loss_poisson(pred, target, valid, aux, loss):
    """Poisson deviance of totals per group and channel, averaged (genomic ``poisson``)."""
    pred, target, mask = _masked(pred, target, valid, _channels(loss))
    pred, target, _ = _grouped(pred, target, mask, loss.get("scope", "global"))
    tp, tt = pred.sum(axis=1), target.sum(axis=1)
    return (2.0 * (tp - tt + _xlogy(tt, tt) - _xlogy(tt, tp))).mean()


@register(LOSSES, "multinomial")
def loss_multinomial(pred, target, valid, aux, loss):
    """Profile KL per group and channel, averaged; ``local``: counts-weighted per block."""
    scope = loss.get("scope", "global")
    channels = _channels(loss)
    if scope == "local":
        from tisiago.tracks.loss import local_multinomial

        count_power = float(loss.get("count_power", 1.0))
        target_power = float(loss.get("target_power", 1.0))
        offset = int(loss.get("offset", 0))  # block grid starts at crop position ``offset``
        pred, target, valid = pred[:, offset:], target[:, offset:], valid[:, offset:]
        if count_power != 1.0 or target_power != 1.0:
            return weighted_local_multinomial(
                pred,
                target,
                _full_mask(pred, valid),
                channels,
                int(loss.get("block", 1024)),
                count_power,
                target_power,
            )
        return local_multinomial(
            pred, target, _full_mask(pred, valid), channels, int(loss.get("block", 1024))
        )
    pred, target, mask = _masked(pred, target, valid, channels)
    pred, target, _ = _grouped(pred, target, mask, scope)
    tp, tt = pred.sum(axis=1), target.sum(axis=1)
    p_t = target / _floor(tt)[:, None, :]
    p_p = pred / _floor(tp)[:, None, :]
    return (_xlogy(p_t, p_t) - _xlogy(p_t, p_p)).sum(axis=1).mean()


def weighted_local_multinomial(
    pred,
    target,
    mask,
    channels: Sequence[int],
    block: int = 1024,
    count_power: float = 1.0,
    target_power: float = 1.0,
):
    """Local multinomial with block weights ``n ** count_power``, tempered observed profile.

    The observed profile is ``target ** target_power`` normalised; both powers 1 give exactly
    :func:`loss.local_multinomial` (counts-weighted).
    """
    import jax.numpy as jnp

    channels = tuple(int(c) for c in channels)
    length = (pred.shape[1] // block) * block
    if not channels or length == 0:
        return jnp.zeros((), jnp.float32)
    idx = jnp.asarray(channels)
    shape = (pred.shape[0], length // block, block, len(channels))
    keep = jnp.asarray(mask)[:, :length][..., idx]
    pred = jnp.where(keep, pred[:, :length][..., idx].astype(jnp.float32), 0.0).reshape(shape)
    target = target[:, :length][..., idx].astype(jnp.float32)
    target = jnp.where(keep, jnp.maximum(target, 0.0), 0.0).reshape(shape)
    n_target = target.sum(axis=2)
    tempered = jnp.where(target > 0, jnp.power(jnp.maximum(target, EPS), target_power), 0.0)
    p_target = tempered / jnp.maximum(tempered.sum(axis=2)[:, :, None, :], EPS)
    p_pred = pred / jnp.maximum(pred.sum(axis=2)[:, :, None, :], EPS)
    kl = (_xlogy(p_target, p_target) - _xlogy(p_target, p_pred)).sum(axis=2)
    has = n_target > 0
    w = jnp.where(has, jnp.power(jnp.maximum(n_target, EPS), count_power), 0.0)
    total = w.sum()
    return jnp.where(total > 0, (w * jnp.where(has, kl, 0.0)).sum() / jnp.maximum(total, EPS), 0.0)


def _full_mask(pred, valid):
    import jax.numpy as jnp

    return jnp.broadcast_to(valid[..., None], pred.shape)


def _floor(x):
    import jax.numpy as jnp

    return jnp.maximum(x, EPS)


@register(LOSSES, "frame")
def loss_frame(pred, target, valid, aux, loss):
    """Codon-phase KL on CHX (:func:`loss.codon_phase_multinomial`, the crop's own grid)."""
    from tisiago.tracks.loss import codon_phase_multinomial

    channels = _channels(loss, ("chx",))
    return codon_phase_multinomial(
        pred, target, _full_mask(pred, valid), channels, int(loss.get("block", 10))
    )


@register(LOSSES, "poisson_nt")
def loss_poisson_nt(pred, target, valid, aux, loss):
    """Per-nucleotide Poisson deviance summed over the batch / observed counts."""
    pred, target, _ = _masked(pred, target, valid, _channels(loss))
    dev = 2.0 * (pred - target + _xlogy(target, target) - _xlogy(target, pred))
    return dev.sum() / _floor(target.sum())


@register(LOSSES, "nb")
def loss_nb(pred, target, valid, aux, loss):
    """Per-nucleotide negative-binomial NLL (learned per-library dispersion) / observed counts."""
    import jax.numpy as jnp
    from jax.scipy.special import gammaln

    channels = _channels(loss)
    pred, target, mask = _masked(pred, target, valid, channels)
    r = jnp.exp(aux["nb_log_r"][jnp.asarray(channels)])
    mu = jnp.maximum(pred, EPS)
    nll = -(
        gammaln(target + r)
        - gammaln(r)
        - gammaln(target + 1.0)
        + r * (jnp.log(r) - jnp.log(r + mu))
        + target * (jnp.log(mu) - jnp.log(r + mu))
    )
    return jnp.where(mask, nll, 0.0).sum() / _floor(target.sum())


@register(LOSSES, "coupling")
def loss_coupling(pred, target, valid, aux, loss):
    """KL(normalised CHX rise || predicted TIS profile) per sample; CHX gradient-stopped.

    The rise is ``relu(log ratio)`` of the predicted CHX downstream vs upstream mean at
    ``width`` (default 45); samples without a rise contribute 0.
    """
    import jax
    import jax.numpy as jnp

    chx = jax.lax.stop_gradient(jnp.where(valid, pred[..., 1], 0.0))
    width = int(loss.get("width", 45))
    rise = jnp.where(valid, jax.nn.relu(chx_log_ratios(chx, (width,))[..., 0]), 0.0)
    tis = jnp.where(valid, pred[..., 0], 0.0)
    q = rise / _floor(rise.sum(-1, keepdims=True))
    p = tis / _floor(tis.sum(-1, keepdims=True))
    kl = (_xlogy(q, q) - _xlogy(q, p)).sum(-1)
    has = rise.sum(-1) > 0
    return jnp.where(has, kl, 0.0).sum() / jnp.maximum(has.sum(), 1)


def total_loss(pred, batch, aux, losses: Sequence[Mapping]) -> tuple:
    """``(sum of weight x term, {kind[_scope]_i: term})`` over the configured losses."""
    import jax.numpy as jnp

    target, valid = batch["target"], batch["valid"]
    total = jnp.zeros((), jnp.float32)
    parts = {}
    for i, loss in enumerate(losses):
        term = LOSSES[loss["kind"]](pred, target, valid, aux, loss)
        parts[f"{i}_{loss['kind']}"] = term
        total = total + float(loss.get("weight", 1.0)) * term
    return total, parts


def context_of(cache: TxCache) -> dict:
    """Static inputs of the components (PCA component scales)."""
    import jax.numpy as jnp

    pca = cache.path / "pca.npz"
    if pca.exists():
        std = np.sqrt(np.maximum(np.load(pca)["explained_variance"], 1e-12)).astype(np.float32)
    else:
        std = np.ones(cache.array(cache.index.shard.iloc[0], "emb").shape[1], np.float32)
    return {"emb_std": jnp.asarray(std)}


def _device_batch(batch: Mapping[str, np.ndarray]) -> dict:
    import jax.numpy as jnp

    return {k: jnp.asarray(v) for k, v in batch.items()}


def train(config: Mapping, cache: TxCache, log: Callable[[str], None] = print) -> tuple:
    """Train ``config`` on ``cache``; return ``(model, params, history, seconds)``."""
    import jax
    import optax

    t0 = time.time()
    ctx = context_of(cache)
    model = make_model(config, ctx)
    if config["data"].get("preload"):
        keys = ("emb", "rna", "tis", "chx")
        shards = cache.rows("train").shard.unique()
        if len(shards) and all(cache.has(sh, "seq") for sh in shards):
            keys += ("seq",)
        cache.preload("train", keys)
        log(f"preloaded the train split ({time.time() - t0:.0f}s)")
    sampler = Sampler(cache, config)
    tcfg = config["train"]
    steps = int(tcfg["steps"])
    first = sampler.batch()
    params = model.init(jax.random.PRNGKey(int(config["seed"])), _device_batch(first))
    schedule = optax.warmup_cosine_decay_schedule(
        0.0,
        float(tcfg["lr"]),
        int(tcfg["warmup"]),
        max(steps, int(tcfg["warmup"]) + 1),
        float(tcfg["lr"]) * 0.01,
    )
    opt = optax.chain(
        optax.clip_by_global_norm(float(tcfg["clip"])),
        optax.adamw(schedule, weight_decay=float(tcfg["weight_decay"])),
    )
    opt_state = opt.init(params)
    losses = config["losses"]

    def objective(params, batch):
        pred, aux = model.apply(params, batch)
        return total_loss(pred, batch, aux, losses)

    @jax.jit
    def step(params, opt_state, batch):
        (loss, parts), grads = jax.value_and_grad(objective, has_aux=True)(params, batch)
        updates, opt_state = opt.update(grads, opt_state, params)
        return optax.apply_updates(params, updates), opt_state, loss, parts

    history = []
    every = max(1, int(tcfg.get("log_every", 100)))
    running = []
    batches = prefetched(sampler.batch, max(steps - 1, 0))
    for i in range(steps):
        batch = first if i == 0 else next(batches)
        params, opt_state, loss, parts = step(params, opt_state, _device_batch(batch))
        running.append(loss)
        if (i + 1) % every == 0 or i + 1 == steps:
            record = {
                "step": i + 1,
                "loss": float(np.mean([float(v) for v in running])),
                **{k: float(v) for k, v in parts.items()},
                "seconds": time.time() - t0,
            }
            if not np.isfinite(record["loss"]):
                raise FloatingPointError(f"non-finite loss at step {i + 1}: {record}")
            history.append(record)
            running = []
            log(json.dumps(record))
    return model, params, history, time.time() - t0


def bucket_length(length: int, min_bucket: int, max_length: int) -> int:
    """Smallest power-of-two multiple of ``min_bucket`` >= ``length``, capped at ``max_length``."""
    size = int(min_bucket)
    while size < length and size < max_length:
        size *= 2
    return min(size, int(max_length))


def predict_rows(
    apply: Callable,
    cache: TxCache,
    rows: pd.DataFrame,
    conditions: Sequence[str],
    min_bucket: int = 4096,
    max_length: int = 32768,
) -> dict[str, np.ndarray]:
    """Per transcript ``(len(conditions), L, 2)`` predictions, full length (chunks past max)."""
    out = {}
    for row in rows.itertuples():
        length = int(row.length)
        pred = np.zeros((len(conditions), length, 2), np.float32)
        for start in range(0, length, max_length):
            n = min(max_length, length - start)
            size = bucket_length(n, min_bucket, max_length)
            examples = [crop_example(cache, row, c, start, size) for c in conditions]
            batch = stack_examples(examples, [row] * len(conditions))
            pred[:, start : start + n] = np.asarray(apply(_device_batch(batch)))[:, :n]
        out[row.transcript_id] = pred
    return out


class _Span:
    """The part of :class:`scorecard.Unit` that :func:`scorecard.library_rows` reads."""

    def __init__(self, cds_start: int, cds_end: int):
        self.cds_range = (int(cds_start), int(cds_end))


def site_profiles(vector: np.ndarray, positions: Sequence[int]) -> np.ndarray:
    """``(n, 2 * FLANK + 1)`` values around each mRNA position (zero past the ends)."""
    padded = np.concatenate([np.zeros(FLANK), np.asarray(vector, float), np.zeros(FLANK)])
    return (
        np.stack([padded[p : p + 2 * FLANK + 1] for p in positions])
        if len(positions)
        else (np.zeros((0, 2 * FLANK + 1)))
    )


def peak_summary(profiles: np.ndarray) -> dict[str, float]:
    """Meta share at the start nt and per-site argmax at the start, over positive profiles."""
    keep = profiles.sum(1) > 0
    if not keep.any():
        return {"meta_share": float("nan"), "argmax0": float("nan"), "sites": 0}
    prof = profiles[keep]
    norm = prof / prof.sum(1, keepdims=True)
    return {
        "meta_share": float(norm.mean(0)[FLANK]),
        "argmax0": float((prof.argmax(1) == FLANK).mean()),
        "sites": int(keep.sum()),
    }


def start_classes(codons: Sequence[str]) -> np.ndarray:
    """Start class of each real call by its codon: ``atg`` or ``nc`` (any other codon)."""
    return np.array(["atg" if str(c).upper() == "ATG" else "nc" for c in codons], dtype=object)


def class_peak_summary(profiles: np.ndarray, classes: np.ndarray) -> dict[str, float]:
    """:func:`peak_summary` per start class, keys ``meta_share_<cls>`` / ``argmax0_<cls>``."""
    out = {}
    for cls in START_CLASSES:
        summary = peak_summary(profiles[classes == cls])
        out[f"meta_share_{cls}"] = summary["meta_share"]
        out[f"argmax0_{cls}"] = summary["argmax0"]
        out[f"sites_{cls}"] = summary["sites"]
    return out


def site_hits(profiles: np.ndarray, tolerance: int = 1) -> np.ndarray:
    """Per site: profile positive and its argmax within ``tolerance`` nt of the centre."""
    if not len(profiles):
        return np.zeros(0, bool)
    return (profiles.sum(1) > 0) & (np.abs(profiles.argmax(1) - FLANK) <= tolerance)


def exon_regions(positions: Sequence[int], first_junction: int | None) -> np.ndarray:
    """``first`` for mRNA positions in the 5'-most exon (before the first junction), else later."""
    pos = np.asarray(positions, int)
    if first_junction is None:
        return np.full(len(pos), "first", dtype=object)
    return np.where(pos < int(first_junction), "first", "later").astype(object)


def rep_summary(
    pred: np.ndarray,
    rep1: np.ndarray,
    rep2: np.ndarray,
    classes: np.ndarray,
    regions: np.ndarray,
    in_cds: np.ndarray | None = None,
) -> dict[str, float]:
    """Reproducible-start hit rates of ``pred`` vs replicate 1, conditioned on replicate 2.

    Keys ``rep_{hit,ref,ratio,n}_<cls><region>`` (region ``""``, ``_first``, ``_later``) and
    ``rep_both_<cls>`` (P(pred hit | both replicates hit)). With ``in_cds`` (per site: in frame
    inside the annotated CDS, past its start; metrics only), the same keys with suffix
    ``_incds`` (pause-like sites) and ``_outcds`` (the rest).
    """
    hit_p, hit_1, hit_2 = site_hits(pred), site_hits(rep1), site_hits(rep2)
    parts = [("", None)]
    if in_cds is not None:
        cds = np.asarray(in_cds, bool)
        parts += [(CDS_PARTS[0], cds), (CDS_PARTS[1], ~cds)]
    out = {}
    for cls in START_CLASSES:
        for part, mask in parts:
            for region in EXON_REGIONS:
                sel = (classes == cls) & hit_2
                if region:
                    sel &= regions == region[1:]
                if mask is not None:
                    sel &= mask
                n = int(sel.sum())
                hit = float(hit_p[sel].mean()) if n else float("nan")
                ref = float(hit_1[sel].mean()) if n else float("nan")
                key = f"{cls}{region}{part}"
                out[f"rep_hit_{key}"] = hit
                out[f"rep_ref_{key}"] = ref
                out[f"rep_ratio_{key}"] = hit / ref if n and ref > 0 else float("nan")
                out[f"rep_n_{key}"] = n
        both = (classes == cls) & hit_1 & hit_2
        out[f"rep_both_{cls}"] = float(hit_p[both].mean()) if both.any() else float("nan")
    return out


def in_cds_frame(positions: Sequence[int], cds_start: int, cds_end: int) -> np.ndarray:
    """Per mRNA position: in frame with the annotated CDS and inside it past its start codon."""
    pos = np.asarray(positions, int)
    return (pos > int(cds_start)) & (pos < int(cds_end)) & ((pos - int(cds_start)) % 3 == 0)


def peak_heights(vector: np.ndarray, flank: int = PAUSE_FLANK) -> np.ndarray:
    """Per nt: value over the mean of its ``+-flank`` nt window (zero past the ends; 0 if empty)."""
    x = np.asarray(vector, np.float64)
    width = 2 * flank + 1
    csum = np.concatenate([[0.0], np.cumsum(np.concatenate([np.zeros(flank), x, np.zeros(flank)]))])
    mean = (csum[width:] - csum[:-width]) / width
    return np.divide(x, mean, out=np.zeros_like(x), where=mean > 0)


def chx_pause_summary(
    preds: Sequence[np.ndarray] | None,
    rep1: Sequence[np.ndarray],
    rep2: Sequence[np.ndarray],
    cds: Sequence[tuple[int, int]],
    seed: int = 0,
) -> dict[str, float]:
    """CHX pause peaks: predicted vs replicate peak height at replicate-2 codon peaks.

    Peaks: nt inside each annotated CDS, more than ``PAUSE_FLANK`` nt from its start and end,
    where replicate 2 has ``>= PAUSE_MIN_READS`` reads and a peak height (:func:`peak_heights`)
    ``>= PAUSE_MIN_HEIGHT``. ``chx_pause_ref`` = mean replicate-1 height there (the replicate
    level, selected on replicate 2 only); ``chx_pause_pred`` = mean height of the prediction
    drawn multinomially at each transcript's replicate-1 read count (fixed ``seed``; depth
    matched; ``preds`` None = replicate 1 itself); ``chx_pause_ratio`` = pred / ref;
    ``chx_pause_n`` peaks.
    """
    rng = np.random.default_rng(seed)
    pred_sum = ref_sum = 0.0
    n = 0
    for i, (r1, r2) in enumerate(zip(rep1, rep2, strict=True)):
        lo, hi = int(cds[i][0]) + PAUSE_FLANK, int(cds[i][1]) - PAUSE_FLANK
        if hi <= lo:
            continue
        r2 = np.asarray(r2, np.float64)
        peak = (r2[lo:hi] >= PAUSE_MIN_READS) & (peak_heights(r2)[lo:hi] >= PAUSE_MIN_HEIGHT)
        if not peak.any():
            continue
        r1 = np.asarray(r1, np.float64)
        if preds is None:
            draw = r1
        else:
            p = np.clip(np.asarray(preds[i], np.float64), 0.0, None)
            reads = int(round(r1.sum()))
            draw = rng.multinomial(reads, p / p.sum()) if reads and p.sum() > 0 else 0.0 * p
        pred_sum += float(peak_heights(draw)[lo:hi][peak].sum())
        ref_sum += float(peak_heights(r1)[lo:hi][peak].sum())
        n += int(peak.sum())
    pred = pred_sum / n if n else float("nan")
    ref = ref_sum / n if n else float("nan")
    return {
        "chx_pause_pred": pred,
        "chx_pause_ref": ref,
        "chx_pause_ratio": pred / ref if n and ref > 0 else float("nan"),
        "chx_pause_n": n,
    }


def orf_stop(seq: np.ndarray, start: int) -> int:
    """End (exclusive) of the ORF from ``start``: its first in-frame stop, else the last codon."""
    seq = np.asarray(seq)
    for i in range(int(start), len(seq) - 2, 3):
        if (int(seq[i]), int(seq[i + 1]), int(seq[i + 2])) in STOP_CODES:
            return i + 3
    return int(start) + (len(seq) - int(start)) // 3 * 3


def orf_frame(chx: np.ndarray, start: int, stop: int) -> float:
    """In-frame share of ``chx`` over ``[start, stop)`` (NaN without signal)."""
    orf = np.asarray(chx[start:stop], np.float64)
    total = orf.sum()
    return float(orf[0::3].sum() / total) if total > 0 else float("nan")


def utr5_summary(
    pred: np.ndarray,
    rep1: np.ndarray,
    rep2: np.ndarray,
    utr5: np.ndarray,
    frames: np.ndarray,
) -> dict[str, float]:
    """5'UTR starts: reproducible TIS hit rate vs replicate 1 and CHX frame in their ORFs.

    ``pred``/``rep1``/``rep2`` are TIS site profiles, ``utr5`` marks Ribo-TISH 5'UTR starts and
    ``frames`` is each site's ORF in-frame CHX share for this source (NaN when not scored).
    Keys ``utr5_tis_rep_{hit,ref,ratio,n}`` (conditioned on replicate 2, as
    :func:`rep_summary`) and ``utr5_orf_{frame,framed,n}`` (mean share, share > 0.5).
    """
    hit_p, hit_1, hit_2 = site_hits(pred), site_hits(rep1), site_hits(rep2)
    sel = np.asarray(utr5, bool) & hit_2
    n = int(sel.sum())
    hit = float(hit_p[sel].mean()) if n else float("nan")
    ref = float(hit_1[sel].mean()) if n else float("nan")
    scored = np.asarray(utr5, bool) & np.isfinite(frames)
    return {
        "utr5_tis_rep_hit": hit,
        "utr5_tis_rep_ref": ref,
        "utr5_tis_rep_ratio": hit / ref if n and ref > 0 else float("nan"),
        "utr5_tis_rep_n": n,
        "utr5_orf_frame": float(frames[scored].mean()) if scored.any() else float("nan"),
        "utr5_orf_framed": float((frames[scored] > 0.5).mean()) if scored.any() else float("nan"),
        "utr5_orf_n": int(scored.sum()),
    }


def sharp_summary(profiles: np.ndarray, classes: np.ndarray, utr5: np.ndarray) -> dict:
    """TIS peak sharpness in +-``SHARP_FLANK`` nt per start class (``atg``, ``nc``, ``utr5``).

    Per site with signal in the window: share of the window's mass at the start nt (mean over
    sites, ``sharp_share15_<cls>``) and argmax at the start (``sharp_argmax15_<cls>``);
    ``sharp_n_<cls>`` sites. ``utr5`` marks 5'UTR starts (either codon class).
    """
    lo = FLANK - SHARP_FLANK
    window = np.asarray(profiles, np.float64)[:, lo : FLANK + SHARP_FLANK + 1]
    total = window.sum(1) if len(window) else np.zeros(0)
    keep = total > 0
    out = {}
    for cls in SHARP_CLASSES:
        sel = keep & (np.asarray(utr5, bool) if cls == "utr5" else classes == cls)
        n = int(sel.sum())
        win = window[sel]
        out[f"sharp_share15_{cls}"] = (
            float((win[:, SHARP_FLANK] / total[sel]).mean()) if n else float("nan")
        )
        out[f"sharp_argmax15_{cls}"] = (
            float((win.argmax(1) == SHARP_FLANK).mean()) if n else float("nan")
        )
        out[f"sharp_n_{cls}"] = n
    return out


def top_share(vector: np.ndarray, fraction: float = TOP_FRACTION) -> float:
    """Share of ``vector``'s mass in its top ``fraction`` positions (at least one); NaN if 0."""
    values = np.asarray(vector, np.float64)
    total = values.sum()
    if not len(values) or total <= 0:
        return float("nan")
    k = max(1, int(math.ceil(fraction * len(values))))
    return float(np.partition(values, len(values) - k)[len(values) - k :].sum() / total)


def peakiness_summary(
    real: Sequence[np.ndarray],
    pred: Sequence[np.ndarray] | None = None,
    min_reads: float = TOP_MIN_READS,
    seed: int = 0,
) -> dict[str, float]:
    """Whole-transcript TIS peakiness: mean share of TIS mass in the top 1% positions.

    Over transcripts with ``>= min_reads`` real TIS reads. ``top1`` is the source's own value
    (``real`` when ``pred`` is None); ``top1_resampled`` is ``pred`` sampled (multinomial, fixed
    ``seed``) at each transcript's real read count, so predicted and real peakiness share the
    counting noise of a real library; ``top1_n`` transcripts.
    """
    rng = np.random.default_rng(seed)
    own, resampled = [], []
    for i, r in enumerate(real):
        n = float(np.asarray(r, np.float64).sum())
        if n < min_reads:
            continue
        if pred is None:
            own.append(top_share(r))
            continue
        p = np.clip(np.asarray(pred[i], np.float64), 0.0, None)
        own.append(top_share(p))
        if p.sum() > 0:
            draw = rng.multinomial(int(round(n)), p / p.sum())
            resampled.append(top_share(draw))
    return {
        "top1": float(np.nanmean(own)) if own else float("nan"),
        "top1_resampled": float(np.nanmean(resampled)) if resampled else float("nan"),
        "top1_n": len(own),
    }


def score_predictions(
    cache: TxCache,
    sources: Mapping[str, Mapping[str, np.ndarray]],
    conditions: Sequence[str],
    heldout: Sequence[str] = (),
    min_reads: float = MIN_READS,
    min_frame_reads: float = MIN_FRAME_READS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Scorecard rows and TIS peak rows of each source on the val transcripts.

    ``sources[name][transcript_id]`` is ``(len(cache.conditions), L, 2)`` TIS, CHX in cache
    condition order. Returns ``(scorecard long table, peak table)``.
    """
    val = cache.rows("val")
    rows, peaks = [], []
    for condition in conditions:
        k = cache.condition_index(condition)
        units = val[val[f"expressed_{condition}"].to_numpy(bool)]
        spans = [_Span(r.cds_start, r.cds_end) for r in units.itertuples()]
        reps = {lib: {} for lib in LIBRARIES}
        seqs = []
        for row in units.itertuples():
            lo, hi = int(row.offset), int(row.offset) + int(row.length)
            has_seq = cache.has(row.shard, "seq")
            seqs.append(np.asarray(cache.array(row.shard, "seq")[lo:hi]) if has_seq else None)
            for lib in LIBRARIES:
                arr = np.asarray(cache.array(row.shard, lib)[k, lo:hi], np.float64)
                reps[lib].setdefault("rep1", []).append(arr[:, 0])
                reps[lib].setdefault("rep2", []).append(arr[:, 1])
                reps[lib].setdefault("pooled", []).append(arr[:, 2])
        for c, lib in enumerate(LIBRARIES):
            vectors = {"rep1": reps[lib]["rep1"], "rep2": reps[lib]["rep2"]}
            for name, preds in sources.items():
                vectors[name] = [
                    np.asarray(preds[t][k, :, c], np.float64) for t in units.transcript_id
                ]
            for item in library_rows(spans, vectors, lib, min_reads, min_frame_reads):
                rows.append({"condition": condition, "heldout": condition in heldout, **item})
        if cache.sites is None:
            continue
        cds_of = {r.transcript_id: (int(r.cds_start), int(r.cds_end)) for r in units.itertuples()}
        cds_spans = [cds_of[t] for t in units.transcript_id]
        pause = {
            name: chx_pause_summary(
                None
                if name == "real"
                else [np.asarray(sources[name][t][k, :, 1]) for t in units.transcript_id],
                reps["chx"]["rep1"],
                reps["chx"]["rep2"],
                cds_spans,
            )
            for name in ("real", *sources)
        }
        sites = cache.sites[cache.sites.condition == condition]
        sites = sites[sites.transcript_id.isin(set(units.transcript_id))]
        index = {t: i for i, t in enumerate(units.transcript_id)}
        first_junction = {
            r.transcript_id: (int(r.junctions[0]) if len(r.junctions) else None)
            for r in units.itertuples()
        }
        real, preds, classes = [], {name: [] for name in sources}, []
        rep1, rep2, regions, in_cds = [], [], [], []
        utr5, frames = [], {name: [] for name in ("real", *sources)}
        for tid, group in sites.groupby("transcript_id", sort=False):
            pos = group.tx_pos.to_numpy(int)
            is_utr5 = group.tistype.astype(str).str.startswith(UTR5_TYPE).to_numpy()
            utr5.append(is_utr5)
            seq, chx = seqs[index[tid]], reps["chx"]["pooled"][index[tid]]
            stops = [
                orf_stop(seq, p) if u and seq is not None else -1
                for p, u in zip(pos, is_utr5, strict=True)
            ]
            ok = [
                st > p and chx[p:st].sum() >= UTR5_MIN_ORF_READS
                for p, st in zip(pos, stops, strict=True)
            ]
            for name in frames:
                vec = chx if name == "real" else sources[name][tid][k, :, 1]
                frames[name].append(
                    np.array(
                        [
                            orf_frame(vec, p, st) if good else np.nan
                            for p, st, good in zip(pos, stops, ok, strict=True)
                        ],
                        np.float64,
                    )
                )
            real.append(site_profiles(reps["tis"]["pooled"][index[tid]], pos))
            rep1.append(site_profiles(reps["tis"]["rep1"][index[tid]], pos))
            rep2.append(site_profiles(reps["tis"]["rep2"][index[tid]], pos))
            regions.append(exon_regions(pos, first_junction[tid]))
            in_cds.append(in_cds_frame(pos, *cds_of[tid]))
            classes.append(start_classes(group.codon))
            for name, src in sources.items():
                preds[name].append(site_profiles(src[tid][k, :, 0], pos))
        if not real:
            continue
        real_p = np.concatenate(real)
        keep = real_p.sum(1) > 0
        cls = np.concatenate(classes)[keep]
        r1, r2 = np.concatenate(rep1)[keep], np.concatenate(rep2)[keep]
        region = np.concatenate(regions)[keep]
        cds_site = np.concatenate(in_cds)[keep]
        is_utr5 = np.concatenate(utr5)[keep]
        frame = {name: np.concatenate(parts)[keep] for name, parts in frames.items()}
        peaks.append(
            {
                "condition": condition,
                "source": "real",
                **peak_summary(real_p[keep]),
                **class_peak_summary(real_p[keep], cls),
                **rep_summary(r1, r1, r2, cls, region, cds_site),
                **utr5_summary(r1, r1, r2, is_utr5, frame["real"]),
                **sharp_summary(real_p[keep], cls, is_utr5),
                **peakiness_summary(reps["tis"]["pooled"]),
                **pause["real"],
            }
        )
        for name, parts in preds.items():
            prof = np.concatenate(parts)[keep]
            peaks.append(
                {
                    "condition": condition,
                    "source": name,
                    **peak_summary(prof),
                    **class_peak_summary(prof, cls),
                    **rep_summary(prof, r1, r2, cls, region, cds_site),
                    **utr5_summary(prof, r1, r2, is_utr5, frame[name]),
                    **sharp_summary(prof, cls, is_utr5),
                    **peakiness_summary(
                        reps["tis"]["pooled"],
                        [np.asarray(sources[name][t][k, :, 0]) for t in units.transcript_id],
                    ),
                    **pause[name],
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(peaks)


def ckpt_predictions(cache: TxCache) -> dict[str, np.ndarray] | None:
    """The checkpoint's own val predictions from ``ckpt.npy`` (None when not cached)."""
    val = cache.rows("val")
    if val.empty or not all(cache.has(s, "ckpt") for s in val.shard.unique()):
        return None
    out = {}
    for row in val.itertuples():
        lo = int(row.offset)
        out[row.transcript_id] = np.asarray(
            cache.array(row.shard, "ckpt")[:, lo : lo + int(row.length)], np.float32
        )
    return out


def result_columns(conditions: Sequence[str]) -> list[str]:
    """Wide results row: identity, timing, primary, then per condition x library x scale."""
    cols = [
        "config_hash",
        "name",
        "timestamp",
        "git_commit",
        "cache",
        "heldout",
        "steps",
        "final_loss",
        "train_seconds",
        "eval_seconds",
        "runtime_seconds",
        "primary",
    ]
    for c in conditions:
        for lib in LIBRARIES:
            cols += [f"{c}_{lib}_{scale}" for scale in SCALES]
            if lib == "chx":
                cols.append(f"{c}_chx_{FRAME}")
        cols += [f"{c}_tis_peak_meta", f"{c}_tis_peak_argmax0"]
    cols.append("primary2")
    for c in conditions:
        for suffix in ("", "_real"):
            cols += [
                f"{c}_tis_peak_{stat}_{cls}{suffix}"
                for stat in ("meta", "argmax0")
                for cls in START_CLASSES
            ]
    cols.append("primary3")
    for c in conditions:
        for cls in START_CLASSES:
            cols += [
                f"{c}_tis_rep_{stat}_{cls}{region}" for region in EXON_REGIONS for stat in REP_STATS
            ]
            cols.append(f"{c}_tis_rep_both_{cls}")
    for c in conditions:
        cols += [f"{c}_utr5_{stat}" for stat in UTR5_STATS]
    for c in conditions:
        for cls in SHARP_CLASSES:
            cols += [
                f"{c}_tis_sharp_{stat}_{cls}{suffix}"
                for suffix in ("", "_real")
                for stat in SHARP_STATS
            ]
            cols.append(f"{c}_tis_sharp_n_{cls}")
        cols += [f"{c}_tis_{stat}" for stat in ("top1", "top1_resampled", "top1_real", "top1_n")]
    for c in conditions:
        for cls in START_CLASSES:
            cols += [
                f"{c}_tis_rep_{stat}_{cls}{region}{part}"
                for part in CDS_PARTS
                for region in EXON_REGIONS
                for stat in REP_STATS
            ]
        cols += [f"{c}_chx_pause_{stat}" for stat in PAUSE_STATS]
    return cols


def results_row(
    meta: Mapping,
    table: pd.DataFrame,
    peaks: pd.DataFrame,
    conditions: Sequence[str],
    source: str = "model",
) -> dict:
    """One wide results row (percent of replicate; ``frame`` and peaks as values) for ``source``.

    ``primary`` is the mean of the first held-out condition's TIS codon and nt percent.
    """
    row = {col: float("nan") for col in result_columns(conditions)}
    row.update({k: v for k, v in meta.items() if k in row})
    part = table[table.source == source] if len(table) else table
    for r in part.itertuples():
        key = f"{r.condition}_{r.library}_{r.scale}"
        if key in row:
            row[key] = float(r.value if r.scale == FRAME else r.percent)
    if len(peaks):
        for r in peaks[peaks.source == source].itertuples():
            row[f"{r.condition}_tis_peak_meta"] = r.meta_share
            row[f"{r.condition}_tis_peak_argmax0"] = r.argmax0
        for src, suffix in ((source, ""), ("real", "_real")):
            for r in peaks[peaks.source == src].to_dict(orient="records"):
                for cls in START_CLASSES:
                    for stat, key in (("meta", "meta_share"), ("argmax0", "argmax0")):
                        col = f"{r['condition']}_tis_peak_{stat}_{cls}{suffix}"
                        if col in row:
                            row[col] = float(r.get(f"{key}_{cls}", float("nan")))
        for r in peaks[peaks.source == source].to_dict(orient="records"):
            for key, value in r.items():
                col = f"{r['condition']}_tis_{key}"
                if key.startswith("rep_") and col in row:
                    row[col] = float(value)
                if key.startswith(("utr5_", "chx_pause_")) and f"{r['condition']}_{key}" in row:
                    row[f"{r['condition']}_{key}"] = float(value)
        for src, suffix in ((source, ""), ("real", "_real")):
            for r in peaks[peaks.source == src].to_dict(orient="records"):
                for cls in SHARP_CLASSES:
                    for stat in SHARP_STATS:
                        col = f"{r['condition']}_tis_sharp_{stat}_{cls}{suffix}"
                        if col in row:
                            row[col] = float(r.get(f"sharp_{stat}_{cls}", float("nan")))
                    col = f"{r['condition']}_tis_sharp_n_{cls}"
                    if src == source and col in row:
                        row[col] = float(r.get(f"sharp_n_{cls}", float("nan")))
                keys = ("top1", "top1_resampled", "top1_n") if src == source else ("top1",)
                for key in keys:
                    col = f"{r['condition']}_tis_{key}{suffix}"
                    if col in row:
                        row[col] = float(r.get(key, float("nan")))
        for r in peaks[peaks.source == "real"].to_dict(orient="records"):
            for stat in ("orf_frame", "orf_framed"):
                col = f"{r['condition']}_utr5_{stat}_real"
                if col in row:
                    row[col] = float(r.get(f"utr5_{stat}", float("nan")))
    heldout = list(meta.get("heldout_list") or [])
    if heldout:
        values = [row.get(f"{heldout[0]}_tis_{s}", float("nan")) for s in PRIMARY_SCALES]
        row["primary"] = float(np.mean(values))
        row["primary2"] = primary2(row, heldout[0])
        row["primary3"] = primary3(row, heldout[0])
    return row


def primary2(row: Mapping, condition: str) -> float:
    """Phase-2 primary: mean of TIS nt % and near-cognate argmax-at-start % of real (cap 100)."""
    real = row.get(f"{condition}_tis_peak_argmax0_nc_real", float("nan"))
    pred = row.get(f"{condition}_tis_peak_argmax0_nc", float("nan"))
    nc = min(100.0, 100.0 * pred / real) if real and np.isfinite(real) else float("nan")
    return float(np.mean([row.get(f"{condition}_tis_nt", float("nan")), nc]))


def primary3(row: Mapping, condition: str) -> float:
    """Phase-3 primary: mean of TIS nt % and ``100 x min(1, rep_hit_nc / rep_ref_nc)``."""
    hit = row.get(f"{condition}_tis_rep_hit_nc", float("nan"))
    ref = row.get(f"{condition}_tis_rep_ref_nc", float("nan"))
    nc = 100.0 * min(1.0, hit / ref) if ref and np.isfinite(ref) else float("nan")
    return float(np.mean([row.get(f"{condition}_tis_nt", float("nan")), nc]))


def append_result(path: str | Path, row: Mapping, columns: Sequence[str]) -> None:
    """Append ``row`` to a TSV with header ``columns`` (created if absent; must match).

    A file whose header is a strict prefix of ``columns`` (columns added since) is first
    rewritten with the full header, its earlier rows padded with ``nan``.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size:
        with open(path) as handle:
            header = handle.readline().rstrip("\n").split("\t")
        if len(header) < len(columns) and header == list(columns)[: len(header)]:
            _extend_header(path, list(columns), len(header))
            header = list(columns)
        if header != list(columns):
            raise ValueError(f"{path} has a different header; use a new results file")
        prefix = ""
    else:
        prefix = "\t".join(columns) + "\n"

    def fmt(value):
        if isinstance(value, float):
            return "nan" if not np.isfinite(value) else f"{value:.6g}"
        return str(value)

    with open(path, "a") as handle:
        handle.write(prefix + "\t".join(fmt(row.get(c, float("nan"))) for c in columns) + "\n")


def _extend_header(path: Path, columns: list[str], old: int) -> None:
    """Rewrite ``path`` with header ``columns``, padding each row's last ``len - old`` fields."""
    pad = "\t".join(["nan"] * (len(columns) - old))
    with open(path) as handle:
        lines = handle.read().splitlines()
    body = [line + "\t" + pad for line in lines[1:] if line]
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text("\n".join(["\t".join(columns), *body]) + "\n")
    os.replace(tmp, path)


def _git_commit() -> str | None:
    import subprocess

    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip() or None


def _write_json(path: Path, payload: Mapping) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str) + "\n")
    os.replace(tmp, path)


EXPORT_MANIFEST = "predict_tracks.json"


def export_bigwigs(
    cache: TxCache,
    preds: Mapping[str, np.ndarray],
    conditions: Sequence[str],
    out_dir: str | Path,
    tracks_dir: str | Path | None = None,
    split: str = "val",
    meta: Mapping | None = None,
) -> dict[str, dict]:
    """Write transcript-space predictions as genomic float bigWigs (predict_tracks layout).

    ``preds[transcript_id]`` is ``(len(cache.conditions), L, 2)`` sense TIS, CHX (as
    :func:`predict_rows`). Writes ``<out_dir>/<C>/{tis,chx}_pooled.{plus,minus}.bw`` for each
    of ``conditions``: the sense prediction at every exonic position of the ``split``'s MANE
    transcripts on that transcript's strand, minus strand in the Ribo-TISH convention
    (canonical + ``RIBOTISH_MINUS_SHIFT``); no entry (= 0) elsewhere. A genomic position shared
    by two transcripts on one strand keeps the first in index order. Chromosome sizes come from
    the real pooled tracks; ``<out_dir>/<C>/predict_tracks.json`` records provenance and totals.
    """
    import pyBigWig

    from tisiago.tracks.predict_tracks import chrom_sizes_of, pooled_prefix, strand_shift
    from tisiago.tracks.targets import STRAND_FILES
    from tisiago.tracks.track_io import track_prefix
    from tisiago.tracks.txcache import unit_of

    tracks_dir = Path(tracks_dir or cache.config.get("tracks_dir", "data/tracks/tracks"))
    rows = cache.rows(split)
    missing = sorted(set(rows.transcript_id) - set(preds))
    if missing:
        raise ValueError(f"no predictions for {len(missing)} {split} transcripts")
    coords: dict[str, list] = {"+": [], "-": []}
    for i, row in enumerate(rows.itertuples()):
        unit = unit_of(row)
        coords[unit.strand].append((row.chrom, np.asarray(unit.positions, np.int64), i))
    manifests = {}
    for condition in conditions:
        k = cache.condition_index(condition)
        sizes = chrom_sizes_of(f"{track_prefix(tracks_dir, condition, 'tis', 'pooled')}.plus.bw")
        size_of = dict(sizes)
        files, totals = {}, {}
        for c, library in enumerate(LIBRARIES):
            prefix = pooled_prefix(out_dir, condition, library)
            prefix.parent.mkdir(parents=True, exist_ok=True)
            totals[library] = 0.0
            for strand, suffix in STRAND_FILES.items():
                per_chrom: dict[str, tuple[list, list, list]] = {}
                for chrom, positions, order in coords[strand]:
                    values = np.asarray(preds[rows.transcript_id.iloc[order]][k, :, c], np.float64)
                    entry = per_chrom.setdefault(chrom, ([], [], []))
                    entry[0].append(positions + strand_shift(strand))
                    entry[1].append(values)
                    entry[2].append(np.full(len(positions), order))
                path = prefix.with_name(f"{prefix.name}.{suffix}.bw")
                files.setdefault(library, {})[strand] = path.name
                bw = pyBigWig.open(str(path), "w")
                bw.addHeader(sizes)
                try:
                    for chrom, _ in sizes:
                        if chrom not in per_chrom:
                            continue
                        pos = np.concatenate(per_chrom[chrom][0])
                        val = np.concatenate(per_chrom[chrom][1])
                        rank = np.concatenate(per_chrom[chrom][2])
                        sort = np.lexsort((rank, pos))
                        pos, val = pos[sort], val[sort]
                        first = np.ones(len(pos), bool)
                        first[1:] = pos[1:] != pos[:-1]
                        keep = first & (pos >= 0) & (pos < size_of[chrom])
                        if keep.any():
                            bw.addEntries(
                                chrom,
                                pos[keep].tolist(),
                                values=val[keep].tolist(),
                                span=1,
                            )
                            totals[library] += float(val[keep].sum())
                finally:
                    bw.close()
        manifest = {
            **(meta or {}),
            "condition": condition,
            "source": "fastloop",
            "mode": "float",
            "layout": "pooled",
            "split": split,
            "files": files,
            "cache": str(cache.path),
            "windows_dir": cache.config.get("windows_dir"),
            "tracks_dir": str(tracks_dir),
            "transcripts": int(len(rows)),
            "region": "MANE exons of the cached split (0 elsewhere)",
            "written_totals": totals,
        }
        _write_json(Path(out_dir) / condition / EXPORT_MANIFEST, manifest)
        manifests[condition] = manifest
    return manifests


def save_params(params, path: str | Path) -> None:
    """Haiku ``params`` as ``<module>/<name>`` arrays in one ``.npz``."""
    flat = {f"{m}/{n}": np.asarray(v) for m, sub in params.items() for n, v in sub.items()}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **flat)


def load_params(path: str | Path) -> dict:
    """Inverse of :func:`save_params`."""
    import jax.numpy as jnp

    out: dict[str, dict] = {}
    with np.load(path) as data:
        for key in data.files:
            module, name = key.rsplit("/", 1)
            out.setdefault(module, {})[name] = jnp.asarray(data[key])
    return out


def run_config(
    config: Mapping,
    cache: TxCache,
    results: str | Path,
    runs_dir: str | Path,
    log: Callable[[str], None] = print,
    export_dir: str | Path | None = None,
    export_conditions: Sequence[str] | None = None,
) -> dict:
    """Train, predict the val transcripts, score, append the results row, write the JSON.

    With ``export_dir``, also write ``<export_dir>/<name>/`` val bigWigs of
    ``export_conditions`` (default the held-out ones; :func:`export_bigwigs`) and
    ``params.npz`` + ``config.json``.
    """
    import jax

    t0 = time.time()
    digest = config_hash(config)
    model, params, history, train_seconds = train(config, cache, log)
    t1 = time.time()
    conditions = cache.conditions

    @jax.jit
    def apply(batch):
        return model.apply(params, batch)[0]

    ecfg = config["eval"]
    preds = predict_rows(
        apply, cache, cache.rows("val"), conditions, ecfg["min_bucket"], ecfg["max_length"]
    )
    sources = {"model": preds}
    ckpt = ckpt_predictions(cache)
    if ckpt is not None:
        sources["ckpt"] = ckpt
    table, peaks = score_predictions(cache, sources, conditions, config["heldout"])
    eval_seconds = time.time() - t1
    meta = {
        "config_hash": digest,
        "name": config["name"],
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "git_commit": _git_commit(),
        "cache": str(cache.path),
        "heldout": ",".join(config["heldout"]),
        "heldout_list": list(config["heldout"]),
        "steps": int(config["train"]["steps"]),
        "final_loss": history[-1]["loss"] if history else float("nan"),
        "train_seconds": train_seconds,
        "eval_seconds": eval_seconds,
        "runtime_seconds": time.time() - t0,
    }
    columns = result_columns(conditions)
    row = results_row(meta, table, peaks, conditions)
    append_result(results, row, columns)
    record = {
        "meta": meta,
        "config": config,
        "history": history,
        "row": row,
        "reference_row": results_row(meta, table, peaks, conditions, "ckpt")
        if ckpt is not None
        else None,
        "scorecard": table.to_dict(orient="records"),
        "peaks": peaks.to_dict(orient="records"),
    }
    _write_json(Path(runs_dir) / f"{config['name']}-{digest}.json", record)
    if export_dir is not None:
        dest = Path(export_dir) / config["name"]
        save_params(params, dest / "params.npz")
        _write_json(dest / "config.json", {"config": config, "config_hash": digest})
        export_bigwigs(
            cache,
            preds,
            list(export_conditions or config["heldout"]),
            dest,
            meta={"name": config["name"], "config_hash": digest, "primary3": row["primary3"]},
        )
        log(f"exported {config['name']} val tracks to {dest}")
    log(
        f"{config['name']} ({digest}): primary {row['primary']:.1f}, "
        f"primary3 {row['primary3']:.1f}, "
        f"train {train_seconds:.0f}s, eval {eval_seconds:.0f}s"
    )
    return record


def reference_record(cache: TxCache, heldout: Sequence[str]) -> dict:
    """Fast-loop scores of the checkpoint's own predictions (``ckpt.npy``)."""
    ckpt = ckpt_predictions(cache)
    if ckpt is None:
        raise ValueError(f"{cache.path} has no ckpt.npy for its val shards")
    t0 = time.time()
    table, peaks = score_predictions(cache, {"ckpt": ckpt}, cache.conditions, heldout)
    meta = {
        "config_hash": "checkpoint",
        "name": f"ckpt:{cache.config.get('checkpoint')}",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "git_commit": _git_commit(),
        "cache": str(cache.path),
        "heldout": ",".join(heldout),
        "heldout_list": list(heldout),
        "eval_seconds": time.time() - t0,
    }
    row = results_row(meta, table, peaks, cache.conditions, "ckpt")
    return {
        "meta": meta,
        "row": row,
        "scorecard": table.to_dict(orient="records"),
        "peaks": peaks.to_dict(orient="records"),
    }


MAIN_RESULTS = Path("data/tracks/fastloop/results.tsv")
MAIN_RUNS = Path("data/tracks/fastloop/runs")
TEST_RESULTS = Path("data/tracks/fastloop/results_test.tsv")
TEST_RUNS = Path("data/tracks/fastloop/runs_test")


class SplitView:
    """A :class:`TxCache` whose ``rows("val")`` are ``split``'s rows (val scorer on ``split``)."""

    def __init__(self, cache: TxCache, split: str):
        """Wrap ``cache``; every other attribute is the cache's own."""
        self._cache, self.split = cache, split

    def rows(self, split: str) -> pd.DataFrame:
        """Index rows of ``split`` (``val`` -> the viewed split)."""
        return self._cache.rows(self.split if split == "val" else split)

    def __getattr__(self, name):
        """Every other attribute is the wrapped cache's."""
        return getattr(self._cache, name)


def load_export(export: str | Path) -> tuple[dict, dict]:
    """``(config, params)`` saved by :func:`run_config` under ``<export_dir>/<name>/``.

    The config is the exact training config (not re-merged into :data:`DEFAULTS`); its hash
    must equal the saved one.
    """
    export = Path(export)
    payload = json.loads((export / "config.json").read_text())
    config = payload["config"]
    resolve_config(config)  # registry check only
    if config_hash(config) != payload["config_hash"]:
        raise ValueError(f"{export}: config hash {config_hash(config)} != saved")
    return config, load_params(export / "params.npz")


def param_shapes(params) -> dict[str, tuple[int, ...]]:
    """``{"<module>/<name>": shape}`` of a Haiku parameter tree."""
    return {f"{m}/{n}": tuple(np.shape(v)) for m, sub in params.items() for n, v in sub.items()}


def rebuild_model(config: Mapping, cache: TxCache, params, split: str):
    """:func:`make_model` of ``config``; raises unless ``params`` has exactly its tree."""
    import jax

    model = make_model(config, context_of(cache))
    rows = cache.rows(split)
    if rows.empty:
        raise ValueError(f"{cache.path} has no {split} transcripts")
    row = next(rows.itertuples())
    ecfg = config["eval"]
    size = bucket_length(
        min(int(row.length), int(ecfg["max_length"])),
        int(ecfg["min_bucket"]),
        int(ecfg["max_length"]),
    )
    batch = stack_examples([crop_example(cache, row, cache.conditions[0], 0, size)], [row])
    expected = param_shapes(model.init(jax.random.PRNGKey(0), _device_batch(batch)))
    got = param_shapes(params)
    if expected != got:
        missing = sorted(set(expected) - set(got))
        extra = sorted(set(got) - set(expected))
        shapes = sorted(k for k in set(expected) & set(got) if expected[k] != got[k])
        raise ValueError(
            f"params do not match the config's model: missing {missing}, extra {extra}, "
            f"shape mismatch {shapes}"
        )
    return model


def check_pca(cache: TxCache, train_cache: str | Path | None) -> None:
    """Raise if ``cache``'s ``pca.npz`` differs from the training cache's (when that exists)."""
    if train_cache is None:
        return
    train_pca, own = Path(train_cache) / "pca.npz", cache.path / "pca.npz"
    if not train_pca.exists():
        return
    if not own.exists() or train_pca.read_bytes() != own.read_bytes():
        raise ValueError(f"{own} is not the training cache's {train_pca} (embedding inputs differ)")


def predict_export(
    export: str | Path,
    cache: TxCache,
    split: str = "test",
    results: str | Path = TEST_RESULTS,
    runs_dir: str | Path = TEST_RUNS,
    export_dir: str | Path | None = None,
    export_conditions: Sequence[str] | None = None,
    i_am_final: bool = False,
    log: Callable[[str], None] = print,
) -> dict:
    """Score a saved head on ``split`` of ``cache`` without training (module docstring)."""
    import jax

    if split not in ("val", "test"):
        raise ValueError(f"split must be val or test, not {split!r}")
    if split == "test":
        if not i_am_final:
            raise PermissionError("split test reads the held-out chromosomes; pass i_am_final")
        if cache.config.get("split") != "test":
            raise ValueError(f"{cache.path} is not a test cache (txcache --test)")
    results = Path(results)
    if results.name == MAIN_RESULTS.name or results.resolve() == MAIN_RESULTS.resolve():
        raise ValueError(f"{results}: predictions never go to the main results.tsv")
    t0 = time.time()
    config, params = load_export(export)
    digest = config_hash(config)
    check_pca(cache, config.get("cache"))
    model = rebuild_model(config, cache, params, split)

    @jax.jit
    def apply(batch):
        return model.apply(params, batch)[0]

    ecfg = config["eval"]
    conditions = cache.conditions
    preds = predict_rows(
        apply, cache, cache.rows(split), conditions, ecfg["min_bucket"], ecfg["max_length"]
    )
    view = SplitView(cache, split)
    sources = {"model": preds}
    ckpt = ckpt_predictions(view)
    if ckpt is not None:
        sources["ckpt"] = ckpt
    table, peaks = score_predictions(view, sources, conditions, config["heldout"])
    meta = {
        "config_hash": digest,
        "name": config["name"],
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "git_commit": _git_commit(),
        "cache": str(cache.path),
        "heldout": ",".join(config["heldout"]),
        "heldout_list": list(config["heldout"]),
        "steps": int(config["train"]["steps"]),
        "eval_seconds": time.time() - t0,
        "runtime_seconds": time.time() - t0,
        "split": split,
        "export": str(export),
        "train_cache": config.get("cache"),
    }
    columns = result_columns(conditions)
    row = results_row(meta, table, peaks, conditions)
    append_result(results, row, columns)
    record = {
        "meta": meta,
        "config": config,
        "row": row,
        "reference_row": results_row(meta, table, peaks, conditions, "ckpt")
        if ckpt is not None
        else None,
        "scorecard": table.to_dict(orient="records"),
        "peaks": peaks.to_dict(orient="records"),
    }
    _write_json(Path(runs_dir) / f"{config['name']}-{digest}-{split}.json", record)
    if export_dir is not None:
        dest = Path(export_dir) / config["name"]
        export_bigwigs(
            cache,
            preds,
            list(export_conditions or config["heldout"]),
            dest,
            split=split,
            meta={"name": config["name"], "config_hash": digest, "primary3": row["primary3"]},
        )
        log(f"exported {config['name']} {split} tracks to {dest}")
    log(f"{config['name']} ({digest}) on {split}: primary3 {row['primary3']:.1f}")
    return record


def build_parser() -> argparse.ArgumentParser:
    """CLI parser."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("configs", nargs="*", type=Path, help="YAML / JSON config files")
    ap.add_argument(
        "--results",
        type=Path,
        default=None,
        help=f"default {MAIN_RESULTS} ({TEST_RESULTS} with --predict)",
    )
    ap.add_argument(
        "--runs-dir",
        type=Path,
        default=None,
        help=f"default {MAIN_RUNS} ({TEST_RUNS} with --predict)",
    )
    ap.add_argument("--cache", type=Path, default=None, help="override every config's cache")
    ap.add_argument("--steps", type=int, default=None, help="override train.steps (smoke)")
    ap.add_argument(
        "--export-dir",
        type=Path,
        default=None,
        help="write <dir>/<name>/ val genomic float bigWigs + params (export_bigwigs)",
    )
    ap.add_argument(
        "--export-conditions",
        nargs="+",
        default=None,
        help="conditions to export (default: the config's held-out ones)",
    )
    ap.add_argument(
        "--reference",
        action="store_true",
        help="score the cache's checkpoint predictions (ckpt.npy) and write <runs-dir>/ckpt.json",
    )
    ap.add_argument(
        "--predict",
        type=Path,
        default=None,
        help="<export_dir>/<name> (params.npz + config.json): score it on --split of --cache",
    )
    ap.add_argument("--split", choices=("val", "test"), default="test", help="with --predict")
    ap.add_argument("--i-am-final", action="store_true", help="required for --split test")
    return ap


def main() -> None:
    """CLI: run each config in turn (one results row each)."""
    ap = build_parser()
    args = ap.parse_args()
    if args.predict is not None:
        if args.configs or args.reference:
            ap.error("--predict takes no config files and no --reference")
        if args.cache is None:
            ap.error("--predict needs --cache")
        if args.split == "test" and not args.i_am_final:
            ap.error("--split test reads the held-out chromosomes; pass --i-am-final to confirm")
        predict_export(
            args.predict,
            TxCache(args.cache),
            args.split,
            args.results or TEST_RESULTS,
            args.runs_dir or TEST_RUNS,
            args.export_dir,
            args.export_conditions,
            i_am_final=args.i_am_final,
            log=lambda s: print(s, flush=True),
        )
        return
    args.results = args.results or MAIN_RESULTS
    args.runs_dir = args.runs_dir or MAIN_RUNS
    if not args.configs and not args.reference:
        ap.error("give config files or --reference")
    caches: dict[str, TxCache] = {}

    def cache_of(path) -> TxCache:
        key = str(path)
        if key not in caches:
            caches[key] = TxCache(path)
        return caches[key]

    if args.reference:
        cache = cache_of(args.cache or DEFAULTS["cache"])
        record = reference_record(cache, DEFAULTS["heldout"])
        _write_json(args.runs_dir / "ckpt_reference.json", record)
        print(json.dumps(record["row"], indent=2, default=str), flush=True)
    configs = [load_config(p) for p in args.configs]
    for config in configs:
        if args.cache:
            config["cache"] = str(args.cache)
        if args.steps is not None:
            config["train"]["steps"] = args.steps
        print(f"== {config['name']} ({config_hash(config)})", flush=True)
        run_config(
            config,
            cache_of(config["cache"]),
            args.results,
            args.runs_dir,
            log=lambda s: print(s, flush=True),
            export_dir=args.export_dir,
            export_conditions=args.export_conditions,
        )


if __name__ == "__main__":
    main()
