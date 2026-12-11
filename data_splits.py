#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
data_splits.py -- C-GCD protocol constants and index splits.

This is the only piece of the old `pipeline.py` that the current pipeline needs.
Everything else in that file belonged to the abandoned CPPNet/MCR2 branch and
pulled in modules (model.CPP_model, model.sink_distance, loss.*) that are not
part of this project, which made the package unimportable.

Pure numpy: no torch, no sklearn, no project-local imports.
"""
import numpy as np

# Standard C-GCD protocol: one labeled base session + 5 continual sessions.
#   base            number of initially labeled classes
#   increment       new classes introduced per continual session
#   per_base_label  labeled training images per base class in session 0
#   num_novel_inc   training images per newly introduced class, per session
#   num_known_inc   replayed images per already-seen class, per session
# Values follow VB-CGCD's dataloader (num_labeled // base, num_novel_inc, num_known_inc).
DATASET_CFG = {
    "cifar100":     dict(base=50,  increment=10, n_sessions=5,
                         per_base_label=400,  num_novel_inc=400,  num_known_inc=25),
    "imagenet100":  dict(base=50,  increment=10, n_sessions=5,
                         per_base_label=1000, num_novel_inc=1000, num_known_inc=60),
    "tinyimagenet": dict(base=100, increment=20, n_sessions=5,
                         per_base_label=400,  num_novel_inc=400,  num_known_inc=25),
    "cub200":       dict(base=100, increment=20, n_sessions=5,
                         per_base_label=25,   num_novel_inc=25,   num_known_inc=5),
}


def build_splits(y_train, y_test, cfg, split_seed=0):
    """Index splits faithful to VB-CGCD's StrictPerClassIncrementalLoader.

    - class order = ascending label, so the base set is classes 0..base-1;
    - base labeled = FIRST per_base_label samples of each base class in file order,
      the remainder joins the unlabeled carry pool;
    - session t: novel = FIRST num_novel_inc samples of each new class (file order),
      leftovers join the pool; known carry = num_known_inc samples per ALREADY-SEEN
      class drawn at random from the pool and removed from it;
    - test = official test split, cumulative over seen classes, 100% of each class.

    Only the known-carry sampling consumes the RNG; the labeled and novel selections
    are deterministic, so `split_seed` does not change the class partition.

    Note on a deliberate deviation: VB-CGCD's `_sample_known_instance` returns the
    un-pruned pool, so replayed samples can be drawn again in later sessions. Here the
    pool shrinks. Set `keep_pool=True` to reproduce VB-CGCD's behaviour exactly.

    Returns (base_label_idx, session_idx[T], test_cum_idx[T+1]).
    """
    return _build(y_train, y_test, cfg, split_seed, keep_pool=cfg.get("keep_pool", False))


def _build(y_train, y_test, cfg, split_seed, keep_pool):
    rng = np.random.RandomState(split_seed)
    y_train = np.asarray(y_train).astype(int)
    y_test = np.asarray(y_test).astype(int)
    classes = sorted(np.unique(y_train).tolist())
    base, inc, T = cfg["base"], cfg["increment"], cfg["n_sessions"]
    pbl, nnovel, nknown = cfg["per_base_label"], cfg["num_novel_inc"], cfg["num_known_inc"]
    assert base + inc * T <= len(classes), "not enough classes for the protocol"

    idx_by_c = {c: np.where(y_train == c)[0] for c in classes}   # file order
    base_cls = classes[:base]

    base_label_idx = np.concatenate([idx_by_c[c][:pbl] for c in base_cls])
    pool = np.concatenate([idx_by_c[c][pbl:] for c in base_cls]) if base_cls else np.array([], int)

    session_idx, seen = [], list(base_cls)
    for t in range(T):
        new_cls = classes[base + t * inc: base + (t + 1) * inc]

        # known carry: shuffle the pool, take up to nknown per seen class
        if len(pool) > 0:
            pool = pool[rng.permutation(len(pool))]
        yp = y_train[pool]
        known, keep = [], np.ones(len(pool), bool)
        for c in seen:
            cpos = np.where(yp == c)[0][:nknown]
            known.append(pool[cpos])
            keep[cpos] = False
        known = np.concatenate(known) if known else np.array([], int)
        if not keep_pool:
            pool = pool[keep]

        # novel: first nnovel per new class, leftovers to the pool
        novel = []
        for c in new_cls:
            ic = idx_by_c[c]
            novel.append(ic[:nnovel])
            pool = np.concatenate([pool, ic[nnovel:]])
        novel = np.concatenate(novel) if novel else np.array([], int)

        session_idx.append(np.concatenate([known, novel]))
        seen += list(new_cls)

    te_by_c = {c: np.where(y_test == c)[0] for c in classes}
    test_cum = [np.concatenate([te_by_c[c] for c in classes[:base + t * inc]])
                for t in range(T + 1)]
    return base_label_idx, session_idx, test_cum
