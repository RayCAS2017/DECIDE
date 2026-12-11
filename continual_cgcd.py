#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
continual_cgcd.py -- rehearsal-free continual generalized category discovery.

Consumes a feature blob produced by finetune_aligned.py and runs:
  L2 normalise -> PCA fitted on the LABELED BASE SPLIT ONLY -> NIW base fit
  -> for each session: candidate grouping -> joint old/new competition
     -> optional refinement rounds -> commit new experts
  -> per-session accuracy and the M_f / M_d metrics.

No backbone, no training, no gradient step happens here.

Commitment policy (see niw_cgcd.niw_continual_step):
  Full-Revisable (the method)  --anchor_mode none     --em_scope all
  Residual-Revisable           --anchor_mode bimodal  --em_scope all
  Residual-Locked              --anchor_mode bimodal  --em_scope residual

Example:
  python continual_cgcd.py --blob features/cifar100_dino_vitb16_perf_aligned.pt \
      --dataset cifar100 --pca_dim 256 --niw_nu0 757 --refine_rounds 1
"""
import argparse

import numpy as np
import torch

from data_splits import DATASET_CFG, build_splits
from niw_cgcd import niw_fit_base, niw_continual_step, gcd_accuracy


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blob", required=True,
                    help="feature blob with features / ys / test_features / test_ys")
    ap.add_argument("--dataset", default="cifar100", choices=list(DATASET_CFG.keys()))
    ap.add_argument("--base", type=int, default=None, help="override protocol base classes")
    ap.add_argument("--increment", type=int, default=None)
    ap.add_argument("--n_sessions", type=int, default=None)

    # representation
    ap.add_argument("--pca_dim", type=int, default=256,
                    help="PCA dimension, fitted on the labeled base split only (0 = no PCA)")

    # NIW prior
    ap.add_argument("--niw_prior", default="shared", choices=["shared", "isotropic"])
    ap.add_argument("--niw_nu0", type=float, default=None,
                    help="prior degrees of freedom; Psi0 = (nu0-d-1) * prior_cov")
    ap.add_argument("--niw_kappa0", type=float, default=1.0)
    ap.add_argument("--niw_eps2", type=float, default=0.5,
                    help="isotropic prior scale, ignored when --niw_prior shared")
    ap.add_argument("--new_prior_boost", type=float, default=1.0,
                    help="multiply the prior pseudo-counts of NEW experts (b_j)")

    # session step
    ap.add_argument("--anchor_mode", default="none",
                    choices=["none", "bimodal", "quantile"])
    ap.add_argument("--anchor_alpha", type=float, default=0.5,
                    help="per-class anchor quantile for --anchor_mode quantile")
    ap.add_argument("--niw_anchor_sep", type=float, default=0.5,
                    help="minimum 2-means separation for --anchor_mode bimodal")
    ap.add_argument("--em_scope", default="all", choices=["all", "residual"])
    ap.add_argument("--niw_em_iters", type=int, default=5)
    ap.add_argument("--refine_rounds", type=int, default=1,
                    help="re-cluster the new-assigned pool and refit temporary experts R times")
    ap.add_argument("--cluster_method", default="gmm", choices=["gmm", "kmeans"])
    ap.add_argument("--gmm_cov", default="diag", choices=["diag", "full"])
    ap.add_argument("--gmm_ninit", type=int, default=1, help="GMM / KMeans restarts")
    ap.add_argument("--overcluster", type=float, default=1.0,
                    help=">1: group into ceil(x*K_new) clusters, keep the K_new most novel")
    ap.add_argument("--purify_q", type=float, default=0.0,
                    help="drop this fraction of most old-looking members per kept group")

    # old experts
    ap.add_argument("--niw_refine_old", action=argparse.BooleanOptionalAction, default=False,
                    help="--no-niw_refine_old (default) keeps old experts immutable")
    ap.add_argument("--niw_forgetting", type=float, default=1.0)

    # evaluation
    ap.add_argument("--test_prior", default="uniform", choices=["uniform", "counts"],
                    help="uniform = plain argmax log-density; counts = accumulated-count prior")

    # diagnostics
    ap.add_argument("--oracle_novel", action="store_true",
                    help="form new experts from ground-truth session labels: the supervised "
                         "ceiling of this pipeline, identical in every other respect")
    ap.add_argument("--split_seed", type=int, default=0)
    return ap.parse_args()


def main():
    args = get_args()

    cfg = dict(DATASET_CFG[args.dataset])
    for k in ("base", "increment", "n_sessions"):
        if getattr(args, k) is not None:
            cfg[k] = getattr(args, k)

    # ------------------------------------------------------------------ features
    blob = torch.load(args.blob, map_location="cpu", weights_only=False)
    Xtr = np.asarray(blob["features"], np.float32)
    ytr = np.asarray(blob["ys"]).astype(int)
    Xte = np.asarray(blob["test_features"], np.float32)
    yte = np.asarray(blob["test_ys"]).astype(int)
    Xtr /= np.maximum(np.linalg.norm(Xtr, axis=1, keepdims=True), 1e-12)
    Xte /= np.maximum(np.linalg.norm(Xte, axis=1, keepdims=True), 1e-12)

    base_label_idx, session_idx, test_cum = build_splits(ytr, yte, cfg, args.split_seed)

    if args.pca_dim and args.pca_dim < Xtr.shape[1]:
        from sklearn.decomposition import PCA
        # protocol-clean: the projection never sees an unlabeled or future-class sample
        pca = PCA(n_components=args.pca_dim).fit(Xtr[base_label_idx])
        Ztr = pca.transform(Xtr).astype(np.float32)
        Zte = pca.transform(Xte).astype(np.float32)
    else:
        Ztr, Zte = Xtr, Xte
    d = Ztr.shape[1]
    print(f"[data] {args.dataset}: train {Xtr.shape[0]} test {Xte.shape[0]}, "
          f"backbone dim {Xtr.shape[1]} -> d={d}")

    # ------------------------------------------------------------------ base fit
    eng = niw_fit_base(Ztr[base_label_idx], ytr[base_label_idx], dim=d,
                       eps2=args.niw_eps2, nu0=args.niw_nu0, kappa0=args.niw_kappa0,
                       prior=args.niw_prior)
    print(f"[base] {len(np.unique(ytr[base_label_idx]))} experts, "
          f"nu0={eng.nu0:.0f} (q={eng.nu0 - d - 1:.0f}), kappa0={args.niw_kappa0}")

    # ------------------------------------------------------------------ evaluation
    hist = []   # per stage: (All, ACC_init, Novel); ACC_init is the reported "Old" column

    def report(stage, tidx):
        pred = eng.predict(Zte[tidx], uniform=(args.test_prior == "uniform"))
        a, o, n, _ = gcd_accuracy(yte[tidx], pred, num_base=cfg["base"])
        if stage == 0:
            o = n = a           # the S0 test set holds base classes only
            print(f"[stage 0] All={a:.2f}")
            print(f"[NIW-RESULT] stage=0 All={a:.2f} Old={a:.2f} Novel={a:.2f} S0={a:.2f}")
        else:
            print(f"[stage {stage}] All={a:.2f}  Old={o:.2f}  Novel={n:.2f}")
            print(f"[NIW-RESULT] stage={stage} All={a:.2f} Old={o:.2f} Novel={n:.2f} S0={o:.2f}")
        hist.append((a, o, n))

    report(0, test_cum[0])

    # ------------------------------------------------------------------ sessions
    for t in range(1, cfg["n_sessions"] + 1):
        offset = cfg["base"] + (t - 1) * cfg["increment"]
        sidx = session_idx[t - 1]

        if args.oracle_novel:
            ys_sess = ytr[sidx]
            for c in range(offset, offset + cfg["increment"]):
                sel = Ztr[sidx][ys_sess == c]
                eng.update(int(c), sel if len(sel) else np.empty((0, d)))
                # same NIW prior as the main run (matters for CUB, b_j = 2)
                if args.new_prior_boost != 1.0:
                    eng.set_prior_boost(int(c), args.new_prior_boost)
            if args.niw_refine_old:
                for j in [l for l in eng.labels if l < offset]:
                    sel = Ztr[sidx][ys_sess == j]
                    if len(sel):
                        eng.update(int(j), sel, forgetting=args.niw_forgetting)
            print(f"    [oracle] session {t}: new experts fit from ground-truth labels")
        else:
            niw_continual_step(
                eng, Ztr[sidx], offset=offset, K_new=cfg["increment"], num_base=cfg["base"],
                anchor_sep=args.niw_anchor_sep, anchor_mode=args.anchor_mode,
                anchor_alpha=args.anchor_alpha, em_scope=args.em_scope,
                em_iters=args.niw_em_iters, refine_rounds=args.refine_rounds,
                cluster_method=args.cluster_method, gmm_cov=args.gmm_cov,
                gmm_ninit=args.gmm_ninit, overcluster=args.overcluster,
                purify_q=args.purify_q, new_prior_boost=args.new_prior_boost,
                refine_old=args.niw_refine_old, forgetting=args.niw_forgetting)

        report(t, test_cum[t])

    # ------------------------------------------------------------------ metrics
    # M_f = max_t { ACC^0_init - ACC^t_init }  and  M_d = mean_t Novel^(t).
    # ACC^t_init is exactly the "Old" column above: gcd_accuracy splits at cfg["base"],
    # i.e. on the fixed initially labeled class set.
    acc0 = hist[0][1]
    drops = [acc0 - h[1] for h in hist[1:]]
    if not drops:
        print("[done]")
        return
    md = float(np.mean([h[2] for h in hist[1:]]))
    tstar = int(np.argmax(drops)) + 1
    print("[METRIC] init-acc  " + "  ".join(f"S{i}={h[1]:.2f}" for i, h in enumerate(hist)))
    print("[METRIC] drops     " + "  ".join(f"S{i+1}={x:.2f}" for i, x in enumerate(drops)))
    print(f"[METRIC] Mf={max(drops):.2f} (max at S{tstar})  "
          f"Mf_final={drops[-1]:.2f}  Md={md:.2f}")
    print(f"[FINAL] All={hist[-1][0]:.2f} Old={hist[-1][1]:.2f} Novel={hist[-1][2]:.2f}")
    print("[done]")


if __name__ == "__main__":
    main()
