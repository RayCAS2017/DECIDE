#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
niw_cgcd.py -- NIW conjugate Gaussian experts + one continual C-GCD session.

Contents:
  NIWEngine           per-class NIW posterior with a closed-form Student-t score.
  niw_fit_base        fit the base classes; 'shared' takes the prior scale from the
                      pooled within-class covariance.
  niw_continual_step  anchor -> cluster candidates -> joint relabel EM -> commit.
  gcd_accuracy        GCD accuracy with Hungarian alignment of the discovered ids.

Operates on frozen d-dimensional features (PCA of the fine-tuned backbone).
Numerics are unchanged from the validated version; the abandoned cluster-head
spectral path and the 'calibrated' anchoring mode have been removed.
"""
import math
import numpy as np
from scipy.special import gammaln
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans


# ============================================================ NIW engine
class NIWEngine:
    """Per-class NIW conjugate Gaussian with closed-form posterior and Student-t score."""

    def __init__(self, dim, kappa0=1.0, nu0=None, eps2=0.5, mu0=None,
                 prior_cov=None, use_prior=False):
        self.d = int(dim)
        self.kappa0 = float(kappa0)
        self.nu0 = float(self.d + 2) if nu0 is None else float(nu0)
        if self.nu0 <= self.d + 1:
            raise ValueError(f"nu0={self.nu0} must be > dim+1={self.d+1}")
        self.mu0 = np.zeros(self.d) if mu0 is None else np.asarray(mu0, float).reshape(self.d)
        if prior_cov is None:
            prior_cov = (eps2 / self.d) * np.eye(self.d)
        self.set_prior_cov(prior_cov)
        self.use_prior = use_prior
        self._n, self._m, self._M, self._labels, self._cache = {}, {}, {}, [], {}
        self._prior_boost = {}   # per-label multiplier on prior pseudo-counts (cov alignment)

    def set_prior_boost(self, label, boost):
        """Multiply the prior pseudo-counts of `label` by `boost` (>1 = shrink harder toward
        the shared prior covariance). NIW-native analogue of VB-CGCD's covariance alignment:
        new blocks fitted from noisy pseudo-labels get a stronger prior so their score scale
        stays comparable to clean old blocks."""
        self._prior_boost[label] = float(boost)
        self._cache.pop(label, None)

    def set_prior_cov(self, prior_cov):
        self.Psi0 = (self.nu0 - self.d - 1) * np.asarray(prior_cov, float)
        self._cache = {}

    def set_shared_prior_from(self, X, y):
        X = np.asarray(X, float); y = np.asarray(y)
        pooled = np.zeros((self.d, self.d)); tot = 0
        for c in np.unique(y):
            Xc = X[y == c]
            if len(Xc) < 2:
                continue
            Z = Xc - Xc.mean(0, keepdims=True)
            pooled += Z.T @ Z; tot += len(Xc) - 1
        if tot <= 0:
            raise ValueError("not enough samples for pooled covariance")
        self.set_prior_cov(pooled / tot + 1e-6 * np.eye(self.d))

    def _ensure(self, label):
        if label not in self._n:
            self._n[label] = 0.0
            self._m[label] = np.zeros(self.d)
            self._M[label] = np.zeros((self.d, self.d))
            self._labels.append(label)

    def update(self, label, X, forgetting=1.0):
        self._ensure(label)
        X = np.asarray(X, float).reshape(-1, self.d)
        if forgetting != 1.0:
            self._n[label] *= forgetting; self._m[label] *= forgetting; self._M[label] *= forgetting
        self._n[label] += X.shape[0]
        self._m[label] += X.sum(0)
        self._M[label] += X.T @ X
        self._cache.pop(label, None)

    def remove(self, label):
        for dct in (self._n, self._m, self._M, self._cache, self._prior_boost):
            dct.pop(label, None)
        if label in self._labels:
            self._labels.remove(label)

    @property
    def labels(self):
        return list(self._labels)

    def count(self, label):
        return self._n.get(label, 0.0)

    def posterior(self, label):
        n, m, M = self._n[label], self._m[label], self._M[label]
        b = self._prior_boost.get(label, 1.0)
        extra = (b - 1.0) * (self.nu0 - self.d - 1)      # extra prior pseudo-counts
        kn = self.kappa0 + n; nun = self.nu0 + extra + n
        if n > 0:
            hbar = m / n; S = M - np.outer(m, m) / n
        else:
            hbar = np.zeros(self.d); S = np.zeros((self.d, self.d))
        mun = (self.kappa0 * self.mu0 + n * hbar) / kn
        diff = hbar - self.mu0
        Psin = b * self.Psi0 + S + (self.kappa0 * n / kn) * np.outer(diff, diff)
        return mun, kn, 0.5 * (Psin + Psin.T), nun

    def expected_cov(self, label):
        _, _, Psin, nun = self.posterior(label)
        return Psin / (nun - self.d - 1)

    def logdet_expected_cov(self, label):
        L = np.linalg.cholesky(self.expected_cov(label))
        return float(2.0 * np.log(np.diag(L)).sum())

    def _predictive(self, label):
        c = self._cache.get(label)
        if c is not None:
            return c
        mun, kn, Psin, nun = self.posterior(label)
        d = self.d
        eta = nun - d + 1.0
        Lambda = (kn + 1.0) / (kn * eta) * Psin
        cf = cho_factor(Lambda, lower=True, check_finite=False)
        logdet = 2.0 * np.log(np.diag(cf[0])).sum()
        cconst = gammaln(eta / 2.0) - gammaln((eta + d) / 2.0) + 0.5 * d * math.log(eta * math.pi)
        c = dict(mu=mun, eta=eta, cf=cf, logdet=logdet, cconst=cconst)
        self._cache[label] = c
        return c

    def _log_prior(self, label, total):
        if not self.use_prior or total <= 0:
            return 0.0
        return math.log(max(self._n[label], 1e-12) / total)

    def mahalanobis_sq(self, X, labels=None):
        order = list(labels) if labels is not None else list(self._labels)
        X = np.asarray(X, float).reshape(-1, self.d)
        cols = []
        for lab in order:
            c = self._predictive(lab)
            diff = (X - c["mu"]).T
            cols.append(np.einsum("dn,dn->n", diff, cho_solve(c["cf"], diff, check_finite=False)))
        return np.stack(cols, axis=1), order

    def score(self, X, labels=None, log_priors=None):
        order = list(labels) if labels is not None else list(self._labels)
        X = np.asarray(X, float).reshape(-1, self.d)
        total = sum(self._n.values())
        cols = []
        for lab in order:
            c = self._predictive(lab)
            diff = (X - c["mu"]).T
            maha = np.einsum("dn,dn->n", diff, cho_solve(c["cf"], diff, check_finite=False))
            lp = (log_priors.get(lab, -np.inf) if log_priors is not None
                  else self._log_prior(lab, total))
            s = 0.5 * (c["eta"] + self.d) * np.log1p(maha / c["eta"]) \
                + 0.5 * c["logdet"] + c["cconst"] - lp
            cols.append(s)
        return np.stack(cols, axis=1), order

    def predict(self, X, labels=None, uniform=False):
        """uniform=True: pure argmax log-prob (no count prior) -- matches VB-CGCD's test rule.
        Default keeps the accumulated-count prior (v1 behaviour)."""
        lp = None
        if uniform:
            order0 = list(labels) if labels is not None else list(self._labels)
            lp = {lab: 0.0 for lab in order0}
        S, order = self.score(X, labels, log_priors=lp)
        return np.asarray(order)[S.argmin(1)]


# ============================================================ base fit
def niw_fit_base(Z, y, dim, eps2=0.5, nu0=None, kappa0=1.0, prior="shared", use_prior=False):
    """Fit base classes; 'shared' sets the prior scale from the pooled within-class covariance."""
    eng = NIWEngine(dim, kappa0=kappa0, nu0=nu0, eps2=eps2, use_prior=use_prior)
    y = np.asarray(y).astype(int)
    if prior == "shared":
        eng.set_shared_prior_from(Z, y)
    for c in np.unique(y):
        eng.update(int(c), Z[y == c])
    return eng


# ============================================================ continual step
def niw_continual_step(eng, Z, offset, K_new, num_base,
                       anchor_sep=0.5, anchor_q=0.95, em_iters=5,
                       refine_old=True, forgetting=1.0, kmeans_ninit=3, verbose=True,
                       cluster_method='gmm', anchor_mode='none', anchor_alpha=0.5,
                       overcluster=1.0, purify_q=0.0,
                       em_scope='all', new_prior_boost=1.0,
                       gmm_cov='diag', gmm_ninit=1, refine_rounds=0):
    """One continual session, fully unsupervised on Z.

    Commitment policy is set by (anchor_mode, em_scope):
      Full-Revisable (FR, the method):  anchor_mode='none', em_scope='all'
          no pre-filtering, candidates come from the complete session, everything
          competes jointly over old and temporary new experts.
      Residual-Revisable (RR):          anchor_mode='bimodal'|'quantile', em_scope='all'
          candidates come from the residual only, but the EM reopens every sample.
      Residual-Locked (RL):             anchor_mode='bimodal'|'quantile', em_scope='residual'
          anchored samples are hard-committed to old experts and never re-examined.

    anchor_mode  'bimodal'  global 2-means split of log min-old Mahalanobis^2
                 'quantile' per nearest-old-class alpha-quantile threshold
                 'none'     no anchoring
    overcluster  cluster into ceil(overcluster*K_new) groups and keep the K_new most
                 novel ones; discarded members stay in the relabel pool. Off at 1.0.
    purify_q     drop the most old-looking fraction of each kept group before fitting
                 the initial temporary expert. Off at 0.0.
    refine_old   False keeps old experts immutable (exact old/old invariance).
    """
    d = eng.d
    Z = np.asarray(Z, float)
    N = len(Z)
    old_labels = [l for l in eng.labels if l < offset]

    # ---------- (i) old-class anchoring ----------
    if len(old_labels) > 0:
        M2, order = eng.mahalanobis_sq(Z, labels=old_labels)
        nn = M2.argmin(1); s_star = M2[np.arange(N), nn]
        nearest_old = np.array([order[j] for j in nn])
        anchored = np.zeros(N, dtype=bool)
        if anchor_mode == 'none':
            pass                    # no anchoring: everything goes to clustering + joint EM
        elif anchor_mode == 'quantile':
            # paper-faithful: per old class j, tau_j = alpha-quantile of the scores of the
            # samples whose nearest old class is j; anchor those with s* <= tau_j.
            for j in np.unique(nearest_old):
                claim = np.where(nearest_old == j)[0]
                if len(claim) == 0:
                    continue
                tau = np.quantile(s_star[claim], anchor_alpha)
                anchored[claim[s_star[claim] <= tau]] = True
        else:  # 'bimodal' (v1 behaviour)
            ls = np.log(np.maximum(s_star, 1e-12)).reshape(-1, 1)
            try:
                km2 = KMeans(n_clusters=2, n_init=3, random_state=0).fit(ls)
                ctr = km2.cluster_centers_.ravel()
                lo, hi = int(ctr.argmin()), int(ctr.argmax())
                if (ctr[hi] - ctr[lo]) >= anchor_sep:
                    anchored = (km2.labels_ == lo)
                    if anchored.mean() > anchor_q:
                        keep = np.argsort(s_star)[:int(anchor_q * N)]
                        m = np.zeros(N, bool); m[keep] = True; anchored = m
            except Exception:
                pass
        anchor_label = np.where(anchored, nearest_old, -1)
    else:
        anchored = np.zeros(N, dtype=bool); anchor_label = np.full(N, -1)
        s_star = np.full(N, np.inf)

    res_idx = np.where(~anchored)[0]; residual = Z[res_idx]
    n_anchor = int(anchored.sum())

    # ---------- (ii) cluster residual into G >= K_new groups, select + purify ----------
    G = int(np.ceil(max(overcluster, 1.0) * K_new))
    if len(residual) < G:
        cl = np.arange(len(residual)) % max(G, 1)
    else:
        F_cl = residual
        if cluster_method == 'gmm':
            from sklearn.mixture import GaussianMixture
            cl = GaussianMixture(n_components=G, covariance_type=gmm_cov, n_init=gmm_ninit,
                                 random_state=0, reg_covar=1e-4).fit_predict(F_cl)
        else:
            cl = KMeans(n_clusters=G, n_init=kmeans_ninit, random_state=0).fit_predict(F_cl)

    s_res = s_star[res_idx]                        # min-old maha^2 of residual samples
    if G > K_new:
        # keep the K_new groups whose members look LEAST like old classes
        novelty = np.array([np.median(s_res[cl == g]) if (cl == g).any() else -np.inf
                            for g in range(G)])
        keep_groups = np.argsort(-novelty)[:K_new]
        if verbose:
            print(f"    [niw] overcluster G={G} -> kept {len(keep_groups)} most-novel groups")
    else:
        keep_groups = np.arange(G)

    temp_new = [offset + c for c in range(K_new)]
    for slot, g in enumerate(keep_groups):
        members = np.where(cl == g)[0]
        if purify_q > 0.0 and len(members) > 2:
            # drop the purify_q fraction that looks MOST old (smallest min-old maha^2);
            # dropped members remain in the EM relabel pool below.
            k_drop = int(np.floor(purify_q * len(members)))
            if k_drop > 0:
                members = members[np.argsort(s_res[members])[k_drop:]]
        sel = residual[members]
        eng.update(temp_new[slot], sel if len(sel) > 0 else np.empty((0, d)))
        if new_prior_boost != 1.0:
            eng.set_prior_boost(temp_new[slot], new_prior_boost)
    for slot in range(len(keep_groups), K_new):    # pad (only when residual tiny)
        eng.update(temp_new[slot], np.empty((0, d)))
        if new_prior_boost != 1.0:
            eng.set_prior_boost(temp_new[slot], new_prior_boost)

    # ---------- (iii) bidirectional relabel + pi-hat EM ----------
    # em_scope='residual' (v1): anchored samples are hard-committed to old and never
    # re-examined -- on real data anchoring purity can be ~50%, permanently absorbing
    # novel samples. em_scope='all' (VB-CGCD-style): temp blocks are still initialized
    # from the residual clusters, but the EM then lets ALL session samples compete
    # jointly over old+new blocks; anchoring only guides initialization.
    X_em = Z if em_scope == 'all' else residual
    cont_labels = old_labels + temp_new
    pi = np.full(len(cont_labels), 1.0 / len(cont_labels))
    rel = None
    for _ in range(max(em_iters, 1)):
        log_pi = {lab: math.log(max(pi[k], 1e-12)) for k, lab in enumerate(cont_labels)}
        S, order = eng.score(X_em, labels=cont_labels, log_priors=log_pi)
        rel = np.array([order[j] for j in S.argmin(1)])
        counts = np.array([(rel == lab).sum() for lab in cont_labels], float) + 1e-6
        pi = counts / counts.sum()

    # ---------- (iii-b) optional refinement rounds ----------
    # A8/A9-style extra EM iterations are a fixed point; the binding constraint is the
    # INITIAL grouping quality (oracle groups reach the ceiling). Each refinement round
    # re-clusters only the samples currently assigned to new blocks -- a far purer pool
    # than the initial all-session mixture -- refits the temporary blocks, and reruns EM.
    if refine_rounds > 0:
        em_rows = np.arange(N) if em_scope == 'all' else res_idx
        base_cf = Z
        for _r in range(refine_rounds):
            new_mask = rel >= offset
            if new_mask.sum() < 2 * K_new:
                break
            F2 = base_cf[em_rows[new_mask]]
            if cluster_method == 'gmm':
                from sklearn.mixture import GaussianMixture
                cl2 = GaussianMixture(n_components=K_new, covariance_type=gmm_cov,
                                      n_init=gmm_ninit, random_state=_r,
                                      reg_covar=1e-4).fit_predict(F2)
            else:
                cl2 = KMeans(n_clusters=K_new, n_init=max(kmeans_ninit, gmm_ninit),
                             random_state=_r).fit_predict(F2)
            X_new = X_em[new_mask]
            for slot in range(K_new):
                sel = X_new[cl2 == slot]
                eng.remove(temp_new[slot])
                eng.update(temp_new[slot], sel if len(sel) else np.empty((0, d)))
                if new_prior_boost != 1.0:
                    eng.set_prior_boost(temp_new[slot], new_prior_boost)
            pi = np.full(len(cont_labels), 1.0 / len(cont_labels))
            for _ in range(max(em_iters, 1)):
                log_pi = {lab: math.log(max(pi[k], 1e-12)) for k, lab in enumerate(cont_labels)}
                S, order = eng.score(X_em, labels=cont_labels, log_priors=log_pi)
                rel = np.array([order[j] for j in S.argmin(1)])
                counts = np.array([(rel == lab).sum() for lab in cont_labels], float) + 1e-6
                pi = counts / counts.sum()
    n_novel = int((rel >= offset).sum())

    # ---------- (iv) accumulate: rebuild new blocks; optionally refine old ----------
    for c in temp_new:
        eng.remove(c)
    for c in temp_new:
        sel = X_em[rel == c]
        eng.update(c, sel if len(sel) > 0 else np.empty((0, d)))
        if new_prior_boost != 1.0:
            eng.set_prior_boost(c, new_prior_boost)
    if refine_old and len(old_labels) > 0:
        for j in old_labels:
            parts = []
            if em_scope != 'all' and n_anchor > 0:
                parts.append(Z[anchored & (anchor_label == j)])
            parts.append(X_em[rel == j])
            parts = [p for p in parts if len(p) > 0]
            if parts:
                eng.update(j, np.concatenate(parts), forgetting=forgetting)

    if verbose:
        print(f"    [niw] anchored {n_anchor}/{N} old (sep>={anchor_sep}); "
              f"residual {len(residual)}; relabeled novel {n_novel}")
    return dict(n_anchored=n_anchor, n_novel=n_novel, n_total=N)


# ============================================================ GCD evaluation
def gcd_accuracy(y_true, y_pred, num_base):
    """Standard GCD ACC: Hungarian-align novel (>= num_base) predicted ids to true novel labels;
    old ids kept fixed. Returns (acc_all, acc_old, acc_novel, mapping)."""
    yt = np.asarray(y_true).astype(int); yp = np.asarray(y_pred).astype(int)
    nt = sorted({int(t) for t in yt if t >= num_base})
    npd = sorted({int(p) for p in yp if p >= num_base})
    mapping = {}
    if nt and npd:
        ti = {t: i for i, t in enumerate(nt)}; pj = {p: j for j, p in enumerate(npd)}
        C = np.zeros((len(nt), len(npd)))
        for t, p in zip(yt, yp):
            if t >= num_base and p >= num_base:
                C[ti[int(t)], pj[int(p)]] += 1
        r, c = linear_sum_assignment(-C)
        mapping = {npd[cj]: nt[ri] for ri, cj in zip(r, c)}
    yp_aligned = np.array([mapping.get(int(p), int(p)) for p in yp])
    old_mask = yt < num_base; new_mask = ~old_mask
    acc_all = 100.0 * (yp_aligned == yt).mean()
    acc_old = 100.0 * (yp_aligned[old_mask] == yt[old_mask]).mean() if old_mask.any() else 0.0
    acc_new = 100.0 * (yp_aligned[new_mask] == yt[new_mask]).mean() if new_mask.any() else 0.0
    return acc_all, acc_old, acc_new, mapping
