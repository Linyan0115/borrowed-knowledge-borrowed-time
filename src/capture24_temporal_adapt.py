#!/usr/bin/env python3
"""
CAPTURE-24: label-free temporal adaptation for a new user
=========================================================
Finding so far: label-based personalization mostly helps windows that are close in time to
the labeled data. This script tests whether the SAME temporal locality can be exploited
WITHOUT any labels from the new user, using only the model's own predictions over time.

Methods (applied to the calibrated cross-user model, evaluated on all windows of each test user):
  cross_user     per-window prediction                                        (baseline)
  local_prior    causal: estimate the local class prior from the model's own predictions in
                 the last W minutes, mix with the training prior (weight lam), re-weight P(y|x)
  hmm_forward    causal HMM filtering: transition matrix learned from training users,
                 emissions = P(y|x) / P_train(y). Runs online, on-device cost = K x K matrix
  hmm_smooth     offline forward-backward (uses future windows too; reference, not online)
W and lam are chosen on validation users. Gaps in the recording (unlabeled / missing windows)
are handled with powers of the transition matrix; gaps longer than --max-gap-min reset the state.

Run from the folder that contains capture24_prior_check.py:
  python3 capture24_temporal_adapt.py --feat-dir feats_walmsley --out-dir res_temporal_walmsley
"""
import argparse, os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from capture24_prior_check import (load_feats, full_proba, confusion, metrics_from_cm, make_model,
                                   fit_temperature, apply_temperature, prior_from_labels, adjust)

METHODS = ["cross_user", "local_prior", "hmm_forward", "hmm_smooth"]


def transition_matrix(users, data, K, alpha=1.0):
    C = np.full((K, K), alpha)
    for u in users:
        _, y, t = data[u]
        ok = np.diff(t) == 1  # only truly consecutive windows
        np.add.at(C, (y[:-1][ok], y[1:][ok]), 1)
    return C / C.sum(1, keepdims=True)


def gap_powers(A, max_gap):
    pw = [np.eye(len(A)), A]
    for _ in range(2, max_gap + 1):
        pw.append(pw[-1] @ A)
    return pw


def hmm(P, t, pi_s, A_pow, max_gap, smooth, beta=1.0):
    """Hybrid HMM: emission likelihood proportional to P(y|x) / pi_s**beta. Returns posteriors.
    beta = 1 is the textbook scaled likelihood; it boosts rare classes strongly, which can hurt
    frequent classes when K is large. beta < 1 tempers this and is tuned on validation users."""
    n, K = P.shape
    E = P / (pi_s[None, :] ** beta)
    E /= E.sum(1, keepdims=True)
    gaps = np.r_[0, np.diff(t)]
    alpha = np.zeros((n, K))
    for i in range(n):
        if i == 0 or gaps[i] > max_gap:
            pred = pi_s
        else:
            pred = alpha[i - 1] @ A_pow[gaps[i]]
        a = pred * E[i]
        alpha[i] = a / a.sum()
    if not smooth:
        return alpha
    bwd = np.ones((n, K))
    for i in range(n - 2, -1, -1):
        if gaps[i + 1] > max_gap:
            bwd[i] = 1.0
        else:
            b = A_pow[gaps[i + 1]] @ (E[i + 1] * bwd[i + 1])
            bwd[i] = b / b.sum()
    post = alpha * bwd
    return post / post.sum(1, keepdims=True)


def local_prior(P, t, pi_s, W, lam):
    """Causal: prior from mean predicted probabilities of windows with t in [t_i - W, t_i)."""
    cs = np.vstack([np.zeros(P.shape[1]), np.cumsum(P, 0)])
    lo = np.searchsorted(t, t - W, side="left")
    hi = np.arange(len(t))  # exclude current window
    cnt = (hi - lo)[:, None]
    mean = np.where(cnt > 0, (cs[hi] - cs[lo]) / np.maximum(cnt, 1), pi_s[None, :])
    pi_loc = lam * mean + (1 - lam) * pi_s[None, :]
    Q = P * (pi_loc / pi_s[None, :])
    return Q / Q.sum(1, keepdims=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--feat-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--max-gap-min", type=float, default=10)
    ap.add_argument("--W-grid", default="10,30,60,120", help="local-prior window lengths (minutes)")
    ap.add_argument("--lam-grid", default="0.25,0.5,0.75,1.0")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    meta, data = load_feats(args.feat_dir)
    classes, K = meta["classes"], len(meta["classes"])
    users = sorted(data)
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(users)  # same folds as the other scripts
    folds = np.array_split(order, args.folds)
    os.makedirs(args.out_dir, exist_ok=True)
    wpm = 60 / meta["win_sec"]  # windows per minute
    max_gap = max(1, int(round(args.max_gap_min * wpm)))
    Wg = [float(w) for w in args.W_grid.split(",")]
    Lg = [float(l) for l in args.lam_grid.split(",")]
    print(f"{len(users)} users, {K} classes; max gap {args.max_gap_min:g} min")

    cms = {m: {} for m in METHODS}
    chosen = []
    for fi, test_users in enumerate(folds):
        rest = [u for u in order if u not in set(test_users)]
        n_val = max(2, int(round(args.val_frac * len(rest))))
        val_users, train_users = rest[:n_val], rest[n_val:]
        Xtr = np.concatenate([data[u][0] for u in train_users])
        ytr = np.concatenate([data[u][1] for u in train_users])
        pi_s = prior_from_labels(ytr, K, alpha=1.0)
        A_pow = gap_powers(transition_matrix(train_users, data, K), max_gap)

        print(f"\nFold {fi + 1}/{args.folds}: {len(train_users)} train users", flush=True)
        model = make_model(args.seed).fit(Xtr, ytr)
        Pval = {u: full_proba(model, data[u][0], K) for u in val_users}
        T = fit_temperature(np.concatenate(list(Pval.values())),
                            np.concatenate([data[u][1] for u in val_users]))
        Pval = {u: apply_temperature(p, T) for u, p in Pval.items()}

        # choose W, lam on validation users (macro-F1 of pooled predictions)
        best, best_f1 = None, -1
        for W in Wg:
            for lam in Lg:
                cm = sum(confusion(data[u][1], local_prior(Pval[u], data[u][2], pi_s, W * wpm, lam).argmax(1), K)
                         for u in val_users)
                f1 = metrics_from_cm(cm)[1]
                if f1 > best_f1:
                    best, best_f1 = (W, lam), f1
        chosen.append(best)
        print(f"  temperature {T:.2f}; chosen local-prior W = {best[0]:g} min, lam = {best[1]:g}", flush=True)

        for u in test_users:
            X, y, t = data[u]
            P = apply_temperature(full_proba(model, X, K), T)
            preds = {
                "cross_user": P.argmax(1),
                "local_prior": local_prior(P, t, pi_s, best[0] * wpm, best[1]).argmax(1),
                "hmm_forward": hmm(P, t, pi_s, A_pow, max_gap, smooth=False).argmax(1),
                "hmm_smooth": hmm(P, t, pi_s, A_pow, max_gap, smooth=True).argmax(1),
            }
            for m, p in preds.items():
                cms[m][u] = confusion(y, p, K)

    eu = sorted(cms["cross_user"])

    def pooled(us):
        return {m: metrics_from_cm(sum(cms[m][u] for u in us)) for m in METHODS}

    def user_f1(us, m):
        return np.mean([metrics_from_cm(cms[m][u])[1] for u in us])

    pt = pooled(eu)
    uf = {m: {u: metrics_from_cm(cms[m][u])[1] for u in eu} for m in METHODS}
    boots = []
    for _ in range(args.n_boot):
        bu = rng.choice(eu, len(eu), replace=True)
        p = pooled(bu)
        boots.append([[p[m][0] - p["cross_user"][0], p[m][1] - p["cross_user"][1],
                       np.mean([uf[m][u] - uf["cross_user"][u] for u in bu])] for m in METHODS[1:]])
    boots = np.array(boots) * 100

    L = ["=" * 84, f"Label-free temporal adaptation, all windows of {len(eu)} test users", "=" * 84,
         f"{'method':<14}{'online?':>9}{'accuracy':>10}{'macro-F1':>10}{'user-mean F1':>14}"]
    online = {"cross_user": "yes", "local_prior": "yes", "hmm_forward": "yes", "hmm_smooth": "no"}
    for m in METHODS:
        L.append(f"{m:<14}{online[m]:>9}{pt[m][0]:>10.4f}{pt[m][1]:>10.4f}{np.mean(list(uf[m].values())):>14.4f}")
    L += ["", "Difference vs cross_user, percentage points [95% bootstrap CI over users]:"]
    for j, m in enumerate(METHODS[1:]):
        d = [(pt[m][0] - pt["cross_user"][0]) * 100, (pt[m][1] - pt["cross_user"][1]) * 100,
             np.mean([uf[m][u] - uf["cross_user"][u] for u in eu]) * 100]
        lo, hi = np.percentile(boots[:, j], [2.5, 97.5], axis=0)
        better = sum(uf[m][u] > uf["cross_user"][u] for u in eu)
        L.append(f"  {m:<12} acc {d[0]:+5.2f} [{lo[0]:+.2f},{hi[0]:+.2f}]  F1 {d[1]:+5.2f} "
                 f"[{lo[1]:+.2f},{hi[1]:+.2f}]  userF1 {d[2]:+5.2f} [{lo[2]:+.2f},{hi[2]:+.2f}]  "
                 f"better {better}/{len(eu)}")
    rows = {}
    for m in METHODS:
        cm = sum(cms[m][u] for u in eu)
        tp = np.diag(cm).astype(float)
        rec, prec = tp / np.maximum(cm.sum(1), 1), tp / np.maximum(cm.sum(0), 1)
        rows[f"{m}_recall"], rows[f"{m}_prec"] = rec, prec
        rows[f"{m}_F1"] = np.where(rec + prec > 0, 2 * rec * prec / np.maximum(rec + prec, 1e-12), 0)
    per_class = pd.DataFrame(rows, index=classes)
    per_class.to_csv(os.path.join(args.out_dir, "per_class.csv"))
    L += ["", "Per-class F1:", per_class[[f"{m}_F1" for m in METHODS]].round(3).to_string(),
          "", f"Chosen (W min, lam) per fold: {chosen}"]
    report = "\n".join(L)
    print("\n" + report)
    open(os.path.join(args.out_dir, "summary.txt"), "w").write(report + "\n")
    pd.DataFrame({m: uf[m] for m in METHODS}).to_csv(os.path.join(args.out_dir, "per_user_f1.csv"))


if __name__ == "__main__":
    main()
