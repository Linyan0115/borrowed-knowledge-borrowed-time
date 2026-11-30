#!/usr/bin/env python3
"""
CAPTURE-24: does the personalization gain come from the PERSON or from TIME PROXIMITY?
======================================================================================
For each test user we label one contiguous "anchor" segment (default 3 h, placed at random,
repeated --anchors times), adapt the cross-user model on it, and evaluate every other window
of that user, grouped by its time distance to the anchor.

Methods (all compared on exactly the same windows):
  cross_user     model trained on other users                                   (baseline)
  anchor_prior   cross_user + prior correction with the anchor's label frequencies
                 -> captures "nearby time has similar activities" without learning features
  personalized   cross_user fine-tuned on the anchor, mixed with replay data from the
                 training users (prevents the collapse seen with tiny budgets)

If the personalized gain is large near the anchor and ~0 far away, the gain is mostly
temporal proximity, not person-specific. If anchor_prior reproduces most of the near gain,
the proximity effect is mainly persistence of activity frequencies.

Run from the folder that contains capture24_prior_check.py:
  python3 capture24_time_decay.py --feat-dir feats_walmsley --out-dir res_decay
"""
import argparse, copy, os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from capture24_prior_check import (load_feats, full_proba, confusion, metrics_from_cm, make_model,
                                   fit_temperature, apply_temperature, prior_from_labels, adjust)

METHODS = ["cross_user", "anchor_prior", "personalized"]


def finetune_replay(base, XA, yA, Xrep, yrep, iters, lr, l2, share):
    """Warm-start boosting on the user's anchor mixed with replay data.
    `share` = fraction of total sample weight given to the user's own windows."""
    X = np.concatenate([XA, Xrep])
    y = np.concatenate([yA, yrep])
    w = np.concatenate([np.full(len(yA), share / len(yA)), np.full(len(yrep), (1 - share) / len(yrep))])
    w *= len(y)  # mean weight 1
    m = copy.deepcopy(base)
    m.set_params(warm_start=True, max_iter=base.n_iter_ + iters, early_stopping=False,
                 learning_rate=lr, l2_regularization=l2, max_leaf_nodes=15, min_samples_leaf=20)
    return m.fit(X, y, sample_weight=w)


def replay_sample(Xtr, ytr, n, K, rng):
    idx = rng.choice(len(ytr), min(n, len(ytr)), replace=False)
    for c in range(K):  # guarantee every class appears
        if c in set(ytr) and not np.any(ytr[idx] == c):
            idx = np.append(idx, np.nonzero(ytr == c)[0][0])
    return Xtr[idx], ytr[idx]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--feat-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--anchor-hours", type=float, default=3.0)
    ap.add_argument("--anchors", type=int, default=3, help="independent random anchors per user")
    ap.add_argument("--min-labeled-frac", type=float, default=0.3,
                    help="an anchor must have at least this fraction of its windows labeled")
    ap.add_argument("--bins", default="0,0.5,2,6,12", help="distance bin edges in hours (last bin open)")
    ap.add_argument("--replay", type=int, default=20000)
    ap.add_argument("--share", type=float, default=0.5)
    ap.add_argument("--ft-iter", type=int, default=30)
    ap.add_argument("--ft-lr", type=float, default=0.05)
    ap.add_argument("--ft-l2", type=float, default=10.0)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    meta, data = load_feats(args.feat_dir)
    classes, K = meta["classes"], len(meta["classes"])
    users = sorted(data)
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(users)  # same folds as the other two scripts
    folds = np.array_split(order, args.folds)
    os.makedirs(args.out_dir, exist_ok=True)

    hours_per_win = meta["win_sec"] / 3600
    Hw = int(round(args.anchor_hours / hours_per_win))
    edges = [float(e) for e in args.bins.split(",")]
    labels = [f"{a:g}-{b:g}h" for a, b in zip(edges[:-1], edges[1:])] + [f">{edges[-1]:g}h"]
    nb = len(labels)
    print(f"{len(users)} users, {K} classes; anchor {args.anchor_hours:g} h x {args.anchors}; bins {labels}")

    cms = {m: [dict() for _ in range(nb)] for m in METHODS}  # method -> bin -> user -> cm
    anchor_info = []

    for fi, test_users in enumerate(folds):
        rest = [u for u in order if u not in set(test_users)]
        n_val = max(2, int(round(args.val_frac * len(rest))))
        val_users, train_users = rest[:n_val], rest[n_val:]
        Xtr = np.concatenate([data[u][0] for u in train_users])
        ytr = np.concatenate([data[u][1] for u in train_users])
        Xva = np.concatenate([data[u][0] for u in val_users])
        yva = np.concatenate([data[u][1] for u in val_users])
        pi_s = prior_from_labels(ytr, K, alpha=1.0)

        print(f"\nFold {fi + 1}/{args.folds}: {len(train_users)} train users", flush=True)
        cross = make_model(args.seed).fit(Xtr, ytr)
        T = fit_temperature(full_proba(cross, Xva, K), yva)
        print(f"  temperature {T:.2f}; anchors for {len(test_users)} users ...", flush=True)

        for u in test_users:
            X, y, t = data[u]
            P = apply_temperature(full_proba(cross, X, K), T)
            base_pred = P.argmax(1)
            lo, hi = t.min(), t.max()
            if hi - lo < 2 * Hw:
                continue
            for a in range(args.anchors):
                for _ in range(50):  # find an anchor with enough labeled windows
                    s = rng.integers(lo, hi - Hw + 1)
                    anc = (t >= s) & (t < s + Hw)
                    if anc.sum() >= args.min_labeled_frac * Hw:
                        break
                else:
                    continue
                dist_h = np.maximum(np.maximum(s - t, t - (s + Hw - 1)), 0) * hours_per_win
                ev = ~anc
                Xr, yr = replay_sample(Xtr, ytr, args.replay, K, rng)
                ft = finetune_replay(cross, X[anc], y[anc], Xr, yr,
                                     args.ft_iter, args.ft_lr, args.ft_l2, args.share)
                preds = {
                    "cross_user": base_pred,
                    "anchor_prior": adjust(P, pi_s, prior_from_labels(y[anc], K, args.alpha)).argmax(1),
                    "personalized": full_proba(ft, X, K).argmax(1),
                }
                anchor_info.append({"user": u, "anchor": a, "start_h": (s - lo) * hours_per_win,
                                    "n_labeled": int(anc.sum()),
                                    "n_classes_in_anchor": len(np.unique(y[anc]))})
                b_idx = np.digitize(dist_h, edges[1:])  # 0..nb-1
                for b in range(nb):
                    sel = ev & (b_idx == b)
                    if not sel.any():
                        continue
                    for m in METHODS:
                        cm = confusion(y[sel], preds[m][sel], K)
                        cms[m][b][u] = cms[m][b].get(u, 0) + cm

    pd.DataFrame(anchor_info).to_csv(os.path.join(args.out_dir, "anchors.csv"), index=False)

    # ---- report -----------------------------------------------------------
    L = ["=" * 92, f"Gain vs cross_user by time distance to the labeled anchor "
                   f"({args.anchor_hours:g} h anchor, {len(anchor_info)} anchors)", "=" * 92]
    curve = []
    for b in range(nb):
        us = sorted(cms["cross_user"][b])
        if len(us) < 5:
            L.append(f"\n[{labels[b]}] too few users ({len(us)})")
            continue
        n_win = int(sum(cms["cross_user"][b][u].sum() for u in us))

        def pm(sample):
            return {m: metrics_from_cm(sum(cms[m][b][u] for u in sample)) for m in METHODS}

        pt = pm(us)
        boots = []
        for _ in range(args.n_boot):
            p = pm(rng.choice(us, len(us), replace=True))
            boots.append([[p[m][0] - p["cross_user"][0], p[m][1] - p["cross_user"][1]] for m in METHODS[1:]])
        boots = np.array(boots) * 100  # (boot, method, metric)
        L.append(f"\n[{labels[b]}]  {len(us)} users, {n_win} windows; "
                 f"cross_user acc {pt['cross_user'][0]:.4f}, macro-F1 {pt['cross_user'][1]:.4f}")
        cm_base = sum(cms["cross_user"][b][u] for u in us)
        for j, m in enumerate(METHODS[1:]):
            d = [(pt[m][0] - pt["cross_user"][0]) * 100, (pt[m][1] - pt["cross_user"][1]) * 100]
            lo_, hi_ = np.percentile(boots[:, j], [2.5, 97.5], axis=0)
            cm_m = sum(cms[m][b][u] for u in us)
            rec = (np.diag(cm_m) - np.diag(cm_base)) / np.maximum(cm_base.sum(1), 1) * 100
            L.append(f"  {m:<13} acc {d[0]:+5.2f} [{lo_[0]:+.2f},{hi_[0]:+.2f}]  "
                     f"F1 {d[1]:+5.2f} [{lo_[1]:+.2f},{hi_[1]:+.2f}]  recall change: " +
                     ", ".join(f"{c} {r:+.1f}" for c, r in zip(classes, rec)))
            curve.append({"bin": labels[b], "method": m, "d_acc": d[0], "d_f1": d[1],
                          "f1_lo": lo_[1], "f1_hi": hi_[1], "users": len(us), "windows": n_win})
    ai = pd.DataFrame(anchor_info)
    if len(ai):
        L += ["", f"Anchors: median {ai.n_labeled.median() * hours_per_win:.2f} labeled h, "
                  f"median {ai.n_classes_in_anchor.median():.0f} of {K} classes present"]
    report = "\n".join(L)
    print("\n" + report)
    open(os.path.join(args.out_dir, "summary.txt"), "w").write(report + "\n")
    cdf = pd.DataFrame(curve)
    cdf.to_csv(os.path.join(args.out_dir, "decay_curve.csv"), index=False)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6.5, 4.5))
        for m, c in (("personalized", "k"), ("anchor_prior", "tab:orange")):
            d = cdf[cdf.method == m]
            x = np.arange(len(d))
            ax.errorbar(x, d.d_f1, yerr=[d.d_f1 - d.f1_lo, d.f1_hi - d.d_f1], fmt="o-", color=c,
                        capsize=3, label=m)
        ax.axhline(0, color="grey", lw=0.8)
        ax.set_xticks(range(len(cdf[cdf.method == "personalized"])))
        ax.set_xticklabels(cdf[cdf.method == "personalized"].bin)
        ax.set_xlabel("time distance to labeled anchor")
        ax.set_ylabel("macro-F1 gain vs cross_user (pp)")
        ax.legend(); fig.tight_layout()
        fig.savefig(os.path.join(args.out_dir, "decay_curve.png"), dpi=150)
    except Exception as e:
        print("plotting skipped:", e)


if __name__ == "__main__":
    main()
