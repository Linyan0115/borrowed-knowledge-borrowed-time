#!/usr/bin/env python3
"""
CAPTURE-24: label-free personalization with temporally smoothed pseudo-labels
=============================================================================
Question: is there PERSON-specific information that can be learned without any labels?

For each test user we take a contiguous unlabeled "adaptation segment" S (default 8 h, random
position, --anchors repeats). Pseudo-labels for S come from offline HMM smoothing of the
cross-user model's predictions computed on S ONLY (no labels, no data outside S). The model is
fine-tuned on confident pseudo-labels (+ replay from training users). Every window outside S is
evaluated and grouped by its time distance to S, so person-specific gains (far from S) can be
separated from temporal-proximity gains (near S).

Methods
  cross_user           baseline                                             (0 labels)
  cross+hmm            online HMM filtering on top of the baseline           (0 labels)
  pseudo_ft            fine-tuned on HMM-smoothed pseudo-labels of S         (0 labels)
  pseudo_ft+hmm        the same + online HMM filtering                       (0 labels)
  label_ft             fine-tuned on the TRUE labels of S (reference)        (|S| labels)
  label_ft+hmm         the same + online HMM filtering                       (|S| labels)
  *_pc                 prior-corrected versions: fine-tuning on a segment also shifts the model's
                       class prior toward the segment's activity mix. The fine-tuned model was fit
                       on a mixture with prior  pi_mix = share * pi_seg + (1 - share) * pi_train,
                       so its outputs are re-weighted by pi_train / pi_mix to undo that shift and
                       keep only what was learned about the person's signals. pi_seg comes from the
                       (confidence-weighted) pseudo-labels for pseudo_ft_pc -> still 0 labels.
The key comparisons are the *_pc rows vs their baselines in the FAR bins: if prior-corrected
fine-tuning helps far from the segment, person-specific information was learned but masked by
the prior shift; if not, there is little transferable person-specific information.

Run from the folder that contains the other capture24_*.py scripts:
  python3 capture24_pseudo_label.py --feat-dir feats_walmsley --out-dir res_pseudo_walmsley
"""
import argparse, copy, os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from capture24_prior_check import (load_feats, full_proba, confusion, metrics_from_cm, make_model,
                                   fit_temperature, apply_temperature, prior_from_labels)
from capture24_temporal_adapt import transition_matrix, gap_powers, hmm
from capture24_time_decay import replay_sample

METHODS = ["cross_user", "cross+hmm", "pseudo_ft", "pseudo_ft+hmm", "label_ft", "label_ft+hmm",
           "pseudo_ft_pc", "pseudo_ft_pc+hmm", "label_ft_pc", "label_ft_pc+hmm"]


def undo_prior_shift(P, pi_train, y_seg, w_seg, share, K):
    """Re-weight fine-tuned probabilities by pi_train / pi_mix (see module docstring)."""
    c = np.bincount(y_seg, weights=w_seg, minlength=K) + 1e-3
    pi_seg = c / c.sum()
    pi_mix = share * pi_seg + (1 - share) * pi_train
    Q = P * (pi_train / pi_mix)[None, :]
    return Q / Q.sum(1, keepdims=True)


def finetune_weighted(base, XA, yA, wA, Xrep, yrep, iters, lr, l2, share):
    """Warm-start boosting on the user's windows (per-window weights wA) mixed with replay."""
    X = np.concatenate([XA, Xrep])
    y = np.concatenate([yA, yrep])
    wu = wA / wA.sum() * share
    wr = np.full(len(yrep), (1 - share) / len(yrep))
    w = np.concatenate([wu, wr]) * len(y)
    m = copy.deepcopy(base)
    m.set_params(warm_start=True, max_iter=base.n_iter_ + iters, early_stopping=False,
                 learning_rate=lr, l2_regularization=l2, max_leaf_nodes=15, min_samples_leaf=20)
    return m.fit(X, y, sample_weight=w)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--feat-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--segment-hours", type=float, default=8.0)
    ap.add_argument("--anchors", type=int, default=2)
    ap.add_argument("--conf", type=float, default=0.7, help="keep pseudo-labels with posterior >= conf")
    ap.add_argument("--bins", default="0,0.5,2,6,12", help="distance bin edges in hours (last bin open)")
    ap.add_argument("--max-gap-min", type=float, default=10)
    ap.add_argument("--beta-grid", default="0,0.25,0.5,0.75,1.0")
    ap.add_argument("--replay", type=int, default=20000)
    ap.add_argument("--share", type=float, default=0.5)
    ap.add_argument("--ft-iter", type=int, default=30)
    ap.add_argument("--ft-lr", type=float, default=0.05)
    ap.add_argument("--ft-l2", type=float, default=10.0)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    meta, data = load_feats(args.feat_dir)
    classes, K = meta["classes"], len(meta["classes"])
    users = sorted(data)
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(users)
    folds = np.array_split(order, args.folds)
    os.makedirs(args.out_dir, exist_ok=True)
    wpm = 60 / meta["win_sec"]
    hpw = meta["win_sec"] / 3600
    Sw = int(round(args.segment_hours / hpw))
    max_gap = max(1, int(round(args.max_gap_min * wpm)))
    Bg = [float(b) for b in args.beta_grid.split(",")]
    edges = [float(e) for e in args.bins.split(",")]
    labels = [f"{a:g}-{b:g}h" for a, b in zip(edges[:-1], edges[1:])] + [f">{edges[-1]:g}h"]
    nb = len(labels)
    print(f"{len(users)} users, {K} classes; segment {args.segment_hours:g} h x {args.anchors}; "
          f"pseudo-label confidence >= {args.conf}")

    cms = {m: [dict() for _ in range(nb)] for m in METHODS}
    seg_info = []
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
        Pv = {u: full_proba(model, data[u][0], K) for u in val_users}
        T = fit_temperature(np.concatenate(list(Pv.values())), np.concatenate([data[u][1] for u in val_users]))
        Pv = {u: apply_temperature(p, T) for u, p in Pv.items()}

        def tune(smooth):
            def score(b):
                cm = sum(confusion(data[u][1], hmm(Pv[u], data[u][2], pi_s, A_pow, max_gap, smooth, b).argmax(1), K)
                         for u in val_users)
                return 0.5 * sum(metrics_from_cm(cm))
            return max(Bg, key=score)

        beta_f, beta_s = tune(False), tune(True)
        print(f"  T {T:.2f}; beta forward {beta_f:g}, smoothing (pseudo-labels) {beta_s:g}", flush=True)

        for u in test_users:
            X, y, t = data[u]
            P = apply_temperature(full_proba(model, X, K), T)
            lo, hi = t.min(), t.max()
            if hi - lo < 2 * Sw:
                continue
            for a in range(args.anchors):
                for _ in range(50):
                    s = rng.integers(lo, hi - Sw + 1)
                    seg = (t >= s) & (t < s + Sw)
                    if seg.sum() >= 0.3 * Sw:
                        break
                else:
                    continue
                # pseudo-labels from offline smoothing on S only
                post = hmm(P[seg], t[seg], pi_s, A_pow, max_gap, True, beta_s)
                pl, pc = post.argmax(1), post.max(1)
                keep = pc >= args.conf
                if keep.sum() < 30:
                    continue
                Xr, yr = replay_sample(Xtr, ytr, args.replay, K, rng)
                XS, yS = X[seg], y[seg]
                ft_p = finetune_weighted(model, XS[keep], pl[keep], pc[keep], Xr, yr,
                                         args.ft_iter, args.ft_lr, args.ft_l2, args.share)
                ft_l = finetune_weighted(model, XS, yS, np.ones(len(yS)), Xr, yr,
                                         args.ft_iter, args.ft_lr, args.ft_l2, args.share)
                Pp, Pl = full_proba(ft_p, X, K), full_proba(ft_l, X, K)
                Pp_pc = undo_prior_shift(Pp, pi_s, pl[keep], pc[keep], args.share, K)
                Pl_pc = undo_prior_shift(Pl, pi_s, yS, np.ones(len(yS)), args.share, K)
                preds = {
                    "pseudo_ft_pc": Pp_pc.argmax(1),
                    "pseudo_ft_pc+hmm": hmm(Pp_pc, t, pi_s, A_pow, max_gap, False, beta_f).argmax(1),
                    "label_ft_pc": Pl_pc.argmax(1),
                    "label_ft_pc+hmm": hmm(Pl_pc, t, pi_s, A_pow, max_gap, False, beta_f).argmax(1),
                    "cross_user": P.argmax(1),
                    "cross+hmm": hmm(P, t, pi_s, A_pow, max_gap, False, beta_f).argmax(1),
                    "pseudo_ft": Pp.argmax(1),
                    "pseudo_ft+hmm": hmm(Pp, t, pi_s, A_pow, max_gap, False, beta_f).argmax(1),
                    "label_ft": Pl.argmax(1),
                    "label_ft+hmm": hmm(Pl, t, pi_s, A_pow, max_gap, False, beta_f).argmax(1),
                }
                seg_info.append({"user": u, "anchor": a, "n_seg": int(seg.sum()), "n_kept": int(keep.sum()),
                                 "pseudo_acc_kept": float((pl[keep] == yS[keep]).mean()),
                                 "pseudo_acc_all": float((pl == yS).mean()),
                                 "raw_acc_seg": float((P[seg].argmax(1) == yS).mean())})
                dist_h = np.maximum(np.maximum(s - t, t - (s + Sw - 1)), 0) * hpw
                b_idx = np.digitize(dist_h, edges[1:])
                ev = ~seg
                for b in range(nb):
                    sel = ev & (b_idx == b)
                    if not sel.any():
                        continue
                    for m in METHODS:
                        cm = confusion(y[sel], preds[m][sel], K)
                        cms[m][b][u] = cms[m][b].get(u, 0) + cm
        print(f"  done ({len(seg_info)} segments so far)", flush=True)

    si = pd.DataFrame(seg_info)
    si.to_csv(os.path.join(args.out_dir, "segments.csv"), index=False)

    comparisons = [("pseudo_ft", "cross_user"), ("pseudo_ft+hmm", "cross+hmm"),
                   ("label_ft", "cross_user"), ("label_ft+hmm", "cross+hmm"), ("cross+hmm", "cross_user"),
                   ("pseudo_ft_pc", "cross_user"), ("pseudo_ft_pc+hmm", "cross+hmm"),
                   ("label_ft_pc", "cross_user"), ("label_ft_pc+hmm", "cross+hmm")]
    L = ["=" * 100, f"Pseudo-label personalization: gain by time distance to the {args.segment_hours:g} h "
                    f"adaptation segment ({len(si)} segments)", "=" * 100]
    if len(si):
        L.append(f"Pseudo-labels: {si.n_kept.sum() / si.n_seg.sum():.1%} of segment windows kept; accuracy "
                 f"{np.average(si.pseudo_acc_kept, weights=si.n_kept):.4f} on kept windows, "
                 f"{np.average(si.pseudo_acc_all, weights=si.n_seg):.4f} on all "
                 f"(raw per-window predictions: {np.average(si.raw_acc_seg, weights=si.n_seg):.4f})")
    curve = []
    for b in range(nb):
        us = sorted(cms["cross_user"][b])
        if len(us) < 5:
            L.append(f"\n[{labels[b]}] too few users ({len(us)})")
            continue

        def pm(sample):
            return {m: metrics_from_cm(sum(cms[m][b][u] for u in sample)) for m in METHODS}

        pt = pm(us)
        boots = []
        for _ in range(args.n_boot):
            p = pm(rng.choice(us, len(us), replace=True))
            boots.append([[p[x][0] - p[y_][0], p[x][1] - p[y_][1]] for x, y_ in comparisons])
        boots = np.array(boots) * 100
        n_win = int(sum(cms["cross_user"][b][u].sum() for u in us))
        L.append(f"\n[{labels[b]}]  {len(us)} users, {n_win} windows; macro-F1 cross_user "
                 f"{pt['cross_user'][1]:.4f}, cross+hmm {pt['cross+hmm'][1]:.4f}")
        for j, (x, y_) in enumerate(comparisons):
            d = [(pt[x][0] - pt[y_][0]) * 100, (pt[x][1] - pt[y_][1]) * 100]
            lo_, hi_ = np.percentile(boots[:, j], [2.5, 97.5], axis=0)
            L.append(f"  {x + ' - ' + y_:<28} acc {d[0]:+5.2f} [{lo_[0]:+.2f},{hi_[0]:+.2f}]  "
                     f"F1 {d[1]:+5.2f} [{lo_[1]:+.2f},{hi_[1]:+.2f}]")
            curve.append({"bin": labels[b], "comparison": f"{x} - {y_}", "d_acc": d[0], "d_f1": d[1],
                          "f1_lo": lo_[1], "f1_hi": hi_[1]})
        cmb, cmp_ = (sum(cms[m][b][u] for u in us) for m in ("cross+hmm", "pseudo_ft+hmm"))
        f1c = lambda cm: (lambda tp, r, p: np.where(r + p > 0, 2 * r * p / np.maximum(r + p, 1e-12), 0))(
            None, np.diag(cm) / np.maximum(cm.sum(1), 1), np.diag(cm) / np.maximum(cm.sum(0), 1))
        L.append("  per-class F1 change, pseudo_ft+hmm vs cross+hmm:     " +
                 ", ".join(f"{c} {v * 100:+.1f}" for c, v in zip(classes, f1c(cmp_) - f1c(cmb))))
        cmlp = sum(cms["label_ft_pc+hmm"][b][u] for u in us)
        L.append("  per-class F1 change, label_ft_pc+hmm vs cross+hmm:   " +
                 ", ".join(f"{c} {v * 100:+.1f}" for c, v in zip(classes, f1c(cmlp) - f1c(cmb))))
    report = "\n".join(L)
    print("\n" + report)
    open(os.path.join(args.out_dir, "summary.txt"), "w").write(report + "\n")
    cdf = pd.DataFrame(curve)
    cdf.to_csv(os.path.join(args.out_dir, "pseudo_curve.csv"), index=False)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4.6))
        for comp, c, ls in (("pseudo_ft+hmm - cross+hmm", "tab:green", "o--"),
                            ("pseudo_ft_pc+hmm - cross+hmm", "tab:green", "o-"),
                            ("label_ft+hmm - cross+hmm", "k", "s--"),
                            ("label_ft_pc+hmm - cross+hmm", "k", "s-")):
            d = cdf[cdf.comparison == comp]
            x = np.arange(len(d))
            ax.errorbar(x, d.d_f1, yerr=[d.d_f1 - d.f1_lo, d.f1_hi - d.d_f1], fmt=ls, color=c, capsize=3,
                        label=comp)
        ax.axhline(0, color="grey", lw=0.8)
        bins_shown = cdf[cdf.comparison == "pseudo_ft+hmm - cross+hmm"].bin
        ax.set_xticks(range(len(bins_shown))); ax.set_xticklabels(bins_shown)
        ax.set_xlabel("time distance to adaptation segment")
        ax.set_ylabel("macro-F1 gain over cross+hmm (pp)")
        ax.legend(fontsize=8); fig.tight_layout()
        fig.savefig(os.path.join(args.out_dir, "pseudo_curve.png"), dpi=150)
    except Exception as e:
        print("plotting skipped:", e)


if __name__ == "__main__":
    main()
