#!/usr/bin/env python3
"""
CAPTURE-24 main table: label-based personalization vs label-free temporal adaptation,
all evaluated on the SAME windows.
=====================================================================================
Protocol (leakage-controlled): each test user's recording is cut into --block-min blocks;
even blocks = A (their labels may be used for personalization), odd blocks = B (evaluation);
windows within --buffer-min of a block boundary are dropped from both A and B.
Temporal methods run over the user's whole unlabeled sequence (labels are never used) and are
scored on B only, so every method is compared on exactly the same windows.

Methods
  cross_user               per-window prediction of the cross-user model           (baseline)
  local_prior              online, causal local-prior re-weighting                 (0 labels)
  hmm_forward              online HMM filtering                                    (0 labels)
  hmm_smooth               offline forward-backward                                (0 labels, not online)
  personalized             fine-tuned on the user's A labels (+ replay)            (A labels)
  personalized+hmm         personalized model followed by online HMM filtering     (A labels)
Hyper-parameters (W, lam for local_prior; beta for the HMMs) are tuned on validation users.

Run from the folder that contains the other capture24_*.py scripts:
  python3 capture24_main_table.py --feat-dir feats_walmsley --out-dir res_main_walmsley
"""
import argparse, os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from capture24_prior_check import (load_feats, full_proba, confusion, metrics_from_cm, make_model,
                                   fit_temperature, apply_temperature, prior_from_labels)
from capture24_temporal_adapt import transition_matrix, gap_powers, hmm, local_prior
from capture24_time_decay import finetune_replay, replay_sample

METHODS = ["cross_user", "local_prior", "hmm_forward", "hmm_smooth", "personalized", "personalized+hmm"]
ONLINE = {"cross_user": "yes", "local_prior": "yes", "hmm_forward": "yes", "hmm_smooth": "no",
          "personalized": "yes", "personalized+hmm": "yes"}


def select_score(cm, how):
    acc, f1 = metrics_from_cm(cm)
    return {"f1": f1, "acc": acc, "mean": 0.5 * (acc + f1)}[how]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--feat-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--block-min", type=float, default=120)
    ap.add_argument("--buffer-min", type=float, default=10)
    ap.add_argument("--max-gap-min", type=float, default=10)
    ap.add_argument("--W-grid", default="2,5,10,20,30")
    ap.add_argument("--lam-grid", default="0.5,0.75,1.0")
    ap.add_argument("--beta-grid", default="0,0.25,0.5,0.75,1.0")
    ap.add_argument("--select", default="mean", choices=["f1", "acc", "mean"],
                    help="validation criterion: macro-F1, accuracy, or their mean (default)")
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
    order = rng.permutation(users)  # same folds as the other scripts
    folds = np.array_split(order, args.folds)
    os.makedirs(args.out_dir, exist_ok=True)

    wpm = 60 / meta["win_sec"]
    block = max(1, int(round(args.block_min * wpm)))
    buf = int(round(args.buffer_min * wpm))
    max_gap = max(1, int(round(args.max_gap_min * wpm)))
    Wg = [float(x) for x in args.W_grid.split(",")]
    Lg = [float(x) for x in args.lam_grid.split(",")]
    Bg = [float(x) for x in args.beta_grid.split(",")]
    print(f"{len(users)} users, {K} classes; block {args.block_min:g} min, buffer {args.buffer_min:g} min; "
          f"select by {args.select}")

    cms = {m: {} for m in METHODS}
    params, label_hours = [], []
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

        def val_cm(fn):
            return sum(confusion(data[u][1], fn(Pv[u], data[u][2]).argmax(1), K) for u in val_users)

        best_lp = max(((W, lam) for W in Wg for lam in Lg),
                      key=lambda p: select_score(val_cm(lambda P, t: local_prior(P, t, pi_s, p[0] * wpm, p[1])),
                                                 args.select))
        beta_f = max(Bg, key=lambda b: select_score(
            val_cm(lambda P, t: hmm(P, t, pi_s, A_pow, max_gap, False, b)), args.select))
        beta_s = max(Bg, key=lambda b: select_score(
            val_cm(lambda P, t: hmm(P, t, pi_s, A_pow, max_gap, True, b)), args.select))
        params.append({"fold": fi + 1, "T": round(T, 3), "W_min": best_lp[0], "lam": best_lp[1],
                       "beta_forward": beta_f, "beta_smooth": beta_s})
        print(f"  T {T:.2f}; local_prior W={best_lp[0]:g} min lam={best_lp[1]:g}; "
              f"beta forward={beta_f:g} smooth={beta_s:g}", flush=True)
        print(f"  evaluating + personalizing {len(test_users)} users ...", flush=True)

        for u in test_users:
            X, y, t = data[u]
            pos, blk = t % block, t // block
            inner = (pos >= buf) & (pos < block - buf)
            A, B = inner & (blk % 2 == 0), inner & (blk % 2 == 1)
            if A.sum() < 30 or B.sum() < 10:
                continue
            P = apply_temperature(full_proba(model, X, K), T)
            Xr, yr = replay_sample(Xtr, ytr, args.replay, K, rng)
            ft = finetune_replay(model, X[A], y[A], Xr, yr, args.ft_iter, args.ft_lr, args.ft_l2, args.share)
            Pft = full_proba(ft, X, K)
            label_hours.append(A.sum() / wpm / 60)
            preds = {
                "cross_user": P.argmax(1),
                "local_prior": local_prior(P, t, pi_s, best_lp[0] * wpm, best_lp[1]).argmax(1),
                "hmm_forward": hmm(P, t, pi_s, A_pow, max_gap, False, beta_f).argmax(1),
                "hmm_smooth": hmm(P, t, pi_s, A_pow, max_gap, True, beta_s).argmax(1),
                "personalized": Pft.argmax(1),
                "personalized+hmm": hmm(Pft, t, pi_s, A_pow, max_gap, False, beta_f).argmax(1),
            }
            for m, p in preds.items():
                cms[m][u] = confusion(y[B], p[B], K)

    eu = sorted(cms["cross_user"])
    uf = {m: {u: metrics_from_cm(cms[m][u])[1] for u in eu} for m in METHODS}

    def pooled(us):
        return {m: metrics_from_cm(sum(cms[m][u] for u in us)) for m in METHODS}

    pt = pooled(eu)
    boots = []
    for _ in range(args.n_boot):
        bu = rng.choice(eu, len(eu), replace=True)
        p = pooled(bu)
        boots.append([[p[m][0] - p["cross_user"][0], p[m][1] - p["cross_user"][1],
                       np.mean([uf[m][u] - uf["cross_user"][u] for u in bu])] for m in METHODS[1:]])
    boots = np.array(boots) * 100

    lab = {"personalized": f"{np.mean(label_hours):.1f} h", "personalized+hmm": f"{np.mean(label_hours):.1f} h"}
    L = ["=" * 92, f"Main table: {len(eu)} test users, odd {args.block_min:g}-min blocks, "
                   f"buffer {args.buffer_min:g} min (identical windows for all methods)", "=" * 92,
         f"{'method':<18}{'labels':>9}{'online':>8}{'accuracy':>10}{'macro-F1':>10}{'user-mean F1':>14}"]
    for m in METHODS:
        L.append(f"{m:<18}{lab.get(m, '0'):>9}{ONLINE[m]:>8}{pt[m][0]:>10.4f}{pt[m][1]:>10.4f}"
                 f"{np.mean(list(uf[m].values())):>14.4f}")
    L += ["", "Difference vs cross_user, percentage points [95% bootstrap CI over users]:"]
    table_rows = []
    for j, m in enumerate(METHODS[1:]):
        d = [(pt[m][0] - pt["cross_user"][0]) * 100, (pt[m][1] - pt["cross_user"][1]) * 100,
             np.mean([uf[m][u] - uf["cross_user"][u] for u in eu]) * 100]
        lo, hi = np.percentile(boots[:, j], [2.5, 97.5], axis=0)
        better = sum(uf[m][u] > uf["cross_user"][u] for u in eu)
        L.append(f"  {m:<16} acc {d[0]:+5.2f} [{lo[0]:+.2f},{hi[0]:+.2f}]  F1 {d[1]:+5.2f} "
                 f"[{lo[1]:+.2f},{hi[1]:+.2f}]  userF1 {d[2]:+5.2f} [{lo[2]:+.2f},{hi[2]:+.2f}]  "
                 f"better {better}/{len(eu)}")
        table_rows.append({"method": m, "d_acc": d[0], "d_acc_lo": lo[0], "d_acc_hi": hi[0],
                           "d_f1": d[1], "d_f1_lo": lo[1], "d_f1_hi": hi[1],
                           "d_userf1": d[2], "d_userf1_lo": lo[2], "d_userf1_hi": hi[2], "better": better})

    # key comparison for the story: label-free online HMM vs label-based personalization
    diff = np.array([uf["hmm_forward"][u] - uf["personalized"][u] for u in eu]) * 100
    bd = [np.mean(rng.choice(diff, len(diff), replace=True)) for _ in range(args.n_boot)]
    L += ["", f"hmm_forward (0 labels) minus personalized ({lab['personalized']} labels), user-mean F1: "
              f"{diff.mean():+.2f} pp [{np.percentile(bd, 2.5):+.2f},{np.percentile(bd, 97.5):+.2f}], "
              f"hmm_forward better for {(diff > 0).sum()}/{len(diff)} users"]

    f1s = {}
    for m in METHODS:
        cm = sum(cms[m][u] for u in eu)
        tp = np.diag(cm).astype(float)
        rec, prec = tp / np.maximum(cm.sum(1), 1), tp / np.maximum(cm.sum(0), 1)
        f1s[m] = np.where(rec + prec > 0, 2 * rec * prec / np.maximum(rec + prec, 1e-12), 0)
    per_class = pd.DataFrame(f1s, index=classes)
    per_class.to_csv(os.path.join(args.out_dir, "per_class_f1.csv"))
    L += ["", "Per-class F1:", per_class.round(3).to_string(), "",
          "Tuned on validation users:", pd.DataFrame(params).to_string(index=False)]

    report = "\n".join(L)
    print("\n" + report)
    open(os.path.join(args.out_dir, "summary.txt"), "w").write(report + "\n")
    pd.DataFrame(table_rows).to_csv(os.path.join(args.out_dir, "main_table_deltas.csv"), index=False)
    pd.DataFrame(uf).to_csv(os.path.join(args.out_dir, "per_user_f1.csv"))


if __name__ == "__main__":
    main()
