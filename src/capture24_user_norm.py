#!/usr/bin/env python3
"""
CAPTURE-24: can label-free, per-user feature normalization recover the gain of personalization?
================================================================================================
Reuses the features made by `capture24_prior_check.py prepare` and the same folds / split.

Conditions (all evaluated on the same odd blocks of each test user):
  cross_user          model trained on other users, raw features              (baseline)
  user_z              features z-scored with the user's OWN unlabeled windows  (no labels)
  user_robust         same, but median / IQR                                   (no labels)
  raw_plus_user_z     raw features concatenated with user_z                    (no labels)
  personalized_<h>h   cross_user model fine-tuned on <h> hours of the user's labeled even blocks
  personalized_all    fine-tuned on all labeled even blocks                    (reference)

Run from the folder that contains capture24_prior_check.py:
  python3 capture24_user_norm.py --feat-dir feats_walmsley --out-dir res_norm
  # leakage check: longer blocks and a buffer around block boundaries
  python3 capture24_user_norm.py --feat-dir feats_walmsley --out-dir res_norm_b120 --block-min 120 --buffer-min 10
"""
import argparse, os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from capture24_prior_check import (load_feats, full_proba, confusion, metrics_from_cm,
                                   make_model, finetune)

# name -> (statistic, keep raw features as well?)
VARIANTS = {"user_z": ("z", False), "user_robust": ("robust", False), "raw_plus_user_z": ("z", True)}


def user_stats(X, kind):
    """Per-user centre and scale, computed from ALL of the user's windows, labels never used."""
    if kind == "z":
        c, s = X.mean(0), X.std(0)
    else:
        c = np.median(X, 0)
        q75, q25 = np.percentile(X, [75, 25], axis=0)
        s = q75 - q25
    return c, np.where(s > 1e-8, s, 1.0)


def transform(X, st, keep_raw):
    Z = ((X - st[0]) / st[1]).astype(np.float32)
    return np.hstack([X, Z]) if keep_raw else Z


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--feat-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--val-frac", type=float, default=0.1,
                    help="kept identical to capture24_prior_check.py so the folds match")
    ap.add_argument("--block-min", type=float, default=60)
    ap.add_argument("--buffer-min", type=float, default=0,
                    help="drop windows this close to a block boundary from both A and B")
    ap.add_argument("--budgets", default="1,3,6", help="labeled hours for the personalization curve")
    ap.add_argument("--variants", default=",".join(VARIANTS), help="comma-separated subset of " + ",".join(VARIANTS))
    ap.add_argument("--max-windows-per-user", type=int, default=None)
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
    order = rng.permutation(users)  # same first draw as capture24_prior_check.py -> same folds
    folds = np.array_split(order, args.folds)
    os.makedirs(args.out_dir, exist_ok=True)

    block = max(1, int(round(args.block_min * 60 / meta["win_sec"])))
    buf = int(round(args.buffer_min * 60 / meta["win_sec"]))
    if 2 * buf >= block:
        sys.exit("--buffer-min too large for --block-min")
    budgets = [float(b) for b in args.budgets.split(",") if b.strip()]
    variants = [v for v in args.variants.split(",") if v]
    for v in variants:
        if v not in VARIANTS:
            sys.exit(f"unknown variant {v}")
    pers = [f"personalized_{b:g}h" for b in budgets] + ["personalized_all"]
    methods = ["cross_user"] + variants + pers
    print(f"{len(users)} users, {K} classes; block {args.block_min:g} min, buffer {args.buffer_min:g} min")

    kinds = {VARIANTS[v][0] for v in variants}
    ustats = {k: {u: user_stats(data[u][0], k) for u in users} for k in kinds}

    cms = {m: {} for m in methods}
    rows, used_hours = [], {p: [] for p in pers}

    for fi, test_users in enumerate(folds):
        rest = [u for u in order if u not in set(test_users)]
        n_val = max(2, int(round(args.val_frac * len(rest))))
        train_users = rest[n_val:]

        picks = []
        for u in train_users:
            n = len(data[u][1])
            idx = (np.sort(rng.choice(n, args.max_windows_per_user, replace=False))
                   if args.max_windows_per_user and n > args.max_windows_per_user else slice(None))
            picks.append((u, idx))
        ytr = np.concatenate([data[u][1][i] for u, i in picks])
        Xtr = np.concatenate([data[u][0][i] for u, i in picks])

        print(f"\nFold {fi + 1}/{args.folds}: {len(train_users)} train users, {len(test_users)} test users", flush=True)
        models = {"cross_user": make_model(args.seed).fit(Xtr, ytr)}
        for v in variants:
            kind, keep_raw = VARIANTS[v]
            Xv = np.concatenate([transform(data[u][0][i], ustats[kind][u], keep_raw) for u, i in picks])
            print(f"  training {v} ({Xv.shape[1]} features) ...", flush=True)
            models[v] = make_model(args.seed).fit(Xv, ytr)
            del Xv

        print(f"  evaluating + fine-tuning {len(test_users)} users ...", flush=True)
        for u in test_users:
            X, y, t = data[u]
            pos, blk = t % block, t // block
            inner = (pos >= buf) & (pos < block - buf)
            A, B = inner & (blk % 2 == 0), inner & (blk % 2 == 1)
            if A.sum() < 10 or B.sum() < 10:
                continue
            XB, yB = X[B], y[B]
            preds = {"cross_user": full_proba(models["cross_user"], XB, K).argmax(1)}
            for v in variants:
                kind, keep_raw = VARIANTS[v]
                preds[v] = full_proba(models[v], transform(XB, ustats[kind][u], keep_raw), K).argmax(1)

            a_blocks = np.unique(blk[A])
            for b, name in zip(budgets + [None], pers):
                if b is None:
                    mask = A
                else:
                    k = max(1, int(round(b * 60 / args.block_min)))
                    chosen = rng.choice(a_blocks, min(k, len(a_blocks)), replace=False)
                    mask = A & np.isin(blk, chosen)
                used_hours[name].append(mask.sum() * meta["win_sec"] / 3600)
                ft = finetune(models["cross_user"], X[mask], y[mask], Xtr, ytr, K,
                              args.ft_iter, args.ft_lr, args.ft_l2)
                preds[name] = full_proba(ft, XB, K).argmax(1)

            row = {"user": u, "n_eval": len(yB)}
            for m, p in preds.items():
                cm = confusion(yB, p, K)
                cms[m][u] = cm
                row[f"acc_{m}"], row[f"f1_{m}"] = metrics_from_cm(cm)
            rows.append(row)

    per_user = pd.DataFrame(rows).set_index("user")
    per_user.to_csv(os.path.join(args.out_dir, "per_user_results.csv"))
    eu = list(per_user.index)

    def pooled(us):
        return {m: metrics_from_cm(sum(cms[m][u] for u in us)) for m in methods}

    def deltas(pm, um):
        out = {}
        for m in methods[1:]:
            out[m] = np.array([pm[m][0] - pm["cross_user"][0], pm[m][1] - pm["cross_user"][1],
                               (um[f"f1_{m}"] - um["f1_cross_user"]).mean()])
        return out

    point_pm = pooled(eu)
    point = deltas(point_pm, per_user)
    boots = []
    for _ in range(args.n_boot):
        bu = rng.choice(eu, len(eu), replace=True)
        boots.append(deltas(pooled(bu), per_user.loc[bu]))

    L = ["=" * 86, f"Evaluation on odd {args.block_min:g}-min blocks (buffer {args.buffer_min:g} min), "
                   f"{len(eu)} users", "=" * 86,
         f"{'method':<22}{'labels used':>12}{'accuracy':>10}{'macro-F1':>10}{'user-mean F1':>14}"]
    for m in methods:
        lab = (f"{np.mean(used_hours[m]):.1f} h" if m in used_hours else "none")
        L.append(f"{m:<22}{lab:>12}{point_pm[m][0]:>10.4f}{point_pm[m][1]:>10.4f}"
                 f"{per_user[f'f1_{m}'].mean():>14.4f}")

    L += ["", "Difference vs cross_user, percentage points [95% bootstrap CI over users]:"]
    for m in methods[1:]:
        b = np.stack([x[m] for x in boots])
        lo, hi = np.percentile(b, [2.5, 97.5], axis=0) * 100
        d = point[m] * 100
        better = (per_user[f"f1_{m}"] > per_user["f1_cross_user"]).sum()
        L.append(f"  {m:<20} acc {d[0]:+5.2f} [{lo[0]:+.2f},{hi[0]:+.2f}]  F1 {d[1]:+5.2f} "
                 f"[{lo[1]:+.2f},{hi[1]:+.2f}]  userF1 {d[2]:+5.2f} [{lo[2]:+.2f},{hi[2]:+.2f}]  "
                 f"better {better}/{len(per_user)}")

    L += ["", "Share of the personalized_all gain recovered (user-mean F1) [95% CI]:"]
    for m in methods[1:-1]:
        r = np.array([x[m][2] / x["personalized_all"][2] if abs(x["personalized_all"][2]) > 1e-6 else np.nan
                      for x in boots])
        lo, hi = np.nanpercentile(r, [2.5, 97.5])
        L.append(f"  {m:<20} {point[m][2] / point['personalized_all'][2]:>7.1%}   [{lo:.1%}, {hi:.1%}]")

    show = ["cross_user"] + variants + ["personalized_all"]
    recall = pd.DataFrame({m: np.diag(sum(cms[m][u] for u in eu)) /
                           np.maximum(sum(cms[m][u] for u in eu).sum(1), 1) for m in show}, index=classes)
    L += ["", "Per-class recall:", recall.round(3).to_string()]
    for m in show:
        cm = sum(cms[m][u] for u in eu)
        pd.DataFrame(cm / np.maximum(cm.sum(1, keepdims=True), 1), index=classes,
                     columns=classes).to_csv(os.path.join(args.out_dir, f"confusion_{m}.csv"))

    report = "\n".join(L)
    print("\n" + report)
    open(os.path.join(args.out_dir, "summary.txt"), "w").write(report + "\n")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6.5, 4.5))
        xs = [np.mean(used_hours[p]) for p in pers]
        ys = [per_user[f"f1_{p}"].mean() for p in pers]
        ax.plot(xs, ys, "o-", color="k", label="personalized (labeled hours)")
        ax.axhline(per_user["f1_cross_user"].mean(), color="grey", ls="--", label="cross_user")
        for v, c in zip(variants, ["tab:blue", "tab:orange", "tab:green"]):
            ax.axhline(per_user[f"f1_{v}"].mean(), color=c, ls=":", label=f"{v} (no labels)")
        ax.set_xlabel("labeled hours from the target user")
        ax.set_ylabel("user-mean macro-F1")
        ax.legend(fontsize=8); fig.tight_layout()
        fig.savefig(os.path.join(args.out_dir, "label_budget_curve.png"), dpi=150)
    except Exception as e:
        print("plotting skipped:", e)


if __name__ == "__main__":
    main()
