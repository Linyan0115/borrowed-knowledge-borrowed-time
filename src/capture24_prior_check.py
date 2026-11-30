#!/usr/bin/env python3
"""
CAPTURE-24 label-shift check
============================
Question: how much of the cross-user performance gap can be recovered purely by
correcting the class prior of each new user?

Two subcommands:

  prepare : raw P*.csv.gz -> per-user windowed features (.npz), one-off and cached
  run     : per-user prior statistics + cross-user / within-user models
            + prior-correction variants + per-user fine-tuned reference,
            interleaved-block evaluation, bootstrap CIs, confusion matrices

Example:
  python capture24_prior_check.py prepare \
      --data-dir capture24/ --label-dict capture24/annotation-label-dictionary.csv \
      --label-col label:Walmsley2020 --out-dir feats_walmsley

  python capture24_prior_check.py run --feat-dir feats_walmsley --out-dir results_walmsley
"""
import argparse, glob, json, os, sys
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp

# ----------------------------------------------------------------------------
# prepare
# ----------------------------------------------------------------------------

def extract_features(xyz, fs):
    """xyz: (n_windows, W, 3) in g. Returns (n_windows, n_feats) float32."""
    x, y, z = xyz[..., 0], xyz[..., 1], xyz[..., 2]
    vm = np.sqrt(x ** 2 + y ** 2 + z ** 2)
    out = []
    for s in (x, y, z, vm):
        out += [s.mean(1), s.std(1)]
        out += list(np.percentile(s, [10, 25, 50, 75, 90], axis=1))
    out.append(np.clip(vm - 1.0, 0, None).mean(1))  # ENMO

    def corr(a, b):
        a = a - a.mean(1, keepdims=True)
        b = b - b.mean(1, keepdims=True)
        return (a * b).sum(1) / (np.sqrt((a * a).sum(1) * (b * b).sum(1)) + 1e-8)

    out += [corr(x, y), corr(x, z), corr(y, z)]

    vmc = vm - vm.mean(1, keepdims=True)
    spec = np.abs(np.fft.rfft(vmc, axis=1)) ** 2
    freqs = np.fft.rfftfreq(vm.shape[1], d=1.0 / fs)
    band = (freqs >= 0.3) & (freqs <= 15)
    sb, fb = spec[:, band], freqs[band]
    out += [fb[sb.argmax(1)], np.log1p(sb.max(1)), np.log1p(sb.sum(1))]

    lag = int(fs)  # 1 s autocorrelation
    out.append((vmc[:, :-lag] * vmc[:, lag:]).sum(1) / ((vmc * vmc).sum(1) + 1e-8))
    return np.stack(out, 1).astype(np.float32)


def prepare(args):
    ld = pd.read_csv(args.label_dict, dtype=str)
    if "annotation" not in ld.columns or args.label_col not in ld.columns:
        print("Columns in label dictionary:", list(ld.columns))
        sys.exit(f"Need 'annotation' and '{args.label_col}'. Pick --label-col from the list above.")
    mapping = ld.set_index("annotation")[args.label_col]
    classes = sorted(mapping.dropna().unique().tolist())
    cls2id = {c: i for i, c in enumerate(classes)}
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "meta.json"), "w") as f:
        json.dump({"classes": classes, "label_col": args.label_col,
                   "win_sec": args.win_sec, "fs": args.fs, "purity": args.purity}, f, indent=2)

    import re
    files = sorted(set(glob.glob(os.path.join(args.data_dir, "P*.csv.gz")) +
                       glob.glob(os.path.join(args.data_dir, "P*_csv.gz"))))
    if not files:
        sys.exit(f"No P*.csv.gz / P*_csv.gz found in {args.data_dir}")
    print(f"found {len(files)} participant files")
    # fixed categories = dictionary annotations (fast, low memory); strings not in it become NaN
    ann_dtype = pd.CategoricalDtype(categories=mapping.index.unique().tolist())
    W = int(args.win_sec * args.fs)
    for k, fpath in enumerate(files):
        pid = re.match(r"(P\d+)", os.path.basename(fpath)).group(1)
        out = os.path.join(args.out_dir, f"{pid}.npz")
        if os.path.exists(out):
            continue
        df = pd.read_csv(fpath, usecols=["x", "y", "z", "annotation"],
                         dtype={"x": "float32", "y": "float32", "z": "float32", "annotation": ann_dtype})
        # map on categories (fast): annotation -> label -> class id
        cats = df["annotation"].cat.categories
        cat_ids = pd.Series(cats).map(mapping).map(cls2id).fillna(-1).astype(np.int64).to_numpy()
        codes = df["annotation"].cat.codes.to_numpy()
        ids = np.where(codes >= 0, cat_ids[np.clip(codes, 0, None)], -1)
        n = len(df) // W
        xyz = df[["x", "y", "z"]].to_numpy()[: n * W].reshape(n, W, 3)
        ids = ids[: n * W].reshape(n, W)
        m = stats.mode(ids, axis=1, keepdims=False)
        keep = (m.mode >= 0) & (m.count / W >= args.purity) & ~np.isnan(xyz).any(axis=(1, 2))
        X = extract_features(xyz[keep], args.fs)
        np.savez_compressed(out, X=X, y=m.mode[keep].astype(np.int16),
                            t=np.nonzero(keep)[0].astype(np.int32))
        print(f"[{k + 1}/{len(files)}] {pid}: {keep.sum()} / {n} windows kept "
              f"({(codes >= 0).mean():.1%} of samples annotated)", flush=True)


# ----------------------------------------------------------------------------
# run: helpers
# ----------------------------------------------------------------------------

def load_feats(feat_dir):
    meta = json.load(open(os.path.join(feat_dir, "meta.json")))
    data = {}
    for f in sorted(glob.glob(os.path.join(feat_dir, "P*.npz"))):
        d = np.load(f)
        order = np.argsort(d["t"])  # time order, needed for first/second half split
        data[os.path.basename(f)[:-4]] = (d["X"][order], d["y"][order].astype(int), d["t"][order])
    return meta, data


def full_proba(model, X, K):
    """predict_proba mapped onto all K classes (in case a class is absent from training)."""
    P = np.full((len(X), K), 1e-12)
    P[:, model.classes_] = model.predict_proba(X)
    return P / P.sum(1, keepdims=True)


def fit_temperature(P, y):
    logp = np.log(np.clip(P, 1e-12, None))

    def nll(T):
        z = logp / T
        z = z - logsumexp(z, axis=1, keepdims=True)
        return -z[np.arange(len(y)), y].mean()

    return minimize_scalar(nll, bounds=(0.05, 20), method="bounded").x


def apply_temperature(P, T):
    z = np.log(np.clip(P, 1e-12, None)) / T
    return np.exp(z - logsumexp(z, axis=1, keepdims=True))


def prior_from_labels(y, K, alpha):
    c = np.bincount(y, minlength=K).astype(float) + alpha
    return c / c.sum()


def adjust(P, pi_s, pi_t):
    Q = P * (pi_t / pi_s)[None, :]
    return Q / Q.sum(1, keepdims=True)


def em_prior(P, pi_s, iters=500, tol=1e-7):
    """Saerens et al. (2002) EM estimate of the target prior from unlabeled data."""
    pi = pi_s.copy()
    for _ in range(iters):
        new = adjust(P, pi_s, pi).mean(0)
        if np.abs(new - pi).max() < tol:
            pi = new
            break
        pi = new
    pi = np.clip(pi, 1e-6, None)
    return pi / pi.sum()


def confusion(y, p, K):
    return np.bincount(y * K + p, minlength=K * K).reshape(K, K)


def metrics_from_cm(cm):
    acc = np.trace(cm) / cm.sum()
    tp = np.diag(cm).astype(float)
    support = cm.sum(1)
    pred = cm.sum(0)
    present = support > 0
    f1 = np.where(present, 2 * tp / np.maximum(support + pred, 1), np.nan)
    return acc, np.nanmean(f1[present])


def js_div(p, q):
    m = 0.5 * (p + q)
    def kl(a, b):
        nz = a > 0
        return np.sum(a[nz] * np.log(a[nz] / b[nz]))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def make_model(seed):
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, random_state=seed)


# ----------------------------------------------------------------------------
# run
# ----------------------------------------------------------------------------

METHODS = ["cross_user", "pooled_test_prior", "oracle_prior", "block_labeled_prior",
           "em_prior", "personalized"]


def finetune(base, XA, yA, Xpool, ypool, K, extra_iter, lr, l2):
    """Continue boosting the cross-user model on one user's labeled blocks (warm start).
    Classes absent from the user get one near-zero-weight sample so the class set matches."""
    import copy
    miss = [c for c in range(K) if c in set(base.classes_) and c not in set(yA)]
    idx = [np.nonzero(ypool == c)[0][0] for c in miss]
    Xf = np.concatenate([XA, Xpool[idx]]) if idx else XA
    yf = np.concatenate([yA, ypool[idx]]) if idx else yA
    w = np.concatenate([np.ones(len(yA)), np.full(len(idx), 1e-8)])
    m = copy.deepcopy(base)
    # strong L2 matters: the base model is confident, so hessians are ~0 and
    # unregularized Newton leaf values explode on a single user's data
    m.set_params(warm_start=True, max_iter=base.n_iter_ + extra_iter, early_stopping=False,
                 learning_rate=lr, l2_regularization=l2, max_leaf_nodes=15, min_samples_leaf=20)
    return m.fit(Xf, yf, sample_weight=w)


def run(args):
    meta, data = load_feats(args.feat_dir)
    classes, K = meta["classes"], len(meta["classes"])
    users = sorted(data)
    rng = np.random.default_rng(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"{len(users)} users, {K} classes: {classes}")
    block = max(1, int(round(args.block_min * 60 / meta["win_sec"])))  # windows per block

    # ---- 1) per-user class proportions ------------------------------------
    prop = np.stack([np.bincount(data[u][1], minlength=K) / len(data[u][1]) for u in users])
    prop_df = pd.DataFrame(prop, index=users, columns=classes)
    prop_df.to_csv(os.path.join(args.out_dir, "user_class_proportions.csv"))
    pooled = np.concatenate([data[u][1] for u in users])
    pooled_prior = np.bincount(pooled, minlength=K) / len(pooled)
    js = np.array([js_div(prop[i], pooled_prior) for i in range(len(users))])
    desc = prop_df.describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9]).T
    desc["pooled"] = pooled_prior
    desc["cv"] = desc["std"] / desc["mean"]
    desc.to_csv(os.path.join(args.out_dir, "class_proportion_stats.csv"))
    print("\nPer-class proportion across users:\n", desc[["pooled", "10%", "50%", "90%", "cv"]].round(3))
    print(f"\nJS divergence (user prior vs pooled prior): median {np.median(js):.4f}, "
          f"90th pct {np.percentile(js, 90):.4f}, max {js.max():.4f}")

    if args.stats_only or len(users) < 3 * args.folds:
        if not args.stats_only:
            print(f"\nOnly {len(users)} users: need >= {3 * args.folds} for {args.folds}-fold "
                  "cross-user evaluation. Stopping after descriptive statistics.")
        return

    # ---- 2) models ---------------------------------------------------------
    order = rng.permutation(users)
    folds = np.array_split(order, args.folds)
    cms = {m: {} for m in METHODS}
    per_user_rows = []
    within_prior_shift = []  # JS(prior of A blocks, prior of B blocks) per user

    for fi, test_users in enumerate(folds):
        rest = [u for u in order if u not in set(test_users)]
        n_val = max(2, int(round(args.val_frac * len(rest))))
        val_users, train_users = rest[:n_val], rest[n_val:]

        def stack(us, sub=None):
            Xs, ys = [], []
            for u in us:
                X, y, _ = data[u]
                if sub is not None and len(y) > sub:
                    idx = np.sort(rng.choice(len(y), sub, replace=False))
                    X, y = X[idx], y[idx]
                Xs.append(X); ys.append(y)
            return np.concatenate(Xs), np.concatenate(ys)

        Xtr, ytr = stack(train_users, args.max_windows_per_user)
        Xva, yva = stack(val_users, args.max_windows_per_user)
        pi_s = prior_from_labels(ytr, K, alpha=1.0)

        # interleaved blocks: even blocks -> A (labeled for adaptation), odd -> B (evaluation)
        split = {}
        for u in test_users:
            X, y, t = data[u]
            a = (t // block) % 2 == 0
            split[u] = (X[a], y[a], X[~a], y[~a])
        yB_all = np.concatenate([split[u][3] for u in test_users])
        pi_pool_test = prior_from_labels(yB_all, K, args.alpha)

        print(f"\nFold {fi + 1}/{args.folds}: train {len(train_users)} users ({len(ytr)} windows), "
              f"val {len(val_users)}, test {len(test_users)}", flush=True)
        cross = make_model(args.seed).fit(Xtr, ytr)
        T = fit_temperature(full_proba(cross, Xva, K), yva)
        print(f"  temperature {T:.2f}; fine-tuning {len(test_users)} users ...", flush=True)

        for u in test_users:
            XA, yA, XB, yB = split[u]
            if len(yA) < 10 or len(yB) < 10:
                continue
            P = apply_temperature(full_proba(cross, XB, K), T)
            ft = finetune(cross, XA, yA, Xtr, ytr, K, args.ft_iter, args.ft_lr, args.ft_l2)
            preds = {
                "cross_user": P.argmax(1),
                "pooled_test_prior": adjust(P, pi_s, pi_pool_test).argmax(1),
                "oracle_prior": adjust(P, pi_s, prior_from_labels(yB, K, args.alpha)).argmax(1),
                "block_labeled_prior": adjust(P, pi_s, prior_from_labels(yA, K, args.alpha)).argmax(1),
                "em_prior": adjust(P, pi_s, em_prior(P, pi_s)).argmax(1),
                "personalized": full_proba(ft, XB, K).argmax(1),
            }
            pA = np.bincount(yA, minlength=K) / len(yA)
            pB = np.bincount(yB, minlength=K) / len(yB)
            within_prior_shift.append(js_div(pA, pB))
            row = {"user": u, "n_A": len(yA), "n_B": len(yB),
                   "js_B_to_train_prior": js_div(pB, pi_s), "js_A_to_B": within_prior_shift[-1]}
            for m, p in preds.items():
                cm = confusion(yB, p, K)
                cms[m][u] = cm
                row[f"acc_{m}"], row[f"f1_{m}"] = metrics_from_cm(cm)
            per_user_rows.append(row)

    per_user = pd.DataFrame(per_user_rows).set_index("user")
    per_user.to_csv(os.path.join(args.out_dir, "per_user_results.csv"))
    eval_users = list(per_user.index)

    # ---- 3) raw deltas vs cross_user with bootstrap CIs over users --------
    def pooled_metrics(us):
        return {m: metrics_from_cm(sum(cms[m][u] for u in us)) for m in METHODS}

    point = pooled_metrics(eval_users)
    boot = []
    for _ in range(args.n_boot):
        bu = rng.choice(eval_users, len(eval_users), replace=True)
        pm = pooled_metrics(bu)
        um = per_user.loc[bu]
        boot.append({m: (pm[m][0] - pm["cross_user"][0], pm[m][1] - pm["cross_user"][1],
                         (um[f"f1_{m}"] - um["f1_cross_user"]).mean()) for m in METHODS[1:]})

    L = ["=" * 78, f"Evaluation on odd {args.block_min:g}-min blocks of each test user "
                   f"(even blocks = labeled data for adaptation)", "=" * 78,
         f"{'method':<22}{'accuracy':>10}{'macro-F1':>10}{'user-mean F1':>14}"]
    for m in METHODS:
        L.append(f"{m:<22}{point[m][0]:>10.4f}{point[m][1]:>10.4f}{per_user[f'f1_{m}'].mean():>14.4f}")
    L += ["", "Difference vs cross_user, percentage points [95% bootstrap CI over users]; "
              "'better' = users whose own macro-F1 improves:"]
    for m in METHODS[1:]:
        b = np.array([x[m] for x in boot])
        lo, hi = np.percentile(b, [2.5, 97.5], axis=0) * 100
        d = (point[m][0] - point["cross_user"][0], point[m][1] - point["cross_user"][1],
             (per_user[f"f1_{m}"] - per_user["f1_cross_user"]).mean())
        better = (per_user[f"f1_{m}"] > per_user["f1_cross_user"]).sum()
        L.append(f"  {m:<20} acc {d[0]*100:+5.2f} [{lo[0]:+.2f},{hi[0]:+.2f}]  "
                 f"F1 {d[1]*100:+5.2f} [{lo[1]:+.2f},{hi[1]:+.2f}]  "
                 f"userF1 {d[2]*100:+5.2f} [{lo[2]:+.2f},{hi[2]:+.2f}]  better {better}/{len(per_user)}")
    gain = per_user["f1_oracle_prior"] - per_user["f1_cross_user"]
    rho, pval = stats.spearmanr(per_user["js_B_to_train_prior"], gain)
    L += ["", f"Within-user prior shift, JS(prior of A blocks, prior of B blocks): median "
              f"{np.median(within_prior_shift):.4f} (compare with between-user median {np.median(js):.4f})",
          f"Spearman(per-user JS to train prior, per-user F1 gain from oracle prior) = "
          f"{rho:.3f} (p = {pval:.2g}, n = {len(per_user)})"]

    # ---- 4) confusion matrices -------------------------------------------
    for m in ("cross_user", "personalized"):
        cm = sum(cms[m][u] for u in eval_users)
        cmn = pd.DataFrame(cm / np.maximum(cm.sum(1, keepdims=True), 1), index=classes, columns=classes)
        cmn.to_csv(os.path.join(args.out_dir, f"confusion_{m}.csv"))
        L += ["", f"Row-normalized confusion matrix, {m} (rows = true, cols = predicted):",
              cmn.round(3).to_string()]
    report = "\n".join(L)
    print("\n" + report)
    open(os.path.join(args.out_dir, "summary.txt"), "w").write(report + "\n")

    # ---- 5) plots ---------------------------------------------------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        srt = prop_df.sort_values(classes[int(np.argmax(pooled_prior))])
        fig, ax = plt.subplots(figsize=(max(6, K * 0.9), 8))
        im = ax.imshow(srt.values, aspect="auto", cmap="viridis")
        ax.set_xticks(range(K)); ax.set_xticklabels(classes, rotation=45, ha="right")
        ax.set_ylabel("users (sorted)"); ax.set_title("Per-user class proportions")
        fig.colorbar(im); fig.tight_layout()
        fig.savefig(os.path.join(args.out_dir, "user_class_proportions.png"), dpi=150)

        fig, ax = plt.subplots(figsize=(6, 4.5))
        ax.scatter(per_user["js_B_to_train_prior"], gain, s=14)
        ax.axhline(0, color="grey", lw=0.8)
        ax.set_xlabel("JS divergence: user prior vs training prior")
        ax.set_ylabel("macro-F1 gain from oracle prior")
        ax.set_title(f"Spearman rho = {rho:.2f}")
        fig.tight_layout()
        fig.savefig(os.path.join(args.out_dir, "js_vs_oracle_gain.png"), dpi=150)
    except Exception as e:
        print("plotting skipped:", e)


# ----------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prepare")
    p.add_argument("--data-dir", required=True)
    p.add_argument("--label-dict", required=True)
    p.add_argument("--label-col", required=True, help="column of annotation-label-dictionary.csv")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--win-sec", type=float, default=10)
    p.add_argument("--fs", type=float, default=100)
    p.add_argument("--purity", type=float, default=0.9,
                   help="min fraction of samples in a window sharing the majority label")

    r = sub.add_parser("run")
    r.add_argument("--feat-dir", required=True)
    r.add_argument("--out-dir", required=True)
    r.add_argument("--folds", type=int, default=5)
    r.add_argument("--val-frac", type=float, default=0.1)
    r.add_argument("--alpha", type=float, default=0.5, help="pseudo-count when estimating priors from labels")
    r.add_argument("--max-windows-per-user", type=int, default=None,
                   help="subsample training windows per user for speed (e.g. 3000)")
    r.add_argument("--n-boot", type=int, default=1000)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--stats-only", action="store_true", help="only per-user class-proportion statistics")
    r.add_argument("--block-min", type=float, default=60,
                   help="block length (minutes) for interleaved A/B split of each test user")
    r.add_argument("--ft-l2", type=float, default=10.0, help="L2 regularization for personalization rounds")
    r.add_argument("--ft-iter", type=int, default=30, help="extra boosting rounds for personalization")
    r.add_argument("--ft-lr", type=float, default=0.05, help="learning rate for personalization rounds")

    args = ap.parse_args()
    prepare(args) if args.cmd == "prepare" else run(args)


if __name__ == "__main__":
    main()
