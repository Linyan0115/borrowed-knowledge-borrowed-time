#!/usr/bin/env python3
"""
CAPTURE-24 label-shift check
============================
Question: how much of the cross-user performance gap can be recovered purely by
correcting the class prior of each new user?

Two subcommands:

  prepare : raw P*.csv.gz -> per-user windowed features (.npz), one-off and cached
  run     : per-user prior statistics + cross-user / within-user models
            + oracle / semi-oracle / EM prior correction, with bootstrap CIs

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
        data[os.path.basename(f)[:-4]] = (d["X"][order], d["y"][order].astype(int))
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

METHODS = ["cross_user", "oracle_prior", "half_labeled_prior", "em_prior", "within_user"]


def run(args):
    meta, data = load_feats(args.feat_dir)
    classes, K = meta["classes"], len(meta["classes"])
    users = sorted(data)
    rng = np.random.default_rng(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"{len(users)} users, {K} classes: {classes}")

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

    # ---- 2) cross-user models + prior correction --------------------------
    order = rng.permutation(users)
    folds = np.array_split(order, args.folds)
    cms = {m: {} for m in METHODS}  # method -> user -> confusion matrix
    per_user_rows = []

    for fi, test_users in enumerate(folds):
        rest = [u for u in order if u not in set(test_users)]
        n_val = max(2, int(round(args.val_frac * len(rest))))
        val_users, train_users = rest[:n_val], rest[n_val:]

        def stack(us, sub=None):
            Xs, ys = [], []
            for u in us:
                X, y = data[u]
                if sub is not None and len(y) > sub:
                    idx = np.sort(rng.choice(len(y), sub, replace=False))
                    X, y = X[idx], y[idx]
                Xs.append(X); ys.append(y)
            return np.concatenate(Xs), np.concatenate(ys)

        Xtr, ytr = stack(train_users, args.max_windows_per_user)
        Xva, yva = stack(val_users, args.max_windows_per_user)
        pi_s = prior_from_labels(ytr, K, alpha=1.0)

        # test users: first half (time-ordered) -> "A", second half -> "B" (evaluation)
        halves = {}
        for u in test_users:
            X, y = data[u]
            h = len(y) // 2
            halves[u] = (X[:h], y[:h], X[h:], y[h:])

        print(f"\nFold {fi + 1}/{args.folds}: train {len(train_users)} users ({len(ytr)} windows), "
              f"val {len(val_users)}, test {len(test_users)}")

        cross = make_model(args.seed).fit(Xtr, ytr)
        T_cross = fit_temperature(full_proba(cross, Xva, K), yva)

        XA = np.concatenate([halves[u][0] for u in test_users])
        yA = np.concatenate([halves[u][1] for u in test_users])
        within = make_model(args.seed).fit(np.concatenate([Xtr, XA]), np.concatenate([ytr, yA]))
        T_within = fit_temperature(full_proba(within, Xva, K), yva)
        print(f"  temperatures: cross {T_cross:.2f}, within {T_within:.2f}")

        for u in test_users:
            _, yA_u, XB, yB = halves[u]
            P = apply_temperature(full_proba(cross, XB, K), T_cross)
            preds = {
                "cross_user": P.argmax(1),
                "oracle_prior": adjust(P, pi_s, prior_from_labels(yB, K, args.alpha)).argmax(1),
                "half_labeled_prior": adjust(P, pi_s, prior_from_labels(yA_u, K, args.alpha)).argmax(1),
                "em_prior": adjust(P, pi_s, em_prior(P, pi_s)).argmax(1),
                "within_user": apply_temperature(full_proba(within, XB, K), T_within).argmax(1),
            }
            row = {"user": u, "n_eval": len(yB),
                   "js_to_train_prior": js_div(np.bincount(yB, minlength=K) / len(yB), pi_s)}
            for m, p in preds.items():
                cm = confusion(yB, p, K)
                cms[m][u] = cm
                row[f"acc_{m}"], row[f"f1_{m}"] = metrics_from_cm(cm)
            per_user_rows.append(row)

    per_user = pd.DataFrame(per_user_rows).set_index("user")
    per_user.to_csv(os.path.join(args.out_dir, "per_user_results.csv"))

    # ---- 3) pooled metrics, gap closed, bootstrap over users --------------
    eval_users = list(per_user.index)

    def pooled_metrics(us):
        return {m: metrics_from_cm(sum(cms[m][u] for u in us)) for m in METHODS}

    def gap_closed(pm, idx):
        base, top = pm["cross_user"][idx], pm["within_user"][idx]
        return {m: (pm[m][idx] - base) / (top - base) if abs(top - base) > 1e-9 else np.nan
                for m in ["oracle_prior", "half_labeled_prior", "em_prior"]}

    point = pooled_metrics(eval_users)
    boots = {"acc": [], "f1": []}
    for _ in range(args.n_boot):
        bu = list(rng.choice(eval_users, len(eval_users), replace=True))
        pm = pooled_metrics(bu)
        boots["acc"].append(gap_closed(pm, 0))
        boots["f1"].append(gap_closed(pm, 1))

    lines = ["=" * 72, "POOLED RESULTS on second half of each test user (time-ordered)", "=" * 72,
             f"{'method':<22}{'accuracy':>12}{'macro-F1':>12}{'user-mean F1':>15}"]
    for m in METHODS:
        lines.append(f"{m:<22}{point[m][0]:>12.4f}{point[m][1]:>12.4f}{per_user[f'f1_{m}'].mean():>15.4f}")
    lines += ["", "Fraction of the cross-user -> within-user gap closed "
                  f"(95% bootstrap CI over users, {args.n_boot} resamples):"]
    for metric, idx in (("acc", 0), ("f1", 1)):
        gc = gap_closed(point, idx)
        for m in gc:
            vals = np.array([b[m] for b in boots[metric]], dtype=float)
            lo, hi = np.nanpercentile(vals, [2.5, 97.5])
            lines.append(f"  {metric:<4} {m:<20} {gc[m]:>7.1%}   [{lo:.1%}, {hi:.1%}]")
    gain = per_user["f1_oracle_prior"] - per_user["f1_cross_user"]
    rho, pval = stats.spearmanr(per_user["js_to_train_prior"], gain)
    lines += ["", f"Spearman(per-user JS divergence, per-user F1 gain from oracle prior) = "
                  f"{rho:.3f} (p = {pval:.2g}, n = {len(per_user)})",
              f"Users where oracle prior HURTS F1: {(gain < 0).sum()} / {len(gain)}"]
    report = "\n".join(lines)
    print("\n" + report)
    open(os.path.join(args.out_dir, "summary.txt"), "w").write(report + "\n")

    # ---- 4) plots ---------------------------------------------------------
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
        ax.scatter(per_user["js_to_train_prior"], gain, s=14)
        ax.axhline(0, color="grey", lw=0.8)
        ax.set_xlabel("JS divergence: user prior vs training prior")
        ax.set_ylabel("macro-F1 gain from oracle prior")
        ax.set_title(f"Spearman rho = {rho:.2f}")
        fig.tight_layout()
        fig.savefig(os.path.join(args.out_dir, "js_vs_oracle_gain.png"), dpi=150)
    except Exception as e:  # plotting is optional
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

    args = ap.parse_args()
    prepare(args) if args.cmd == "prepare" else run(args)


if __name__ == "__main__":
    main()
