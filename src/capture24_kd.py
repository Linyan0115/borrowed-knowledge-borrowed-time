#!/usr/bin/env python3
"""
CAPTURE-24 knowledge-distillation coverage study (proposal RQ1 / RQ2) + temporal adaptation
==========================================================================================
Teacher : gradient-boosted trees trained on ALL training users of the fold (frozen).
Student : small MLP (numpy, no extra dependencies), trained on a FIXED number of windows drawn
          from n users (coverage level), repeated over several random draws.
Test    : the fold's held-out users, never seen by teacher or student.

Student objective (per window i, sample weight w_i; z = student logits):
    L_i = w_i * [ (1 - a) * CE(y_i, softmax(z))
                  + a * tau^2 * KL( p_T^tau || softmax(z / tau) ) ]
    p_T^tau  proportional to  p_T^(1/tau)  (teacher probabilities softened with temperature tau)
  label-only training = a = 0.  Reweighting: w_i = inverse class frequency in the student data,
  normalised to mean 1 (proposal rule (i), "rare classes").

Conditions per draw (all share the same student data), chosen with --conds:
  CE      label-only training                         (a = 0)
  KD      soft labels = teacher's per-window probabilities
  KDctx   soft labels = teacher's TEMPORALLY SMOOTHED posteriors (offline HMM forward-backward
          over each training user's sequence) -> "distilling temporal context"
  LS      control: label smoothing with the SAME average true-class mass as the KD target
          (as soft as KD on average, but no teacher information)
  KDperm  control: KD target with the probabilities of the non-top classes randomly permuted
          (same entropy and top class, class-relation information destroyed)
  CE+rw, KD+rw, KDctx+rw   the same with rare-class reweighting
  Every non-reweighted condition is also evaluated with online HMM filtering on top (+hmm).
  Reference lines: teacher, and teacher + online HMM.

Outputs per coverage level (mean over folds x draws, 95% t-interval):
  macro-F1 / accuracy / user-mean F1 on test users; compensation ratio
  1 - (KD_broad - KD_narrow) / (CE_broad - CE_narrow); reweighting gain and its dependence on
  soft labels (KD+rw - KD) - (CE+rw - CE); and the extra gain from temporal adaptation.

Run from the folder that contains the other capture24_*.py scripts:
  python3 capture24_kd.py --feat-dir feats_walmsley --out-dir res_kdctx_walmsley
  # original RQ2 run:  --conds CE,KD,CE+rw,KD+rw
  # mechanism controls: --conds CE,KD,LS,KDperm,KDctx
"""
import argparse, os, sys
import numpy as np
import pandas as pd
from scipy import stats as sstats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from capture24_prior_check import (load_feats, full_proba, confusion, metrics_from_cm, make_model,
                                   fit_temperature, apply_temperature, prior_from_labels)
from capture24_temporal_adapt import transition_matrix, gap_powers, hmm


# --------------------------------------------------------------------------- numpy MLP student
class MLP:
    def __init__(self, d, K, hidden=(128, 64), seed=0):
        r = np.random.default_rng(seed)
        sizes = [d, *hidden, K]
        self.W = [r.normal(0, np.sqrt(2 / a), (a, b)).astype(np.float32) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(b, np.float32) for b in sizes[1:]]

    def forward(self, X):
        hs = [X]
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = hs[-1] @ W + b
            hs.append(np.maximum(z, 0) if i < len(self.W) - 1 else z)
        return hs  # hs[-1] = logits

    def proba(self, X, bs=8192):
        out = []
        for i in range(0, len(X), bs):
            z = self.forward(X[i:i + bs])[-1]
            z = z - z.max(1, keepdims=True)
            e = np.exp(z)
            out.append(e / e.sum(1, keepdims=True))
        return np.concatenate(out)


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def train_student(X, y, K, pT=None, alpha=0.5, tau=2.0, w=None, steps=3000, bs=256, lr=1e-3,
                  wd=1e-4, seed=0, target=None):
    """Adam on (1-a) CE + a tau^2 KL(pT^tau || softmax(z/tau)), sample weights w.
    Gradient w.r.t. logits: (1-a)(softmax(z) - onehot) + a * tau * (softmax(z/tau) - pT^tau)."""
    r = np.random.default_rng(seed)
    net = MLP(X.shape[1], K, seed=seed)
    params = net.W + net.b
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    Y = np.eye(K, dtype=np.float32)[y]
    if target is not None:  # already-softened target distribution, used as is
        pt, pT = target.astype(np.float32), target
    elif pT is not None:
        pt = pT ** (1.0 / tau)
        pt = (pt / pt.sum(1, keepdims=True)).astype(np.float32)
    w = np.ones(len(y), np.float32) if w is None else w.astype(np.float32)
    a = 0.0 if pT is None else alpha
    b1, b2, eps = 0.9, 0.999, 1e-8
    for step in range(1, steps + 1):
        idx = r.integers(0, len(y), bs)
        hs = net.forward(X[idx])
        z = hs[-1]
        g = (1 - a) * (softmax(z) - Y[idx])
        if a > 0:
            g += a * tau * (softmax(z / tau) - pt[idx])
        g *= (w[idx] / bs)[:, None]
        grads_W, grads_b = [None] * len(net.W), [None] * len(net.W)
        for i in range(len(net.W) - 1, -1, -1):
            grads_W[i] = hs[i].T @ g + wd * net.W[i]
            grads_b[i] = g.sum(0)
            if i > 0:
                g = (g @ net.W[i].T) * (hs[i] > 0)
        grads = grads_W + grads_b
        for j, (p, gr) in enumerate(zip(params, grads)):
            m[j] = b1 * m[j] + (1 - b1) * gr
            v[j] = b2 * v[j] + (1 - b2) * gr * gr
            p -= lr * (m[j] / (1 - b1 ** step)) / (np.sqrt(v[j] / (1 - b2 ** step)) + eps)
    return net


def soften(p, tau):
    q = p ** (1.0 / tau)
    return (q / q.sum(1, keepdims=True)).astype(np.float32)


def matched_label_smoothing(y, K, pt_kd):
    """Label smoothing whose true-class mass equals the AVERAGE true-class mass of the KD target;
    the remaining mass is spread uniformly. Same softness on average, no teacher information."""
    m = float(pt_kd[np.arange(len(y)), y].mean())
    q = np.full((len(y), K), (1 - m) / (K - 1), np.float32)
    q[np.arange(len(y)), y] = m
    return q, m


def permute_non_top(pt, rng):
    """Keep each row's top class and its probability; randomly permute the probabilities of the
    other K-1 classes. Same entropy and top-1, class-relation information destroyed."""
    n, K = pt.shape
    top = pt.argmax(1)
    out = pt.copy()
    keys = rng.random((n, K))
    keys[np.arange(n), top] = np.inf           # top stays last
    order = np.argsort(keys, axis=1)[:, :K - 1]  # random order of the non-top classes
    src = np.sort(order, axis=1)                 # their original positions
    out[np.arange(n)[:, None], order] = pt[np.arange(n)[:, None], src]
    return out


def entropy(p):
    return float(-(p * np.log(np.clip(p, 1e-12, None))).sum(1).mean())


def tci(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return np.nan, np.nan, np.nan
    h = sstats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return x.mean(), x.mean() - h, x.mean() + h


# --------------------------------------------------------------------------- main
def tune_beta(Pv, data, users, pi, A_pow, max_gap, smooth, grid, K):
    def score(b):
        cm = sum(confusion(data[u][1], hmm(Pv[u], data[u][2], pi, A_pow, max_gap, smooth, b).argmax(1), K)
                 for u in users)
        return 0.5 * sum(metrics_from_cm(cm))
    return max(grid, key=score)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--feat-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--levels", default="2,4,8,16,32", help="numbers of covered users; 'broad' (all) is added")
    ap.add_argument("--draws", type=int, default=3)
    ap.add_argument("--conds", default="CE,KD,KDctx",
                    help="comma-separated subset of CE,KD,KDctx,LS,KDperm,CE+rw,KD+rw,KDctx+rw")
    ap.add_argument("--n-samples", type=int, default=8000, help="student training windows (fixed budget)")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--tau", type=float, default=2.0)
    ap.add_argument("--max-gap-min", type=float, default=10)
    ap.add_argument("--beta-grid", default="0,0.25,0.5,0.75,1.0")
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
    max_gap = max(1, int(round(args.max_gap_min * wpm)))
    Bg = [float(b) for b in args.beta_grid.split(",")]
    levels = [int(x) for x in args.levels.split(",")]
    conds = [c for c in args.conds.split(",") if c]
    valid = {"CE", "KD", "KDctx", "LS", "KDperm", "CE+rw", "KD+rw", "KDctx+rw"}
    if set(conds) - valid:
        sys.exit(f"unknown condition(s): {set(conds) - valid}")
    need_ctx = any(c.startswith("KDctx") for c in conds)
    print(f"{len(users)} users, {K} classes; levels {levels} + broad; {args.draws} draws; conds {conds}; "
          f"{args.n_samples} windows per student; alpha {args.alpha}, tau {args.tau}")

    rows, tstats = [], []
    for fi, test_users in enumerate(folds):
        rest = [u for u in order if u not in set(test_users)]
        n_val = max(2, int(round(args.val_frac * len(rest))))
        val_users, train_users = rest[:n_val], rest[n_val:]
        Xtr = np.concatenate([data[u][0] for u in train_users])
        ytr = np.concatenate([data[u][1] for u in train_users])
        pi_all = prior_from_labels(ytr, K, alpha=1.0)
        A_pow = gap_powers(transition_matrix(train_users, data, K), max_gap)
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
        std = lambda X: ((X - mu) / sd).astype(np.float32)

        print(f"\nFold {fi + 1}/{args.folds}: teacher on {len(train_users)} users", flush=True)
        teacher = make_model(args.seed).fit(Xtr, ytr)
        Ptv = {u: full_proba(teacher, data[u][0], K) for u in val_users}
        Tt = fit_temperature(np.concatenate(list(Ptv.values())), np.concatenate([data[u][1] for u in val_users]))
        Ptv = {u: apply_temperature(p, Tt) for u, p in Ptv.items()}
        bt_f = tune_beta(Ptv, data, val_users, pi_all, A_pow, max_gap, False, Bg, K)
        teach_p = {u: apply_temperature(full_proba(teacher, data[u][0], K), Tt) for u in train_users}
        if need_ctx:
            bt_s = tune_beta(Ptv, data, val_users, pi_all, A_pow, max_gap, True, Bg, K)
            teach_ctx = {u: hmm(teach_p[u], data[u][2], pi_all, A_pow, max_gap, True, bt_s) for u in train_users}
            ctx_acc = np.mean(np.concatenate([teach_ctx[u].argmax(1) == data[u][1] for u in train_users]))
            raw_acc = np.mean(np.concatenate([teach_p[u].argmax(1) == data[u][1] for u in train_users]))
            print(f"  soft-label accuracy on training users: per-window {raw_acc:.4f}, "
                  f"temporally smoothed {ctx_acc:.4f} (beta {bt_s:g})", flush=True)
        for name, fn in (("teacher", lambda P, t: P),
                         ("teacher+hmm", lambda P, t: hmm(P, t, pi_all, A_pow, max_gap, False, bt_f))):
            cmd = {u: confusion(data[u][1], fn(apply_temperature(full_proba(teacher, data[u][0], K), Tt),
                                               data[u][2]).argmax(1), K) for u in test_users}
            a_, f_ = metrics_from_cm(sum(cmd.values()))
            rows.append({"fold": fi + 1, "level": name, "draw": 0, "cond": name, "acc": a_, "f1": f_,
                         "user_f1": np.mean([metrics_from_cm(c)[1] for c in cmd.values()])})
            print(f"  {name} on test users: acc {a_:.4f}, macro-F1 {f_:.4f}", flush=True)

        for lev in levels + ["broad"]:
            n_users = len(train_users) if lev == "broad" else lev
            if n_users > len(train_users):
                continue
            for d in range(args.draws):
                cover = rng.choice(train_users, n_users, replace=False)
                sizes = np.array([len(data[u][1]) for u in cover])
                flat = rng.choice(sizes.sum(), args.n_samples, replace=sizes.sum() < args.n_samples)
                which = np.searchsorted(np.cumsum(sizes), flat, side="right")
                within = flat - np.r_[0, np.cumsum(sizes)][which]
                uu = cover[which]
                Xs = np.stack([data[u][0][i] for u, i in zip(uu, within)])
                ys = np.array([data[u][1][i] for u, i in zip(uu, within)])
                pt_kd = soften(np.stack([teach_p[u][i] for u, i in zip(uu, within)]), args.tau)
                soft = {"KD": pt_kd}
                if need_ctx:
                    soft["KDctx"] = soften(np.stack([teach_ctx[u][i] for u, i in zip(uu, within)]), args.tau)
                if "LS" in conds:
                    soft["LS"], _ = matched_label_smoothing(ys, K, pt_kd)
                if "KDperm" in conds:  # separate generator: does not change the main random stream
                    soft["KDperm"] = permute_non_top(pt_kd, np.random.default_rng(10007 * (fi + 1) + 101 * d + n_users))
                yidx = np.arange(len(ys))
                for name, q in soft.items():
                    tstats.append({"cond": name, "level": str(lev), "entropy": entropy(q),
                                   "true_mass": float(q[yidx, ys].mean()),
                                   "top1_is_true": float((q.argmax(1) == ys).mean()),
                                   "nontop_mass": float(1 - q.max(1).mean())})
                cnt = np.bincount(ys, minlength=K).astype(float)
                w_rw = 1.0 / np.maximum(cnt[ys], 1)
                w_rw /= w_rw.mean()
                pi_s = prior_from_labels(ys, K, alpha=1.0)
                Xs_std = std(Xs)

                out = {}
                for c in conds:
                    base = c.replace("+rw", "")
                    net = train_student(Xs_std, ys, K, target=soft.get(base), alpha=args.alpha, tau=args.tau,
                                        w=w_rw if c.endswith("+rw") else None, steps=args.steps, seed=d)
                    Pv = {u: net.proba(std(data[u][0])) for u in val_users}
                    T = fit_temperature(np.concatenate(list(Pv.values())),
                                        np.concatenate([data[u][1] for u in val_users]))
                    Pv = {u: apply_temperature(p, T) for u, p in Pv.items()}
                    use_hmm = not c.endswith("+rw")
                    beta = tune_beta(Pv, data, val_users, pi_s, A_pow, max_gap, False, Bg, K) if use_hmm else None
                    cm_plain, cm_hmm = {}, {}
                    for u in test_users:
                        X, y, t = data[u]
                        P = apply_temperature(net.proba(std(X)), T)
                        cm_plain[u] = confusion(y, P.argmax(1), K)
                        if use_hmm:
                            cm_hmm[u] = confusion(y, hmm(P, t, pi_s, A_pow, max_gap, False, beta).argmax(1), K)
                    for name, cmd in ((c, cm_plain), (c + "+hmm", cm_hmm)):
                        if not cmd:
                            continue
                        a_, f_ = metrics_from_cm(sum(cmd.values()))
                        rows.append({"fold": fi + 1, "level": str(lev), "draw": d, "cond": name, "acc": a_,
                                     "f1": f_, "user_f1": np.mean([metrics_from_cm(v)[1] for v in cmd.values()])})
                        out[name] = f_
                print(f"  level {str(lev):>5} draw {d}: " + "  ".join(f"{k} {v:.3f}" for k, v in out.items()),
                      flush=True)
                if lev == "broad":
                    break

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out_dir, "kd_runs.csv"), index=False)

    # ---------------------------------------------------------------- report
    allc = []
    for c in conds:
        allc.append(c)
        if not c.endswith("+rw"):
            allc.append(c + "+hmm")
    lv = [str(l) for l in levels if str(l) in set(df.level)] + ["broad"]
    piv = df[df.cond.isin(allc)].pivot_table(index=["fold", "level", "draw"], columns="cond", values="f1")
    pivu = df[df.cond.isin(allc)].pivot_table(index=["fold", "level", "draw"], columns="cond", values="user_f1")
    L = ["=" * 100, "KD coverage study: macro-F1 on held-out users (mean over folds x draws)", "=" * 100]
    for ref in ("teacher", "teacher+hmm"):
        t = df[df.cond == ref]
        L.append(f"{ref:<12}: macro-F1 {t.f1.mean():.4f}, accuracy {t.acc.mean():.4f}, "
                 f"user-mean F1 {t.user_f1.mean():.4f}")

    for title, P_ in (("macro-F1", piv), ("user-mean macro-F1", pivu)):
        L += ["", f"{title}:", f"{'users':>6} " + "".join(f"{c:>12}" for c in allc)]
        for l in lv:
            sub = P_.xs(l, level="level")
            L.append(f"{l:>6} " + "".join(f"{sub[c].mean():>12.4f}" for c in allc))

    pairs = [("KD", "CE"), ("LS", "CE"), ("KD", "LS"), ("KDperm", "CE"), ("KD", "KDperm"),
             ("KD+hmm", "KD"), ("KDctx", "KD"), ("KDctx+hmm", "KD+hmm"), ("KDctx", "KD+hmm")]
    pairs = [p for p in pairs if p[0] in piv.columns and p[1] in piv.columns]
    if pairs:
        L += ["", "Paired differences in macro-F1, pp [95% t-CI over folds x draws]:",
              f"{'users':>6}" + "".join(f"{a + ' - ' + b:>26}" for a, b in pairs)]
        for l in lv:
            sub = piv.xs(l, level="level")
            cells = []
            for a, b in pairs:
                m_, lo, hi = tci(sub[a] - sub[b])
                cells.append(f"{m_ * 100:+6.2f} [{lo * 100:+.2f},{hi * 100:+.2f}]")
            L.append(f"{l:>6}" + "".join(f"{c:>26}" for c in cells))

    L += ["", "RQ1 compensation ratio  1 - (S_broad - S_narrow) / (CE_broad - CE_narrow)   [macro-F1]"]
    broad = piv.xs("broad", level="level").groupby(level="fold").mean()
    for l in lv[:-1]:
        sub = piv.xs(l, level="level").groupby(level="fold").mean()
        gce = (broad["CE"] - sub["CE"]).mean()
        cells = [f"CE gap {gce * 100:+5.2f} pp"]
        for c in ("KD", "LS", "KDperm", "KDctx"):
            if c in sub.columns:
                g = (broad[c] - sub[c]).mean()
                cells.append(f"{c} gap {g * 100:+5.2f} pp, ratio {1 - g / gce if abs(gce) > 1e-9 else np.nan:+.2f}")
        L.append(f"  {l:>3} users: " + ";  ".join(cells))

    ts = pd.DataFrame(tstats)
    if len(ts):
        ts.to_csv(os.path.join(args.out_dir, "soft_target_stats.csv"), index=False)
        g = ts.groupby("cond")[["entropy", "true_mass", "top1_is_true", "nontop_mass"]].mean()
        L += ["", "Soft-target statistics on the student data (mean over folds, levels, draws):",
              "  entropy = mean entropy of the target; true_mass = mean probability on the true class;",
              "  top1_is_true = fraction where the target's top class is the true label;",
              "  nontop_mass = mean probability outside the target's top class",
              g.round(4).to_string()]

    rw_pairs = [(c + "+rw", c) for c in ("CE", "KD", "KDctx") if c + "+rw" in piv.columns and c in piv.columns]
    if rw_pairs:
        L += ["", "RQ2 reweighting gain (rare classes), macro-F1, pp [95% t-CI]:",
              f"{'users':>6}" + "".join(f"{'gain under ' + b:>26}" for _, b in rw_pairs)]
        for l in lv:
            sub = piv.xs(l, level="level")
            cells = []
            for a, b in rw_pairs:
                m_, lo, hi = tci(sub[a] - sub[b])
                cells.append(f"{m_ * 100:+6.2f} [{lo * 100:+.2f},{hi * 100:+.2f}]")
            L.append(f"{l:>6}" + "".join(f"{c:>26}" for c in cells))

    report = "\n".join(L)
    print("\n" + report)
    open(os.path.join(args.out_dir, "summary.txt"), "w").write(report + "\n")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4.8))
        xs = list(range(len(lv)))
        styles = {"CE": "o--", "KD": "o-", "LS": "v--", "KDperm": "x-", "KDctx": "^-",
                  "CE+hmm": "s--", "KD+hmm": "s-", "KDctx+hmm": "D-"}
        for c in [c for c in allc if c in styles]:
            ax.plot(xs, [piv.xs(l, level="level")[c].mean() for l in lv], styles[c], label=c)
        for ref, ls in (("teacher", ":"), ("teacher+hmm", "-.")):
            ax.axhline(df[df.cond == ref].f1.mean(), color="grey", lw=0.9, ls=ls, label=ref)
        ax.set_xticks(xs); ax.set_xticklabels(lv)
        ax.set_xlabel("number of users covered by student data (fixed sample budget)")
        ax.set_ylabel("macro-F1 on held-out users")
        ax.legend(fontsize=8, ncol=2); fig.tight_layout()
        fig.savefig(os.path.join(args.out_dir, "kd_coverage.png"), dpi=150)
    except Exception as e:
        print("plotting skipped:", e)


if __name__ == "__main__":
    main()
