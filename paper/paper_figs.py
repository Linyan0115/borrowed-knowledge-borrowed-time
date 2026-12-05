import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
MAROON, BLUE, GRAY, GOLD, INK = "#800000", "#3E5C76", "#8A8A8A", "#B58B3C", "#222222"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "axes.edgecolor": "#555555", "axes.linewidth": 0.6, "lines.linewidth": 1.4,
    "axes.spines.top": False, "axes.spines.right": False})
L = ["2", "4", "8", "16", "32", "all"]; x = np.arange(6)

# ---- coverage, two panels
fig, axes = plt.subplots(1, 2, figsize=(6.75, 2.15))
data = {
 "(a) 4 classes": dict(CE=[.4634,.5257,.5759,.6156,.6429,.6694], KD=[.5788,.6219,.6471,.6709,.6873,.7030],
                   CEh=[.4976,.5770,.6375,.6907,.7195,.7579], KDh=[.6517,.6892,.7173,.7411,.7615,.7698], T=.7154, Th=.7738),
 "(b) 10 classes": dict(CE=[.2032,.2559,.2939,.3356,.3581,.3768], KD=[.2575,.3089,.3437,.3685,.3833,.4009],
                   CEh=[.2129,.2792,.3294,.3897,.4228,.4669], KDh=[.3121,.3677,.3994,.4370,.4577,.4821], T=.4034, Th=.4796)}
for ax, (name, d) in zip(axes, data.items()):
    ax.plot(x, d["CE"], "o--", color=GRAY, ms=3.5, label="CE (labels only)")
    ax.plot(x, d["KD"], "o-", color=MAROON, ms=3.5, label="KD")
    ax.plot(x, d["CEh"], "s--", color="#9FB3C6", ms=3.2, label="CE + online HMM")
    ax.plot(x, d["KDh"], "s-", color=BLUE, ms=3.2, label="KD + online HMM")
    ax.axhline(d["T"], color=INK, lw=0.8, ls=":", label="teacher")
    ax.axhline(d["Th"], color=INK, lw=0.8, ls="-.", label="teacher + online HMM")
    ax.set_xticks(x); ax.set_xticklabels(L); ax.set_xlabel("users covered by the student data ($n$)")
    ax.set_title(name, fontsize=8.5); ax.grid(axis="y", color="#E5E5E5", lw=0.5)
axes[0].set_ylabel("macro-F1 on held-out users")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.02), columnspacing=1.2, handlelength=2.0)
fig.tight_layout(w_pad=1.5, rect=(0, 0.1, 1, 1)); fig.savefig("figs/fig_coverage.pdf", bbox_inches="tight")

# ---- mechanism
fig, ax = plt.subplots(figsize=(3.25, 2.25)); xx = np.arange(5)
for vals, c, st, lab in (([.40,.44,.40,.40,.41], MAROON, "o-", "KD"),
                         ([.37,.39,.42,.40,.49], BLUE, "o-", "permuted (keeps confidence)"),
                         ([.05,.11,.18,.21,.32], GOLD, "^-", "temporally smoothed (ctx)"),
                         ([.01,.01,.03,.09,.08], GRAY, "o--", "matched label smoothing")):
    ax.plot(xx, vals, st, color=c, ms=3.5, label=lab)
ax.set_xticks(xx); ax.set_xticklabels(L[:5]); ax.set_xlabel("users covered ($n$)")
ax.set_ylabel(r"compensation ratio $\rho_n$"); ax.set_ylim(-0.02, 0.55); ax.grid(axis="y", color="#E5E5E5", lw=0.5)
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2, fontsize=6.5,
          columnspacing=1.0, handlelength=1.8)
fig.tight_layout(); fig.savefig("figs/fig_mech.pdf", bbox_inches="tight")

# ---- decay
fig, ax = plt.subplots(figsize=(3.25, 1.95)); b = np.arange(5); w = 0.38
d4 = [6.08,2.23,-0.98,-2.31,-3.89]; ci4 = [(3.83,8.13),(0.66,3.74),(-2.17,0.22),(-3.45,-1.19),(-5.47,-2.36)]
d10 = [14.94,9.58,4.72,0.46,-0.88]; ci10 = [(10.51,18.20),(4.73,13.36),(1.85,6.74),(-1.37,2.21),(-1.84,-0.01)]
for off, d, ci, c, lab in ((-w/2, d4, ci4, MAROON, "4 classes"), (w/2, d10, ci10, BLUE, "10 classes")):
    err = np.array([[v-lo for v,(lo,hi) in zip(d,ci)], [hi-v for v,(lo,hi) in zip(d,ci)]])
    ax.bar(b+off, d, w, color=c, label=lab, yerr=err, error_kw=dict(lw=0.6, capsize=1.8, ecolor="#333333"))
# anchor-prior correction only (no fine-tuning), Appendix E5; beyond 2 h it falls far below the axis
ap4, ap10 = [1.1, -7.5], [11.2, 4.9]
for off, v in ((-w/2, ap4), (w/2, ap10)):
    ax.plot(np.arange(2) + off, v, "D", ms=4.2, mfc="white", mec=INK, mew=1.0, ls="none", zorder=5)
ax.plot([], [], "D", ms=4.2, mfc="white", mec=INK, mew=1.0, ls="none", label="anchor prior only")
ax.axhline(0, color="#555555", lw=0.6)
ax.set_xticks(b); ax.set_xticklabels(["<0.5 h", "0.5–2 h", "2–6 h", "6–12 h", ">12 h"])
ax.set_xlabel("time distance $d$ to the labeled hours"); ax.set_ylabel(r"$\Delta(d)$, macro-F1 (pts)")
ax.legend(frameon=False); ax.grid(axis="y", color="#E5E5E5", lw=0.5)
fig.tight_layout(); fig.savefig("figs/fig_decay.pdf", bbox_inches="tight")

# ---- main comparison
fig, ax = plt.subplots(figsize=(3.25, 2.05))
names = ["personalized\n(7.6 h labels)", "local prior\n(0 labels)", "online HMM\n(0 labels)",
         "offline HMM\n(0 labels, non-causal)", "personalized\n+ online HMM"]
OFFLINE = 3  # index of the non-causal reference
g4 = [2.67,5.44,5.32,8.99,7.12]; c4 = [(1.74,3.68),(4.88,6.04),(4.48,6.14),(7.96,9.89),(5.83,8.45)]
g10 = [4.01,5.73,5.49,8.36,8.43]; c10 = [(3.15,4.84),(5.24,6.20),(4.76,6.22),(7.33,9.37),(7.37,9.56)]
y = np.arange(5)[::-1]; h = 0.36
for off, g, ci, c, lab in ((h/2, g4, c4, MAROON, "4 classes"), (-h/2, g10, c10, BLUE, "10 classes")):
    err = np.array([[v-lo for v,(lo,hi) in zip(g,ci)], [hi-v for v,(lo,hi) in zip(g,ci)]])
    bars = ax.barh(y+off, g, h, color=c, label=lab, xerr=err, error_kw=dict(lw=0.6, capsize=1.8, ecolor="#333333"))
    bars[OFFLINE].set_hatch("////"); bars[OFFLINE].set_edgecolor("white"); bars[OFFLINE].set_linewidth(0)
ax.set_yticks(y); ax.set_yticklabels(names, fontsize=6.8)
ax.set_xlabel("user-mean macro-F1 gain over the cross-user model (pts)")
ax.set_xlim(0, 10.5)
ax.legend(frameon=False, loc="upper right"); ax.grid(axis="x", color="#E5E5E5", lw=0.5)
fig.tight_layout(); fig.savefig("figs/fig_main.pdf", bbox_inches="tight")
print("ok")
