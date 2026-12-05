"""Figures used in the slides and paper (run figures/prep_data.py first). Writes PNGs to ./fig"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle
from matplotlib.lines import Line2D

# restrained academic palette: maroon accent, slate blue secondary, neutral grays
MAROON, BLUE, GRAY, GOLD, INK = "#800000", "#3E5C76", "#8A8A8A", "#B58B3C", "#222222"
TEAL, AMBER, SLATE, LIGHT, BRICK, GREEN, PALE = MAROON, BLUE, GRAY, "#F3F3F3", GOLD, "#6B7F4E", "#C8CDD3"
plt.rcParams.update({"font.family": "Liberation Sans", "mathtext.fontset": "cm", "font.size": 11,
                     "axes.edgecolor": SLATE, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})
DPI = 250
# the two real-data plots (ethogram, walk3) are placed at column width; use the paper's serif style and sizes
PAPER_RC = {"font.family": "serif", "font.serif": ["Liberation Serif", "DejaVu Serif"], "mathtext.fontset": "stix",
            "font.size": 7, "axes.linewidth": 0.6}
import os
os.makedirs('fig', exist_ok=True)
D = np.load("fig/realdata.npy", allow_pickle=True).item()
A_COL, B_COL = GREEN, "#4A4A4A"   # protocol blocks: distinct from every activity colour
CLS = {"sleep": BLUE, "sedentary": "#C8CDD3", "light": "#D8B871", "moderate-vigorous": MAROON}
NICE = {"sleep": "sleep", "sedentary": "sedentary", "light": "light", "moderate-vigorous": "MVPA"}


def save(fig, name, transparent=False):
    fig.savefig(f"fig/{name}.png", dpi=DPI, bbox_inches="tight", pad_inches=0.04, transparent=transparent)
    plt.close(fig)


def day_span(users):
    """(first start, last end) in hours since midnight of the first day, over the given users."""
    st = [pd.Timestamp(D[u]["t0"]).hour + pd.Timestamp(D[u]["t0"]).minute / 60 for u in users]
    return min(st), max(s + len(D[u]["minute"]) / 60 for s, u in zip(st, users))


def ethogram_rows(ax, users, y0=0, h=0.7, gap=0.35, label=True, fs=10, label_x=None):
    for i, u in enumerate(users):
        m = D[u]["minute"]
        t0 = pd.Timestamp(D[u]["t0"])
        start_h = t0.hour + t0.minute / 60
        y = y0 + (len(users) - 1 - i) * (h + gap)
        j = 0
        while j < len(m):
            k = j
            while k < len(m) and m[k] == m[j]:
                k += 1
            if m[j]:
                ax.add_patch(Rectangle((start_h + j / 60, y), (k - j) / 60, h, color=CLS[m[j]], lw=0))
            j = k
        ax.add_patch(Rectangle((start_h, y), len(m) / 60, h, fill=False, ec=SLATE, lw=0.6))
        if label:
            ax.text((start_h if label_x is None else label_x) - 0.4, y + h / 2, f"user {u[-1]}", ha="right", va="center",
                    fontsize=fs, color=INK)


# ---------------------------------------------------------------- 1. ethogram (3 users)
with plt.rc_context(PAPER_RC):
  fig, ax = plt.subplots(figsize=(3.4, 1.3))
  lo, hi = day_span(["P001", "P002", "P003"])
  ethogram_rows(ax, ["P001", "P002", "P003"], fs=7, label_x=lo)
  ax.set_xlim(lo - 2.4, hi + 0.3)
  ax.set_ylim(-0.25, 3 * 1.05)
  ticks = list(range(int(np.ceil(lo / 6) * 6), int(hi) + 1, 6))
  ax.set_xticks(ticks)
  ax.set_xticklabels([f"{t % 24:02d}:00" for t in ticks])
  ax.tick_params(labelsize=6.5, length=2)
  ax.set_yticks([])
  for s in ("left", "right", "top"):
      ax.spines[s].set_visible(False)
  handles = [Rectangle((0, 0), 1, 1, color=c) for c in CLS.values()] + [Rectangle((0, 0), 1, 1, fc="white", ec=SLATE)]
  ax.legend(handles, [NICE[k] for k in CLS] + ["unlabeled"], ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.3),
            frameon=False, fontsize=6.5, handlelength=1.0, columnspacing=0.9)
  save(fig, "ethogram")

# ---------------------------------------------------------------- 2. same activity, three people
with plt.rc_context(PAPER_RC):
  fig, axes = plt.subplots(1, 3, figsize=(3.4, 1.35), sharey=True)
  for ax, u in zip(axes, ["P001", "P002", "P003"]):
      w = D[u]["walk"]
      t = np.arange(len(w)) / 100
      for k, c in zip(range(3), [TEAL, AMBER, SLATE]):
          ax.plot(t[:500], w[:500, k], color=c, lw=0.7)
      ax.set_title(f"user {u[-1]} · walking", fontsize=7, color=INK, pad=2)
      ax.set_xlabel("seconds", fontsize=6.5, labelpad=1)
      ax.tick_params(labelsize=6, length=2, pad=1)
      for s in ("right", "top"):
          ax.spines[s].set_visible(False)
  axes[0].set_ylabel("acceleration (g)", fontsize=6.5, labelpad=1)
  fig.tight_layout(w_pad=0.4, rect=(0, 0, 1, 0.88))
  fig.legend([Line2D([0], [0], color=c, lw=1.2) for c in (TEAL, AMBER, SLATE)], ["x", "y", "z"], ncol=3,
             loc="upper right", frameon=False, fontsize=6.5, bbox_to_anchor=(1.0, 1.03), handlelength=1.4)
  save(fig, "walk3")

# ---------------------------------------------------------------- 3. framework (ICML style)
fig = plt.figure(figsize=(10.4, 4.07))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 12); ax.set_ylim(0, 4.7); ax.axis("off")


def rbox(x, y, w, h, fc, ec=None, lw=1.2, r=0.03, ls="-", z=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc,
                                ec=ec or fc, lw=lw, ls=ls, zorder=z))


def arrow(x1, y1, x2, y2, c=INK, lw=1.4, ls="-", rad=0.0, z=3):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=11, color=c, lw=lw,
                                 ls=ls, connectionstyle=f"arc3,rad={rad}", zorder=z))


def person(x, y, c, s=0.11):
    ax.add_patch(Circle((x, y + s * 1.25), s * 0.55, fc=c, ec="none", zorder=4))
    ax.add_patch(FancyBboxPatch((x - s * 0.7, y - s * 0.6), s * 1.4, s * 1.2,
                                boxstyle=f"round,pad=0,rounding_size={s * 0.5}", fc=c, ec="none", zorder=4))


# panel backgrounds
rbox(0.1, 0.12, 6.75, 4.45, "#F7F7F7", ec="#DDDDDD", lw=0.8, r=0.02, z=0)
rbox(7.0, 0.12, 4.9, 4.45, "#F7F7F7", ec="#DDDDDD", lw=0.8, r=0.02, z=0)
ax.text(0.3, 4.32, "(a) Training under limited user coverage", fontsize=12.5, weight="bold", color=INK, va="center")
ax.text(7.2, 4.32, "(b) Deployment on an unseen user (no labels)", fontsize=12.5, weight="bold", color=INK, va="center")

# (a) users
rbox(0.35, 2.55, 1.75, 1.45, "white", ec=PALE)
ax.text(1.225, 3.78, r"all training users $\mathcal{U}$", ha="center", fontsize=10.5, color=INK)
for i in range(12):
    person(0.62 + (i % 6) * 0.24, 3.36 - (i // 6) * 0.4, PALE if i not in (1, 4, 8) else TEAL)
ax.text(1.225, 2.62, r"$|\mathcal{U}|\approx 109$", ha="center", fontsize=10, color=SLATE)
rbox(0.35, 0.4, 1.75, 1.75, "white", ec=TEAL, lw=1.4)
ax.text(1.225, 1.92, r"covered users $\mathcal{U}_n \subset \mathcal{U}$", ha="center", fontsize=9.6, color=INK)
for i, xx in enumerate([0.85, 1.225, 1.6]):
    person(xx, 1.35, TEAL)
ax.text(1.225, 0.88, r"$n\in\{2,\dots,32,\mathrm{all}\}$", ha="center", fontsize=10, color=INK)
ax.text(1.225, 0.58, r"budget $|\mathcal{D}_n|=8000$", ha="center", fontsize=9.6, color=SLATE)
arrow(1.225, 2.55, 1.225, 2.17, c=SLATE, ls="--")
ax.text(1.32, 2.33, "subsample", fontsize=8.5, color=SLATE)

# teacher
rbox(2.55, 2.75, 1.65, 1.05, TEAL)
ax.text(3.375, 3.43, r"Teacher $f_T$", ha="center", fontsize=12, color="white", weight="bold")
ax.text(3.375, 3.03, "gradient-boosted trees", ha="center", fontsize=9.5, color="white")
arrow(2.12, 3.27, 2.53, 3.27)
# soft target
rbox(4.55, 2.85, 2.1, 0.85, "white", ec=AMBER, lw=1.4)
ax.text(5.6, 3.4, r"soft target $q(x)$", ha="center", fontsize=10.5, color=INK)
ax.text(5.6, 3.04, r"$q_{\mathrm{KD}}\propto p_T(\cdot\,|\,x)^{1/\tau}$", ha="center", fontsize=11, color=INK)
arrow(4.22, 3.27, 4.53, 3.27)
# bars inside soft target? small chips: variants
chips = [("KD", TEAL), ("LS", SLATE), ("Perm", AMBER), ("Ctx", BRICK)]
for i, (t, c) in enumerate(chips):
    rbox(4.58 + i * 0.52, 2.38, 0.46, 0.3, c, r=0.05)
    ax.text(4.81 + i * 0.52, 2.53, t, ha="center", va="center", fontsize=8.5, color="white", weight="bold")
ax.text(5.6, 2.18, "target variants", ha="center", fontsize=8.5, color=SLATE)
# student
rbox(2.55, 0.55, 1.65, 1.05, AMBER)
ax.text(3.375, 1.23, r"Student $f_S$", ha="center", fontsize=12, color="white", weight="bold")
ax.text(3.375, 0.83, "MLP, ~13k params", ha="center", fontsize=9.5, color="white")
arrow(2.12, 1.1, 2.53, 1.1)
ax.text(2.3, 1.2, r"$(x,y)$", ha="center", fontsize=10, color=INK)
# loss
rbox(4.55, 0.42, 2.1, 1.35, "white", ec=INK, lw=1.2)
ax.text(5.6, 1.5, "training objective", ha="center", fontsize=9.5, color=SLATE)
ax.text(5.6, 1.12, r"$(1-\alpha)\,\mathrm{CE}(y,\sigma(z))$", ha="center", fontsize=11.5, color=INK)
ax.text(5.6, 0.7, r"$+\,\alpha\tau^2\,\mathrm{KL}(q\,\|\,\sigma(z/\tau))$", ha="center", fontsize=11.5, color=INK)
arrow(5.6, 2.16, 5.6, 1.79, c=AMBER)
arrow(4.53, 1.1, 4.22, 1.1, c=INK)
ax.text(4.38, 1.2, r"$\nabla$", ha="center", fontsize=10, color=INK)

# (b) deployment
ts = [r"$x_{t-2}$", r"$x_{t-1}$", r"$x_t$"]
rng = np.random.default_rng(3)
for i, lab in enumerate(ts):
    x0 = 7.35 + i * 1.45
    rbox(x0, 3.25, 1.1, 0.62, "white", ec=PALE)
    xx = np.linspace(x0 + 0.08, x0 + 1.02, 60)
    yy = 3.56 + 0.16 * np.sin(xx * (9 + 3 * i)) * np.cos(xx * 2.3) + rng.normal(0, 0.02, 60)
    ax.plot(xx, yy, color=SLATE, lw=0.9, zorder=5)
    ax.text(x0 + 0.55, 3.03, lab, ha="center", fontsize=11, color=INK)
    rbox(x0 + 0.17, 2.2, 0.76, 0.5, AMBER, r=0.06)
    ax.text(x0 + 0.55, 2.45, r"$f_S$", ha="center", va="center", fontsize=11, color="white", weight="bold")
    arrow(x0 + 0.55, 2.93, x0 + 0.55, 2.72, c=SLATE)
    # emission bars
    p = rng.dirichlet(np.ones(4) * 0.8)
    for k in range(4):
        ax.add_patch(Rectangle((x0 + 0.2 + k * 0.18, 1.45), 0.13, 0.5 * p[k], color=list(CLS.values())[k], zorder=4))
    ax.plot([x0 + 0.15, x0 + 0.95], [1.45, 1.45], color=SLATE, lw=0.6)
    arrow(x0 + 0.55, 2.18, x0 + 0.55, 2.0, c=SLATE)
    # HMM state
    ax.add_patch(Circle((x0 + 0.55, 0.95), 0.25, fc=TEAL if i == 2 else "white", ec=TEAL, lw=1.4, zorder=4))
    ax.text(x0 + 0.55, 0.95, r"$\gamma_{%s}$" % ("t-2" if i == 0 else "t-1" if i == 1 else "t"), ha="center",
            va="center", fontsize=9.5, color="white" if i == 2 else TEAL, zorder=5)
    arrow(x0 + 0.55, 1.42, x0 + 0.55, 1.22, c=SLATE)
    if i < 2:
        arrow(x0 + 0.82, 0.95, x0 + 1.73, 0.95, c=TEAL, lw=1.6)
        ax.text(x0 + 1.28, 1.05, r"$A^{\Delta t}$", ha="center", fontsize=10.5, color=TEAL)
ax.text(7.25, 1.7, r"$p_S(y\,|\,x)$", fontsize=10, color=INK, rotation=90, va="center")
ax.text(9.45, 0.38, r"online filter: $\gamma_t\propto(\gamma_{t-1}A^{\Delta t})\odot p_S(\cdot|x_t)/\pi^{\beta}$, "
        r"$\;\hat y_t=\arg\max_k\gamma_t(k)$", ha="center", fontsize=10.5, color=INK)
ax.text(11.62, 0.95, r"$\hat y_t$", ha="left", va="center", fontsize=12, color=TEAL, weight="bold")
arrow(10.7, 0.95, 11.58, 0.95, c=TEAL, lw=1.6)
save(fig, "framework")

# ---------------------------------------------------------------- 4. evaluation protocol (with real day)
fig = plt.figure(figsize=(9.6, 3.4))
ax = fig.add_axes([0.08, 0.15, 0.9, 0.81])
m = D["P001"]["minute"]; t0 = pd.Timestamp(D["P001"]["t0"]); sh = t0.hour + t0.minute / 60
L = len(m) / 60
ax.set_xlim(sh - 0.2, sh + L + 0.2); ax.set_ylim(0, 3.3); ax.axis("off")
# row 1: real day
ethogram_rows(ax, ["P001"], y0=2.45, h=0.5, label=False)
ax.text(sh - 0.35, 2.7, "one real day\n(user 1)", ha="right", va="center", fontsize=10, color=INK)
# row 2: alternating blocks
for b in range(int(np.ceil(L / 2))):
    xb = sh + 2 * b
    w = min(2, sh + L - xb)
    ax.add_patch(Rectangle((xb, 1.45), w, 0.55, color=A_COL if b % 2 == 0 else B_COL, lw=0))
    for e in (xb, xb + w):
        ax.add_patch(Rectangle((e - 1 / 6, 1.45), 1 / 3, 0.55, fc="white", ec="none", hatch="////", alpha=0.95, lw=0))
    ax.text(xb + w / 2, 1.725, "A" if b % 2 == 0 else "B", ha="center", va="center", fontsize=9, color="white",
            weight="bold")
ax.text(sh - 0.35, 1.72, "main protocol", ha="right", va="center", fontsize=10, color=INK)
# row 3: anchor + distance bins
anc0 = sh + 9
ax.add_patch(Rectangle((anc0, 0.35), 3, 0.55, color=A_COL, lw=0, zorder=3))
ax.text(anc0 + 1.5, 0.625, "anchor (3 h)", ha="center", va="center", fontsize=9, color="white", weight="bold", zorder=4)
edges = [0, 0.5, 2, 6, 12]
shades = ["#AFBDCA", "#C7D1DA", "#DCE2E8", "#EEF1F4"]
for side in (-1, 1):
    base = anc0 if side < 0 else anc0 + 3
    for k in range(4):
        a, b = edges[k], edges[k + 1]
        x1, x2 = (base - b, base - a) if side < 0 else (base + a, base + b)
        x1, x2 = max(x1, sh), min(x2, sh + L)
        if x2 > x1:
            ax.add_patch(Rectangle((x1, 0.35), x2 - x1, 0.55, color=shades[k], lw=0))
ax.text(sh - 0.35, 0.62, "decay protocol", ha="right", va="center", fontsize=10, color=INK)
for e in (0.5, 2, 6, 12):
    xx = anc0 + 3 + e
    if xx <= sh + L:
        ax.plot([xx, xx], [0.3, 0.95], color=SLATE, lw=0.8)
        ax.text(xx, 0.08, f"+{e:g} h", ha="center", fontsize=8.5, color=INK)
ax.text(anc0 + 3 + 12.3, 0.62, "distance bins", ha="left", va="center", fontsize=8.5, color=SLATE)
act = [Rectangle((0, 0), 1, 1, color=c) for c in CLS.values()] + [Rectangle((0, 0), 1, 1, fc="white", ec=SLATE)]
blk = [Rectangle((0, 0), 1, 1, color=A_COL), Rectangle((0, 0), 1, 1, color=B_COL),
       Rectangle((0, 0), 1, 1, fc="white", ec=SLATE, hatch="////")]
fig.legend(act + blk, [NICE[k] for k in CLS] + ["unlabeled", "A / anchor: labels may be used", "B: evaluation only",
           "10-min buffer (dropped)"], ncol=8, loc="lower center", bbox_to_anchor=(0.53, 0.0), frameon=False,
           fontsize=8.5, handlelength=1.1, columnspacing=1.0)
for hh in range(int(np.ceil(sh)), int(sh + L) + 1, 6):
    ax.text(hh, 3.12, f"{hh % 24:02d}:00", ha="center", fontsize=8.5, color=SLATE)
save(fig, "protocol")

# ---------------------------------------------------------------- 5. equations
EQ = {
    "eq_setup": r"$\mathcal{D}_n=\{(x,y)\}$ from users $\mathcal{U}_n\subset\mathcal{U},\;|\mathcal{U}_n|=n,\;|\mathcal{D}_n|=N$;  test on users $u\notin\mathcal{U}$",
    "eq_rho": r"$\rho_n=1-\frac{S^{\mathrm{KD}}_{\mathrm{all}}-S^{\mathrm{KD}}_{n}}{S^{\mathrm{CE}}_{\mathrm{all}}-S^{\mathrm{CE}}_{n}}$",
    "eq_qkd": r"$q_{\mathrm{KD}}(x)\propto p_T(\cdot\,|\,x)^{1/\tau}$",
    "eq_qperm": r"$q_{\mathrm{perm}}(x)=\Pi_x\,q_{\mathrm{KD}}(x)$",
    "eq_qls": r"$q_{\mathrm{LS}}=m\,e_y+\frac{1-m}{K-1}(\mathbf{1}-e_y)$",
    "eq_rw": r"$w_y\propto 1/\hat{\pi}_n(y)$",
    "eq_oracle": r"$\tilde{p}(k\,|\,x)\propto p(k\,|\,x)\,\pi_u(k)/\pi(k)$",
    "eq_gain": r"$\Delta(d)=F_1^{\,\mathrm{fine\text{-}tuned}}(d)-F_1^{\,\mathrm{cross\text{-}user}}(d)$",
    "eq_hmm": r"$\alpha_t(k)\propto\left[\sum_{j}\alpha_{t-1}(j)\,\left(A^{\Delta_t}\right)_{jk}\right]\frac{p_S(k\,|\,x_t)}{\pi(k)^{\beta}},\qquad \hat{y}_t=\arg\max_k\,\alpha_t(k)$",
    "eq_qctx": r"$q_{\mathrm{ctx}}(x_t)\propto P_T(y_t\,|\,x_{1:T})^{1/\tau}$",
    "eq_pc": r"$p_{\mathrm{pc}}(k\,|\,x)\propto p_{\mathrm{ft}}(k\,|\,x)\,\frac{\pi(k)}{\frac{1}{2}\pi_{\mathrm{seg}}(k)+\frac{1}{2}\pi(k)}$",
    "eq_loss": r"$\mathcal{L}=(1-\alpha)\,\mathrm{CE}(y,\sigma(z))+\alpha\,\tau^{2}\,\mathrm{KL}(q\,\|\,\sigma(z/\tau))$",
}
for name, tex in EQ.items():
    fig = plt.figure(figsize=(0.1, 0.1))
    fig.text(0, 0, tex, fontsize=20, color=INK)
    save(fig, name, transparent=True)
print("figures done")
