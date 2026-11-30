"""E4: who benefits from personalization? Correlates per-user personalization gain with class shares.
Usage: python scripts/heterogeneity.py res_norm_willetts_b120 res_prior_willetts"""
import sys
import pandas as pd
from scipy.stats import spearmanr

norm_dir = sys.argv[1] if len(sys.argv) > 1 else "res_norm_willetts_b120"
prior_dir = sys.argv[2] if len(sys.argv) > 2 else "res_prior_willetts"
p = pd.read_csv(f"{norm_dir}/per_user_results.csv", index_col=0)
q = pd.read_csv(f"{prior_dir}/user_class_proportions.csv", index_col=0)
gain = (p.f1_personalized_all - p.f1_cross_user).rename("gain")
d = q.join(gain, how="inner")
for c in q.columns:
    r, pv = spearmanr(d[c], d.gain)
    print(f"{c:<18} rho={r:+.2f} p={pv:.3f}")
print(d.sort_values("gain", ascending=False).head(10).round(3))
