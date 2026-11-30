#!/usr/bin/env bash
# Reproduce every experiment (E2-E11). Usage: bash scripts/run_all.sh /path/to/capture24
# Total runtime on a laptop: roughly 8-12 hours. Each block can also be run on its own.
set -euo pipefail
DATA=${1:-capture24}
S=src

# ---- preprocessing (about 25 min per label scheme)
python3 $S/capture24_prior_check.py prepare --data-dir "$DATA" --label-dict "$DATA/annotation-label-dictionary.csv" \
  --label-col label:Walmsley2020 --out-dir feats_walmsley
python3 $S/capture24_prior_check.py prepare --data-dir "$DATA" --label-dict "$DATA/annotation-label-dictionary.csv" \
  --label-col label:WillettsSpecific2018 --out-dir feats_willetts

# ---- E2: label-shift diagnosis (prior correction, 60-min interleaved blocks)
python3 $S/capture24_prior_check.py run --feat-dir feats_walmsley --out-dir res_walmsley_v2
python3 $S/capture24_prior_check.py run --feat-dir feats_willetts --out-dir res_prior_willetts

# ---- E3: per-user normalization and leakage check
python3 $S/capture24_user_norm.py --feat-dir feats_walmsley --out-dir res_norm
python3 $S/capture24_user_norm.py --feat-dir feats_walmsley --out-dir res_norm_b120 --block-min 120 --buffer-min 10
python3 $S/capture24_user_norm.py --feat-dir feats_willetts --out-dir res_norm_willetts_b120 \
  --block-min 120 --buffer-min 10 --variants raw_plus_user_z

# ---- E4: heterogeneity of personalization gains
python3 scripts/heterogeneity.py res_norm_willetts_b120 res_prior_willetts

# ---- E5: time-distance decay
python3 $S/capture24_time_decay.py --feat-dir feats_walmsley --out-dir res_decay_walmsley
python3 $S/capture24_time_decay.py --feat-dir feats_willetts --out-dir res_decay_willetts

# ---- E6: temporal adaptation, first version (beta = 1)
python3 $S/capture24_temporal_adapt.py --feat-dir feats_walmsley --out-dir res_temporal_walmsley
python3 $S/capture24_temporal_adapt.py --feat-dir feats_willetts --out-dir res_temporal_willetts

# ---- E7: main table (identical evaluation windows)
python3 $S/capture24_main_table.py --feat-dir feats_walmsley --out-dir res_main_walmsley
python3 $S/capture24_main_table.py --feat-dir feats_willetts --out-dir res_main_willetts

# ---- E8: KD coverage study and reweighting (RQ1, RQ2)
python3 $S/capture24_kd.py --feat-dir feats_walmsley --out-dir res_kd_walmsley --conds CE,KD,CE+rw,KD+rw
python3 $S/capture24_kd.py --feat-dir feats_willetts --out-dir res_kd_willetts --conds CE,KD,CE+rw,KD+rw

# ---- E9 + E11: temporally smoothed targets and mechanism controls (superset of the E9 run)
python3 $S/capture24_kd.py --feat-dir feats_walmsley --out-dir res_kdmech_walmsley --conds CE,KD,LS,KDperm,KDctx
python3 $S/capture24_kd.py --feat-dir feats_willetts --out-dir res_kdmech_willetts --conds CE,KD,LS,KDperm,KDctx

# ---- E10: pseudo-label personalization with prior correction
python3 $S/capture24_pseudo_label.py --feat-dir feats_walmsley --out-dir res_pseudo_pc_walmsley
python3 $S/capture24_pseudo_label.py --feat-dir feats_willetts --out-dir res_pseudo_pc_willetts

echo "All experiments finished. See res_*/summary.txt"
