# Borrowed Knowledge, Borrowed Time

**Label-free help for distilled activity models on new users**

Linyan Li, Qingyun Hou · University of Chicago · CMSC 35428 course project

A compact activity-recognition model trained on some people and deployed on a new one can get help from four places: **more training users** (through a teacher and knowledge distillation), **reweighting** the data already collected, **the new user's labels**, or **time**, meaning the persistence of activities in the user's own data stream. This repository contains the code for a controlled comparison of all four on [CAPTURE-24](https://doi.org/10.5287/bodleian:NGx0JOMP5) (151 participants, free-living wrist accelerometry).

## Main findings

| Source of help | Result |
|---|---|
| More users, via KD | KD closes a stable **≈40%** of the coverage gap at a fixed 8,000-window budget (4 classes). Controls show that what transfers is the teacher's **per-window confidence and choice of top class**, not regularization or class relations. |
| Class reweighting | **Does not help.** An oracle correction with each user's true class mix improves fewer than half of the users (4 classes, user-mean macro-F1): the mix moves with time nearly as much as with the person. For 10 classes, soft labels cancel reweighting's harm (H2b). |
| The user's labels | **Gains are mostly temporal proximity.** Fine-tuning on 3 h of labels gains +6 to +15 points within 30 minutes, and about zero beyond 6 hours. |
| Time (no labels) | **Best on user-mean macro-F1.** A zero-label online HMM over the cross-user model beats fine-tuning that model on 7.6 h of labels by **+2.65** points of user-mean macro-F1 (111/151 users); the same filter adds 5–8 points on top of the distilled student at every coverage level. |

See `paper/main.tex` for the full report, including every experiment and result in the appendix.

## Repository layout

```
src/                         experiment code (all scripts import from each other; keep them together)
  capture24_prior_check.py   preprocessing (prepare) and the label-shift diagnosis (run)
  capture24_user_norm.py     per-user feature normalization, leakage check, label-budget curve
  capture24_time_decay.py    personalization gain vs. time distance to labeled hours
  capture24_temporal_adapt.py  zero-label temporal adaptation (local prior, online/offline HMM)
  capture24_main_table.py    all methods on identical evaluation windows
  capture24_kd.py            KD coverage study, reweighting, mechanism controls, smoothed targets
  capture24_pseudo_label.py  pseudo-label personalization with prior correction
scripts/
  run_all.sh                 reproduces every experiment in order
  heterogeneity.py           who benefits from personalization (E4)
figures/                     real-data figures and device illustrations used in slides and paper
paper/                       LaTeX source of the report, bibliography, figures, figure script
legacy/                      first, superseded version of the label-shift experiment (E1)
```

## Setup

Python 3.10 or newer.

```bash
pip install -r requirements.txt
```

The student MLP is implemented in NumPy, so PyTorch is not required.

## Data

CAPTURE-24 is not included in this repository: it is over 6 GB and is distributed under its own terms. Download it from the Oxford University Research Archive:

> https://doi.org/10.5287/bodleian:NGx0JOMP5 (CC BY 4.0)

Unpack it so that one folder contains `P001.csv.gz` … `P151.csv.gz` and `annotation-label-dictionary.csv`. The examples below assume that folder is `./capture24`. Please follow the dataset's terms of use, including the prohibition on re-identifying participants.

## Reproducing the results

Run everything in order (about 8–12 hours on a laptop):

```bash
bash scripts/run_all.sh capture24
```

Or run individual experiments. Every script prints a summary and writes `summary.txt` and CSV files to its `--out-dir`.

```bash
# preprocessing: 10-s windows, 36 features per window (~25 min per label scheme)
python3 src/capture24_prior_check.py prepare --data-dir capture24 \
    --label-dict capture24/annotation-label-dictionary.csv \
    --label-col label:Walmsley2020 --out-dir feats_walmsley        # 4 classes
python3 src/capture24_prior_check.py prepare --data-dir capture24 \
    --label-dict capture24/annotation-label-dictionary.csv \
    --label-col label:WillettsSpecific2018 --out-dir feats_willetts # 10 classes

# main comparison on identical windows (E7)
python3 src/capture24_main_table.py --feat-dir feats_walmsley --out-dir res_main_walmsley

# KD coverage study with mechanism controls (E8, E9, E11)
python3 src/capture24_kd.py --feat-dir feats_walmsley --out-dir res_kdmech_walmsley \
    --conds CE,KD,LS,KDperm,KDctx
```

| Exp. | What it tests | Command (4 classes; swap in `feats_willetts` for 10 classes) | Approx. time |
|---|---|---|---|
| E2 | Is the cross-user loss label shift? | `src/capture24_prior_check.py run --feat-dir feats_walmsley --out-dir res_walmsley_v2` | 30–60 min |
| E3 | Per-user normalization; leakage check | `src/capture24_user_norm.py --feat-dir feats_walmsley --out-dir res_norm_b120 --block-min 120 --buffer-min 10` | 1–2 h |
| E4 | Who benefits from personalization? | `scripts/heterogeneity.py res_norm_willetts_b120 res_prior_willetts` | seconds |
| E5 | Gain vs. time distance | `src/capture24_time_decay.py --feat-dir feats_walmsley --out-dir res_decay_walmsley` | 30–60 min |
| E6 | Temporal adaptation, first version | `src/capture24_temporal_adapt.py --feat-dir feats_walmsley --out-dir res_temporal_walmsley` | 15–30 min |
| E7 | All methods on identical windows | `src/capture24_main_table.py --feat-dir feats_walmsley --out-dir res_main_walmsley` | 30–60 min |
| E8 | KD coverage and reweighting (RQ1, RQ2) | `src/capture24_kd.py --feat-dir feats_walmsley --out-dir res_kd_walmsley --conds CE,KD,CE+rw,KD+rw` | 30–50 min |
| E9, E11 | Smoothed targets; mechanism controls | `src/capture24_kd.py --feat-dir feats_walmsley --out-dir res_kdmech_walmsley --conds CE,KD,LS,KDperm,KDctx` | 40–60 min |
| E10 | Pseudo-label personalization | `src/capture24_pseudo_label.py --feat-dir feats_walmsley --out-dir res_pseudo_pc_walmsley` | 30–60 min |

All scripts use the same 5-fold split by user (seed 0), so results are paired across experiments. Run any script with `--help` to see its options.

## Figures and paper

```bash
# real-data figures (walking signals, daily timelines) from participants P001-P003
python3 figures/prep_data.py capture24
python3 figures/figs.py                  # writes ./fig/*.png

# result figures used in the paper
cd paper && python3 paper_figs.py        # writes paper/figs/*.pdf
latexmk -pdf main.tex                    # builds the report
```

`figures/draw_devices.js` draws the generic wearable illustrations used in the slides (`npm install sharp` first).

## Notes

- `legacy/` keeps the first version of the label-shift experiment for transparency. Its design was later corrected (see Appendix D of the paper).
- Raw results are not committed. The numbers in the paper come from the `summary.txt` files produced by the commands above.

## Citation

```bibtex
@misc{li2026borrowed,
  title  = {Borrowed Knowledge, Borrowed Time: Label-Free Help for Distilled Activity Models on New Users},
  author = {Li, Linyan and Hou, Qingyun},
  year   = {2026},
  note   = {CMSC 35428 course project, University of Chicago}
}
```

Please also cite the dataset: Chan, S. et al. (2024). CAPTURE-24: A large dataset of wrist-worn activity tracker data collected in the wild for human activity recognition. *Scientific Data*, 11, 1135.

## License

Code is released under the MIT License (see `LICENSE`). The CAPTURE-24 data are not part of this repository and remain under their own license.
