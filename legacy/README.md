# Legacy code

`capture24_prior_check_v1.py` is the first version of the label-shift experiment (E1 in the paper's appendix).
It splits each test user's recording into time-ordered halves and uses a weak within-user reference.
Both design choices were later found to be flawed (see Appendix D of the paper), and its results are
superseded by E2 (`src/capture24_prior_check.py run`). It is kept only for transparency.
It expects participant files named `P*.csv.gz` and has not been updated with later fixes.
