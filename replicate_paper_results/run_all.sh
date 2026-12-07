#!/usr/bin/env bash
# Recreate the whole replication of Ramirez et al. (2024) from an empty data/ folder.
#
#   bash run_all.sh            # data + checks + every figure (about 2 GB of downloads, ~12 min on 16 cores after the downloads)
#   bash run_all.sh data       # only download and build the three datasets into data/processed/
#   bash run_all.sh figures    # only the tests and figures (needs the datasets)
#
# Uses the `python` on PATH; set PY=/path/to/python to use another interpreter.
# The barycenters use the batched NumPy port of POT (BACKEND=numpy, as for the results in replicate_results.md):
# it solves all problems at once with multithreaded BLAS. BACKEND=pot calls POT one problem at a time and is
# far slower (Fig. 2 alone takes more than 15 min). tests/test_otrep.py checks that both agree.
# Set up the environment first (README.md): conda env create -f environment.yml, or pip install -r requirements.txt.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
STEP=${1:-all}
BACKEND=${BACKEND:-numpy}

run() { echo; echo ">>> $*"; "$PY" "$@"; }

if [[ $STEP == all || $STEP == data ]]; then
    run scripts/build_blackbody.py        # Fig. 2 black bodies (no download)
    run scripts/download_models.py        # CMFGEN models from Zenodo (~1 GB extracted)
    run scripts/build_models.py           # -> data/processed/model_spectra_ot.h5
    run scripts/download_data.py          # observed SNe: OSC JSON + CSP SN II tarball (~720 MB)
    run scripts/build_dataset.py          # -> data/processed/sn_spectra_ot.h5
    run scripts/validate_dataset.py       # checks and figures in data/processed/validation/
fi

if [[ $STEP == all || $STEP == figures ]]; then
    run tests/test_otrep.py
    run fig2_blackbody.py --backend "$BACKEND"                 # Fig. 2, alpha linear in T
    run fig2_blackbody.py --alpha invT --backend "$BACKEND"    # Fig. 2, alpha linear in 1/T
    run fig3_model_pairs.py --backend "$BACKEND"               # Test 1 / Fig. 3; writes the Sigma(eps) planes used below
    run fig5_model_windows.py --backend "$BACKEND"             # Test 2 / Figs. 4-5
    run fig6_observed.py --backend "$BACKEND"                  # Test 3 / Fig. 6 and the leave-one-out check
    run diagnose_exact_w2.py              # why exact W2 loses to linear interpolation
    run moving_line.py                    # toy: a moving line under each method
fi
echo; echo "done: outputs in $(pwd)/outputs"
