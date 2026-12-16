#!/bin/bash
# Usage: bash run.sh selftest | trial | run1 | run2
# selftest: tiny random model on CPU, checks that every part runs (numbers are meaningless).
# trial:    40 fit steps, 200 test questions (a few minutes on the GPU).
# run1/2:   the full experiment with fit seed 1 / 2 (needs a 48 GB GPU, about 1.5 h).
cd "$(dirname "$0")"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCHDYNAMO_DISABLE=1
case "${1:-selftest}" in
  selftest) python3 -u 35_x.py --selftest --joint_steps 0 ;;
  trial)    pip install -q -r requirements.txt; python3 -u 35_x.py --fit_steps 40 --joint_steps 0 --n_test 200 2>&1 | tee log_trial.txt ;;
  run1)     pip install -q -r requirements.txt; python3 -u 35_x.py --joint_steps 0 --fit_seed 1 2>&1 | tee log_run1.txt ;;
  run2)     pip install -q -r requirements.txt; python3 -u 35_x.py --joint_steps 0 --fit_seed 2 2>&1 | tee log_run2.txt ;;
  *) echo "unknown mode"; exit 1 ;;
esac
