#!/bin/bash
# Run one exp01 config, fast path.  Submit: sbatch -p gpu --gres=gpu:h200:1 -t 04:00:00 ~/a/c/run_exp.sh A002
# Reads ~/a/c/<RUN>.json. Env: unpack /scratch/ghosh.anik/a/env.tar.gz if it exists, else build a venv on node-local /tmp (~5-10 min).
# Writes to the config's out_dir on /tmp; small results are rsynced to /scratch/ghosh.anik/a/o/<RUN> every 5 min and on EXIT,
# so finished models can be pulled mid-run. Resumable: run.py / rm_score.py skip models with *.done.
#SBATCH --job-name=A
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH --output=/home/ghosh.anik/a/l/%j.out
set -eo pipefail   # no -u: activate scripts reference unset vars
umask 077
shopt -s nullglob
R=$1
C=$HOME/a/c
CFG=$C/$R.json
S=/scratch/ghosh.anik/a/o/$R
E=/tmp/$USER-aenv-$SLURM_JOB_ID
HFT=/tmp/$USER-ahf-$SLURM_JOB_ID   # node-local, per job, for new downloads (base, RM): config cache_dir null -> HF_HOME/hub
[ -f "$CFG" ] || { echo "no config $CFG"; exit 1; }
scontrol update JobId=$SLURM_JOB_ID JobName=$R || true

# reap our own env dirs left by SIGKILLed jobs; only if squeue works and lists this job as running
run=$(squeue -h -u $USER -t R -o %i) && grep -qx "$SLURM_JOB_ID" <<<"$run" &&
  for d in /tmp/$USER-aenv-*; do grep -qx "${d##*-}" <<<"$run" || rm -rf "$d"; done; true

# on exit: failed/timed-out runs go back on the queue (max 4 retries), then the queue tops itself up (cluster/next.sh)
requeue() { local t; t=$(cat "$S/.tries" 2>/dev/null || echo 0)
  if [ "$1" -ne 0 ] && [ "$t" -lt 4 ]; then echo $((t+1)) > "$S/.tries"; echo "$R" >> "$HOME/a/queue"; fi
  bash "$C/next.sh" || true; }
trap 'st=$?; rm -rf "$E" "$HFT"; requeue $st' EXIT
mkdir -p "$E" "$S" "$HFT"
echo "== $(date -Is) env start host=$(hostname)"
if [ -f /scratch/ghosh.anik/a/env.tar.gz ]; then
  tar -xzf /scratch/ghosh.anik/a/env.tar.gz -C "$E"; source "$E/bin/activate"; conda-unpack
else
  export PIP_CACHE_DIR=$E/pipcache
  /shared/EL9/explorer/anaconda3/2024.06/bin/python3 -m venv "$E"; source "$E/bin/activate"
  # driver is CUDA 12.3 -> cu126 wheels; hub<1.0 must be in the same install as transformers
  pip install -q torch==2.9.1 --index-url https://download.pytorch.org/whl/cu126
  pip install -q transformers==4.57.6 "huggingface_hub<1.0" accelerate safetensors sentencepiece protobuf scikit-learn
  pip freeze > "$S/freeze.txt"
fi
export PYTHONNOUSERSITE=1 HF_HOME=$HFT HF_HUB_DISABLE_TELEMETRY=1 PYTHONUNBUFFERED=1
python -c "import torch, transformers; print(torch.__version__, transformers.__version__, 'cuda', torch.cuda.is_available())"
echo "== $(date -Is) env ready"

# probe-only config: {"probe_runs": ["A002", ...]} -> probe.py on those finished runs' scratch dirs (reports written there)
P=$(python -c 'import json,sys; print(" ".join(json.load(open(sys.argv[1])).get("probe_runs", [])))' "$CFG")
if python -c 'import json,sys; sys.exit(0 if "judge" in json.load(open(sys.argv[1])) else 1)' "$CFG"; then
  cd "$C"
  # optional "prep": {"dir": scratch dir, "jsonl": [finished run outputs]} -> blind grading batches in <dir>/grading2 (fails until all are done)
  PD=$(python -c 'import json,sys; print(json.load(open(sys.argv[1])).get("prep", {}).get("dir", ""))' "$CFG")
  if [ -n "$PD" ] && [ ! -f "$PD/grading2/key.csv" ]; then
    python grade_prep2.py "$PD" $(python -c 'import json,sys; print(" ".join(json.load(open(sys.argv[1]))["prep"]["jsonl"]))' "$CFG") ||
      { echo "inputs not finished; back on the queue in 20 min"; touch "$S/.delay"; echo "$R" >> "$HOME/a/queue"; exit 0; }
  fi
  python judge.py "$CFG" 2>&1 | tee "$S/judge.log"   # writes judge_*.jsonl next to the batches (scratch)
  exit
fi
if [ -n "$P" ]; then
  cd "$C"; python probe.py $(for p in $P; do echo /scratch/ghosh.anik/a/o/$p; done) 2>&1 | tee "$S/probe.log"
  exit
fi

O=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["out_dir"])' "$CFG")
case "$O" in /tmp/?*) ;; *) echo "out_dir must be under /tmp: $O"; exit 1 ;; esac
rm -rf "$O"; mkdir -p "$O"
rsync -a "$S/" "$O/"
# periodic copy-back of small files (jsonl, .done, logs) so results can be pulled while the job runs
( while sleep 300; do rsync -a --exclude '*.pt' "$O/" "$S/"; done ) & SYNC=$!
# keep $O if the final copy-back fails, so nothing is lost
trap 'st=$?; kill $SYNC 2>/dev/null; rsync -a "$O/" "$S/" && rm -rf "$O"; rm -rf "$E" "$HFT"; requeue $st' EXIT

cd "$C"
nvidia-smi --query-gpu=name,memory.total --format=csv
if python -c 'import json,sys; sys.exit(0 if "directions" in json.load(open(sys.argv[1])) else 1)' "$CFG"; then
  python directions.py "$CFG" 2>&1 | tee -a "$O/run.log"   # direction tracking config (exp06)
  exit
fi
if python -c 'import json,sys; sys.exit(0 if "delta_pairs" in json.load(open(sys.argv[1])) else 1)' "$CFG"; then
  python delta_norms.py "$CFG" 2>&1 | tee -a "$O/run.log"    # weight-delta norms (exp10h)
  exit
fi
if python -c 'import json,sys; sys.exit(0 if "pairs" in json.load(open(sys.argv[1])) else 1)' "$CFG"; then
  python patch.py "$CFG" 2>&1 | tee -a "$O/run.log"    # weight patching config (exp07)
  exit
fi
if python -c 'import json,sys; sys.exit(0 if "alphas" in json.load(open(sys.argv[1])) else 1)' "$CFG"; then
  python steer.py "$CFG" 2>&1 | tee -a "$O/run.log"    # steering config (exp05)
  exit
fi
python run.py "$CFG" 2>&1 | tee -a "$O/run.log"        # cached stages first (config order), then base
echo "== $(date -Is) stages done"
python rm_score.py "$CFG" 2>&1 | tee -a "$O/rm.log"    # reward model last: it is a download + extra assumption
echo "== $(date -Is) all done"
