#!/usr/bin/env bash
# Laptop (Git Bash) helper for exp01 on Explorer.
#   cluster/sync.sh push        code + configs -> ~/a/c  (config_A002_7b.json lands as A002.json)
#   cluster/sync.sh pull A002   /scratch/ghosh.anik/a/o/A002 -> out/A002
set -euo pipefail
cd "$(dirname "$0")/.."                       # experiments/exp01_choice_vs_prediction
SSH=../../cluster/explorer-ssh.sh
SCP="scp -o BatchMode=yes -o ConnectTimeout=20"
case "${1:-}" in
  push)
    timeout 90 $SSH 'umask 077; mkdir -p ~/a/c ~/a/l /scratch/ghosh.anik/a/o /scratch/ghosh.anik/a/h; chmod 700 ~/a /scratch/ghosh.anik/a'
    timeout 90 $SCP run.py rm_score.py probe.py judge.py steer.py directions.py patch.py grade_prep2.py ITEMS_NOTES.md RUBRIC_v2.md items.jsonl items_v2.jsonl items_mp_parts.jsonl items_rep.jsonl items_rep_parts.jsonl items_v3.jsonl items_v3_mp_parts.jsonl cluster/build_env.sh cluster/run_exp.sh cluster/next.sh explorer:a/c/
    timeout 90 $SCP -r directions_data explorer:a/c/
    for f in config_A[0-9][0-9][0-9]_*.json; do  # config_A002_7b.json -> A002.json (no model names on the cluster)
      n=${f#config_}; timeout 90 $SCP "$f" "explorer:a/c/${n%%_*}.json"
    done ;;
  pull)
    R=${2:?run id}; mkdir -p out
    timeout 600 $SCP -r "explorer:/scratch/ghosh.anik/a/o/$R" out/ ;;  # longer: hidden-state .pt files, a few hundred MB
  peek)  # results so far, without the big hidden-state files
    R=${2:?run id}; mkdir -p "out/$R"
    timeout 120 $SCP "explorer:/scratch/ghosh.anik/a/o/$R/*.jsonl" "explorer:/scratch/ghosh.anik/a/o/$R/*.done" "explorer:/scratch/ghosh.anik/a/o/$R/*.log" "out/$R/" || true ;;
  *) echo "usage: $0 push | pull RUN"; exit 1 ;;
esac
