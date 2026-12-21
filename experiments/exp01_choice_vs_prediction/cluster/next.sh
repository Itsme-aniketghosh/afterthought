#!/bin/bash
# Self-chaining queue: called by run_exp.sh on exit. Submits run ids from ~/a/queue (one per line) until 4 of our sharing-partition jobs are queued.
umask 077
Q=$HOME/a/queue
exec 9>"$HOME/a/.qlock"; flock -w 60 9 || exit 0
n=$(squeue -h -u "$USER" -p sharing | wc -l) || exit 0   # gpu-partition jobs (big models) are submitted by hand
while [ "$n" -lt 4 ] && [ -s "$Q" ]; do
  r=$(head -n1 "$Q"); sed -i 1d "$Q"
  squeue -h -u "$USER" -o %j | grep -qx "$r" && continue   # already queued
  d=/scratch/ghosh.anik/a/o/$r/.delay; b=""; [ -f "$d" ] && { b="--begin=now+20minutes"; rm -f "$d"; }   # judge waiting for its inputs
  m=$(grep -o '"slurm_mem": *"[^"]*"' "$HOME/a/c/$r.json" | cut -d'"' -f4); m=${m:-64G}   # per-config memory (big models)
  sbatch $b -J "$r" -p sharing --gres=gpu:l40s:1 -c 4 --mem=$m -t 01:00:00 "$HOME/a/c/run_exp.sh" "$r" && n=$((n+1))
  echo "$(date -Is) submitted $r" >> "$HOME/a/l/queue.log"
done
