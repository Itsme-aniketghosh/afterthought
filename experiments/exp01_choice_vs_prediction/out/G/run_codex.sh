#!/usr/bin/env bash
# usage: run_codex.sh <batch files...>  -> codex_<batch>.jsonl (skips finished ones), 4 in parallel
cd "$(dirname "$0")"
one() { b=$1; o=codex_${b%.jsonl}.jsonl; [ -s "$o" ] && [ $(wc -l < "$o") -ge $(wc -l < "$b") ] && return
  (cat RUBRIC.md; echo; echo "ROWS:"; cat "$b") | timeout 1800 codex exec -s read-only --skip-git-repo-check --ephemeral -o "$o.tmp" \
    "Grade every row below with the rubric, one output line per row, same order. Do not run any commands or read files; output only the JSONL grade lines." > "$o.log" 2>&1
  grep '^{' "$o.tmp" > "$o"; rm -f "$o.tmp"; echo "$b -> $(wc -l < "$o") / $(wc -l < "$b")"; }
export -f one
printf '%s\n' "$@" | xargs -P 4 -I{} bash -c 'one {}'
