# A. Cluster


## A.1 Access

| Item | Value |
|---|---|
| Host | `login.explorer.northeastern.edu` (ssh alias `explorer` in `~/.ssh/config`) |
| User | `ghosh.anik` |
| Auth | SSH key only since 2026-11-06 (RC retired password login). Key `~/.ssh/ghosh.anik-20261027T134646Z`, issued by RC and downloaded from the cluster's `~/.ssh`; `IdentityFile` in `Host explorer`. `spar/explorer-ssh.sh` runs ssh with `BatchMode=yes`, so it fails fast instead of prompting. `explorer-askpass.sh` was deleted on 2026-11-09. |
| Key auth | The old `~/.ssh/id_ed25519` is rejected. If the RC key stops working, re-download it from Open OnDemand (Files → Home → `.ssh`, show dot files). |
| Groups (2026-10-05) | `users`, `MLOPS-DADS7305` |
| RC docs | https://rc-docs.northeastern.edu/en/explorer-main/ (project mgmt: `.../managingprojects/index.html`) |

Usage pattern from the laptop (Git Bash):
```bash
cd "d:/github/mech interp/spar/ground-truth-probes"
timeout 90 ../explorer-ssh.sh 'squeue -u $USER'
```
Each call opens a new SSH connection, so batch several commands into one call.

## A.2 Storage

| Path | Size / quota | Notes |
|---|---|---|
| `/projects/Meridian` | 1 TB quota (fs shows 1.5T) | Owner `r.mohammadi`, group `Meridian`, mode `drwxrws---+`, setgid. ACL: `group:Meridian:rwx`, `group:rc:rwx`, `other::---`. On 2026-10-05 the `Meridian` group had only `r.mohammadi`, so ghosh.anik gets **Permission denied**. Fix: RC (Serena, ticket TASK10072615) or r.mohammadi adds the user via the `project` command. Takes effect on the next login. Extension form: https://bit.ly/NURC-StorageExtension |
| `$HOME` (`/home/ghosh.anik`) | small (exact quota TBD) | Code, envs, and dotfiles only. `du -sh ~` timed out during the first check. |
| `/scratch/ghosh.anik` | shared 1.5 PB fs, 90% full | Exists, mode 700. Old files get purged, so use it only for temporary data. |

Planned layout once access works. It's a per-user subdir, mode 700, with the inherited group ACL stripped (see A.8). Directory names are deliberately generic because they show up in public job metadata:
```
$W = /projects/Meridian/ghosh.anik/          # chmod 700, setfacl -b -k
├── w/        # git clone of upstream (code)
├── e/        # uv venv + UV_CACHE_DIR
├── h/        # HF_HOME (model weights cache)
├── c/        # private Hydra run configs: R001.yaml, ...
├── o/        # outputs: {model}-{dataset}/hidden_states, seed_N/trained_probe, eval JSON
└── l/        # slurm logs: %j.out
```

## A.3 Partitions (from `sinfo`, 2026-10-05)

| Partition | Time limit | GPUs (nodes × per-node) |
|---|---|---|
| `gpu` | 8:00:00 | v100-pcie 4×2, v100-sxm2 11×4 (+2×3), t4 1×4, a100 1×3 + 2×4, **h200 4×8** |
| `gpu-short` | 2:00:00 | same nodes as `gpu` |
| `gpu-interactive` | 2:00:00 | same nodes as `gpu` |
| `sharing` | 1:00:00 | a100 (5×8, 1×7, 1×3), h100 1×4, h200 2×8, l40s, l40, a6000, a5000, rtx6000, v100, p100, a30, mi50, quadro |
| `short` (default) | 2-00:00:00 | CPU partition. One node lists a v100-sxm2 GRES. |

**Per-user QOS limits** (`sacctmgr show qos`, 2026-10-05). Going over them gives `QOSMaxSubmitJobPerUserLimit`.

| Partition (QOS) | Max submitted | Max running | Max GPUs |
|---|---|---|---|
| `sharing` | 4 | 2 | 2 |
| `gpu-short` | 8 | 2 | 2 |
| `gpu` | 8 | 4 | 4 (and **max 1 GPU per job**, `QOSMaxGRESPerJob`) |
| `gpu-interactive` | 4 | 2 | — |
| `multigpu` (needs approval) | 8 | 4 | 8 |
| `short` (CPU) | — | 50 | 1024 CPU |

→ Multi-GPU in one job is **not allowed** on `gpu` (use `extract.num_shards` on branch `aniket/count-countdown-sharded-extraction` to split extraction into parallel single-GPU jobs). Up to **8 GPUs can run in parallel** across `sharing` + `gpu-short` + `gpu`, with about 20 jobs queued. Spread job sets across partitions. Dependent jobs (`-d afterok:`) count toward the submit limit while pending.

Request syntax (verified: `--gres=gpu:1` and `--gres=gpu:a100:1` were both accepted): `#SBATCH --partition=gpu --gres=gpu:a100:1`. For 7–8B models, prefer `a100` or `h200` (bf16 support). The V100 does not do bf16.

## A.4 Software

- `python3` → `/shared/EL9/explorer/anaconda3/2024.06/bin/python3` (Anaconda 2024.06, default on PATH). Version not checked yet, and the upstream code needs **≥ 3.12**.
- `git` → `/usr/bin/git`
- `uv`: not installed. Plan: `curl -LsSf https://astral.sh/uv/install.sh | sh`, which installs into `~/.local/bin`, then `uv python install 3.12`.
- CUDA modules: `cuda/12.1.1`, `cuda/12.3.0`, `cuda/12.8.0`, `cuda/13.2.0`. torch wheels ship their own CUDA runtime, so a module is probably only needed for compiling extensions.

## A.5 Env setup checklist (not done yet)
- [ ] Get access to `/projects/Meridian`; create `$W` with the A.8 lockdown (`mkdir -p $W/{w,e,h,c,o,l} && chmod -R 700 $W && setfacl -R -b -k $W`). Add `umask 077` to `~/.bashrc`.
- [ ] Install `uv`; set `UV_CACHE_DIR` and the venv location under the project dir
- [ ] Clone upstream and run `uv sync`
- [ ] `HF_HOME=/projects/Meridian/ghosh.anik/hf_cache`. Aniket runs `huggingface-cli login` personally (Llama-3.1 is gated) and accepts the licenses.
- [ ] `wandb login` (Aniket does this personally), or set `wandb.enabled=false`
- [ ] Smoke test: `qwen3_0.6b` on a few gsm8k samples, all stages, on `gpu-short`

## A.6 Slurm cheat sheet + job tracking
```bash
sbatch <script>.sbatch          # script text also pasted into the run section of runs.md
squeue -u $USER
sacct -j <jobid> --format=JobID,State,Elapsed,MaxRSS,ExitCode
scancel <jobid>
tail -n 50 /projects/Meridian/ghosh.anik/l/<jobid>.out
```

**Tracking snapshot.** Run this on every check-in, then update the "Job tracker" table at the top of `runs.md`:
```bash
timeout 90 ../explorer-ssh.sh '
  squeue -u $USER -o "%.10i %.9P %.8T %.10M %.10l %.6D %R";
  sacct -u $USER -S now-3days -X --format=JobID,JobName%8,Partition,AllocTRES%30,State,Elapsed,ExitCode;
  du -sh /projects/Meridian/ghosh.anik 2>/dev/null'
```
- States to act on: `FAILED`, `OUT_OF_MEMORY`, or `TIMEOUT` means reading the log tail, recording the cause and fix in the run section, and asking before resubmitting anything big. `PENDING` with reason `QOSMaxGPUPerUserLimit` / `Priority` is normal; just note it.
- While jobs run during a live session, the Monitor tool can poll `squeue` until the job leaves the queue. A Slurm job doesn't notify us, so poll at a sensible interval (about 10 min), not constantly.

## A.7 Log of cluster findings
- 2026-10-05: first login OK (password via askpass, no Duo). Meridian permission denied. Ran the partition survey.
- 2026-10-05: privacy audit: `PrivateData = none`, home and scratch are 700, umask 0022. Details in A.8.
- 2026-10-06: **Don't update `~/w` while jobs are running.** Each new python process (e.g. a train stage that starts after extract) imports whatever code is in `~/w` at that moment. This happened once (R002 job 10852519 started at `bc4b9d4`, and `~/w` moved to `c2cb70f` mid-run). The changes didn't affect gsm8k, so no harm. If a code change is needed mid-wave, clone into `~/w2` and point new jobs at it.
- 2026-10-06: GPU utilization with /dev/shm extraction: alternates ~76% / 0% at 1 s sampling, 4.8 s/sample for Llama on an A100 (vs. 7–13 s and ~0% when writing to /scratch). ~68 MB/sample in RAM.
- 2026-10-05: env install lessons (each cost a retry):
  - **Upstream GitHub repo is private.** The cluster has no GitHub creds, so code was shipped as a `git bundle` via scp. To update: re-bundle locally, scp it, then `git pull <bundle>`.
  - **`uv python install` hangs** downloading python-build-standalone. Use the cluster Python instead (`--python /shared/EL9/explorer/anaconda3/2024.06/bin/python3`, 3.12.4) with `UV_PYTHON_DOWNLOADS=never`.
  - **The uv cache on `/scratch` (VAST NFS) hangs.** It sat at 0% CPU for minutes, probably file locking. Put `UV_CACHE_DIR` on node-local `/tmp/$USER-uvc` and use `UV_LINK_MODE=copy`.
  - **The login node SIGKILLs builds:** the `antlr4` sdist build died. Run installs as a Slurm job (`~/c/i.sh`).
  - **Internet goes through a proxy** (`https_proxy=http://10.99.0.130:3128`, set by default). PyPI, HF, pytorch.org and GitHub are all reachable.
  - **The `short` (CPU) partition had about 960 pending jobs; `sharing` had about 14.** For quick jobs, use `sharing` even if they barely need a GPU.
  - **The GPU node driver is CUDA 12.3** (`12030`, seen on d1004). Plain `uv sync` resolves `torch 2.14.1+cu130`, which then reports `cuda.is_available() == False`. Fix (`~/c/i2.sh`): `uv pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu126` (works on 12.x drivers via minor-version compatibility), plus `transformers>=4.57.1,<5` (sync had pulled 5.18.0). **Never re-run plain `uv sync` in `~/w`**, because it would revert both. Pin these on an `aniket/count-countdown-sharded-extraction` branch later.
  - **Always request a bf16-capable GPU type.** `--gres=gpu:1` on `sharing` landed on a Quadro RTX 8000 (Turing, no native bf16). Use `l40s`, `a100`, `a6000`, `a5000`, `h100` or `h200`. Avoid `quadro`, `rtx6000`, `v100*`, `t4`, `p100` and `mi50` (AMD).
  - **The login node SIGKILLs even `python -c "import …"`** (exit 137). It's only good for ssh, sbatch, squeue and file edits. Run every Python or uv command as a job: `~/c/i3.sh` is the install-and-verify template, about 20 s on `sharing`.
  - **Working pin set** (job 10850373; full freeze in `~/c/freeze.txt` on the cluster): `torch==2.9.1+cu126`, `transformers==4.57.6`, `huggingface_hub==0.36.2`, `datasets==5.0.1`, `accelerate==1.15.0`, `wandb==0.30.0`. Without `huggingface_hub<1.0` in the same install command, datasets breaks (`BucketNotFoundError`).
  - Pytest collection failed with `InvalidVersion: None` because it ran *while* i2.sh was reinstalling torch, so the metadata was missing mid-install. Never run jobs that use the venv concurrently with an install.
  - **2026-10-06 — shared storage is too slow for hidden states. This was the critical finding.** Measured with `dd oflag=direct`: `/scratch` wrote <7 MB/s (512 MB didn't finish in 75 s, inside a job on d4054); `$HOME` wrote 5.4 MB/s. Four R002 extraction shards writing about 75 MB/sample to `/scratch` sat at 0% GPU, with python in `D` state. RC sent "GPU idle for 15 min, will cancel" emails for 10851932 and 10851934 and they were cancelled. **Rule: never stream hidden states to shared storage.** Use node-local storage: `/dev/shm` (tmpfs, ~756 GB, counts toward job `--mem`) or `/tmp` (NVMe, ~296 GB free on d4054). Run extract, train and eval in **one job** on the same node (`~/c/r2.sh` pattern), and copy only small outputs (probes, eval JSON, metadata JSONs) back. Recheck once `/projects/Meridian` (a different VAST export) is accessible.
  - **2026-10-06: the paper's SGD probe training can't keep a GPU busy, even with data cached on the GPU.** Test job G001 (10871371, branch `aniket/gpu-cached-offline-training` @ `3e36e10` in `~/w2`, `PYTHONPATH=~/w2/src`, `data.cache_device=cuda`, num_workers 0) ran 400 steps in 3:34, ~1.9 it/s overall. GPU utilization was **0% in 30 of 31 samples** (10 s interval), with 2 GB used. The bottleneck is Python batch prep in `hidden_states_collator` (per-sample target loops), not I/O. RC idle warnings came for R002 (10868478) and R005 (10868479) during training. R005 was cancelled at 2000/4000 steps; R002 was allowed to finish because it was 2 min from done. **Rule: don't run long SGD probe training on GPU nodes.** Options: closed-form ridge on GPU (Amine's `ridge_probe.py` convention; GPU-bound matmuls, minutes), or train on CPU partitions once the data is on fast shared storage (test `/projects/Meridian` write speed when access arrives).
  - **The `gpu` partition rejects CPU-only jobs** (`--gres` omitted gives "Access/permission denied"), and GPU nodes are only in gpu/gpu-short/gpu-interactive. So "extract on a GPU node, then train CPU-only on the same node" isn't possible.
  - **RC idle-GPU policy:** a GPU idle for about 15 min gets a warning email, then cancellation. Keep GPU jobs GPU-bound. Do I/O-heavy or CPU-only stages (training linear heads from disk, evaluation) on CPU or with fast local data.
  - **2026-10-08 — `/projects/Meridian` access granted** (reported by the other Claude session, verified): `id` shows group Meridian (gid 1825891494); `/projects/Meridian` is `drwxrws---+ r.mohammadi:Meridian`, 1.5T VAST export (`vast1-mghpcc-eth.neu.edu:/work_project`), 57M used, top level otherwise empty. Created `$W=/projects/Meridian/ghosh.anik` with `umask 077`, `chmod 700`, `setfacl -b -k` → `drwx--S--- ghosh.anik:Meridian`, ACL `user::rwx group::--- other::---`. Write test from the login node (`dd bs=1M count=256 oflag=direct`): **25 MB/s**, ~4× `/scratch` but still far too slow for hidden states (~70 MB/sample), so the `/dev/shm` rule stands. Nothing moved yet; current jobs keep using `~/g` + `/scratch/ghosh.anik/g`. Token-steering shares this space, so keep to `ghosh.anik/` (our subfolder) and agree a split with it before it creates its own.
  - **2026-10-08 — ridge probes need an 80 GB GPU.** `ridge_count_probe.py` keeps fp64 Moments for all 33 layers × 5 folds on the GPU (~22 GB + concat + eigh workspace) and OOMed on d1026 (A100-40GB) for R059 (job 10931385). The `gpu` partition's A100s are mixed: d1026 = 40 GB (`gpu:a100:3`), d1028–1029 = 80 GB (feature `a100@80g`). Use `--gres=gpu:h200:1` or `--gres=gpu:a100:1 --constraint=a100@80g`. The screen (`scr.sh`) fits on 40 GB.
  - **2026-10-10 — `sharing` limits:** at most 2 submitted jobs per user (`QOSMaxSubmitJobPerUserLimit`, shared with token-steering). For long batches use a self-resubmitting chain (`~/g/c/rpc.sh` pops one line of `~/g/c/chain_rst.txt`, runs it, then `sbatch`es itself while lines remain; compute nodes can submit). A laptop-side submitter loop is fragile: Claude Code's low-memory reaper reported it stopped, but the process survived the laptop's sleep and fired 10 submissions at 14:00 that collided with the chain. Kill leftovers with `ps -ef | grep submitter`.
  - **2026-10-10 — chains on `sharing`:** submit the successor early with `--dependency=afterany:$SLURM_JOB_ID` from a background retry loop (see `~/g/c/rpc.sh`), not at the end of the job: end-of-job `sbatch` fails whenever the account is at the 4-submitted / 2-running sharing cap.
  - **2026-10-11 — co-located jobs die together:** twice (S12 on Oct 9, S23 + S24 on Oct 11) our jobs on d1028 were SIGKILLed (exit 0:9) in the same second another of our jobs on that node finished. Likely an epilog that kills the user's processes. Spread jobs across nodes (`--exclude=` the nodes where we already run) and keep per-task rsync so finished pieces survive.
  - **2026-10-10 — d4072 (sharing H200) gave "CUDA unknown error" at init** for 8 jobs in a row (14:00–14:12). Use `--exclude=d4072` until it is fixed. MATH generation at batch 128 × 1024 new tokens OOMed on a 140 GB H200 (KV cache); batch 64 for MATH.
  - **2026-10-31 — accounts and lanes (measured by token-steering, verified with `sacctmgr`):** two Slurm associations, `r.mohammadi` (default, ~14% shares) and `cs5130.202630` (a course allocation, ~1% shares; its FairShare collapses under real use, and research on it is Aniket's call). **GPU caps are per user per QOS, so a second account adds no slots:** `gpu` 4 GPUs running (8 h max), `gpu-short` 2 (2 h), `sharing` 2 running (1 h hard wall), `multigpu` 8. Token-steering used 0 GPUs on Oct 31 (finished Oct 28). `gpu-interactive` starves when `gpu` is busy (17 h wait seen); don't batch there. `sharing` defaults to l40s (48 GB): pin `--gres=gpu:a100:1` / `h200` (one h200:8 node in sharing). Slurm places on CfgTRES − AllocTRES, not FreeMem. A silent exit 0:9 with no traceback is usually the OOM killer (`--mem` too low). Check for duplicate submissions with `squeue -h -u $USER -o %j | sort | uniq -d`.
  - `quota` doesn't work on the VAST mounts ("Operation not permitted"), so home quota is unknown. Keep big things (HF weights, uv cache, outputs) off `$HOME`.

## A.8 Privacy ("stealth") — keep the work hard to see or copy

**What other cluster users can see (audited 2026-10-05):**

| Surface | Visible to | Leaks |
|---|---|---|
| `squeue` / `scontrol show job` / `sacct` (`PrivateData = none`) | **all ~160+ active users** | job name, partition, GPU type, run time, **Command path, WorkDir, StdOut/StdErr paths**, comment |
| `ps` on a shared compute node | users with jobs on the same node | full command line (script name + every CLI arg, e.g. Hydra overrides) |
| `/home/ghosh.anik`, `/scratch/ghosh.anik` | owner only (700) | nothing |
| `/projects/Meridian` | group `Meridian` + `rc` (`other::---`) | everything inside, unless the subdir is locked |
| Batch script contents (`scontrol write batch_script`) | owner + Slurm admins (unverified) | — |
| RC admins | everything | unavoidable; not a concern |

**Rules (apply to every job):**
1. **Opaque job metadata.** The job name is the **run ID** (`--job-name=R005`; `a.sh` also renames itself to `$R` at start). Infra jobs (installs) use `j`. Logs go to `$W/l/%j.out`, workdir `$W/w`, and no `--comment`. Never put model, dataset, task, or idea names in job names, file paths, or log names; the run map in §B.3 translates IDs.
2. **No meaningful CLI args.** Put the Hydra overrides in a private config `$W/c/R###.yaml`. The command line then shows only `--config-name=R###`. This needs `hydra.searchpath` in the private config so it can find the repo's `conf/` groups (unverified; test during the smoke test). Fallback: `export` the overrides into an env var inside the batch script, since env vars aren't shown by `ps`.
3. **Lock files down.** Use `umask 077` in every batch script and in `~/.bashrc`. Create `$W` with `chmod 700` and `setfacl -b -k`, which removes the inherited `group:Meridian:rwx` default ACL so new files aren't group-readable either. To share with a mentor later, add `setfacl -m u:<user>:rX` on specific paths (ask Aniket first).
4. **Off-cluster:** keep the GitHub repo **private**. **W&B is OFFLINE since 2026-10-06** (Aniket: the free tier keeps filling up). `~/.config/wandb/settings` has `mode = offline`, and `a.sh` sets `WANDB_MODE=offline WANDB_DIR=$L`, so run logs land in each run's `final/wandb/`. Jobs submitted earlier log to `~/w/wandb/offline-run-*`. The layer-sweep metrics (`count_L*`) exist **only** in these logs: parse them with `wandb.sdk.internal.datastore`, or add a sweep eval to `a.sh`. Before 2026-10-06, runs went to the default **team entity `aniket-ghosh-northeastern-university`**, not the personal `aniket-ghosh`. Project: https://wandb.ai/aniket-ghosh-northeastern-university/ground-truth-probes. Aniket needs to confirm the project visibility is Private. Never push probes, activations, or the proposal to public HF or GitHub.
5. Accepted trade-off: the process name (`python src/miol/...py`) and GPU usage stay visible on the node. That reveals that someone runs the public paper's code, not what's being done with it.

**Batch script skeleton:**
```bash
#!/bin/bash
#SBATCH --job-name=j
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --time=04:00:00
#SBATCH --output=/projects/Meridian/ghosh.anik/l/%j.out
#SBATCH --error=/projects/Meridian/ghosh.anik/l/%j.out
umask 077
W=/projects/Meridian/ghosh.anik
cd $W/w
export HF_HOME=$W/h UV_CACHE_DIR=$W/e/cache
source $W/e/venv/bin/activate
python src/miol/<stage>.py --config-path=$W/c --config-name=R###
```

## A.9 Current layout and pipeline (2026-10-06 evening; supersedes the `~/c ~/w ~/e ~/l` layout above)

**Two projects on one account:**

| | Ours (ground-truth probes) | token-steering (other Claude session) |
|---|---|---|
| Home | `~/g/{w,c,l}` | `~/t/**` |
| Scratch | `/scratch/ghosh.anik/g/{o, env.tar.gz}` | node-local `/tmp/ghosh.anik-*` |
| Job names | `R###` runs, `G###` infra/tests | `T###` |
| Partitions | `gpu` (primary), `sharing` for tests | `gpu-short`, ≤1 `sharing` |
| Shared | HF cache `/scratch/ghosh.anik/h` | (reads the same cache) |

**Our files:**
```
~/g/w/          git checkout of upstream, branch aniket/spar (wp, ws too; Oct 12)
                (= f9600dc + manual sharding + count/countdown + GPU cache + ridge)
~/g/c/          run.sh (pipeline), mk.sh (config generator), install.sh (env build), t.sh (test),
                req.txt (pins), RUNx.yaml (extraction configs)
~/g/l/          slurm logs %j.out, hydra run dirs
/scratch/ghosh.anik/g/env.tar.gz   conda-pack'd env (python 3.12.4, torch 2.9.1+cu126, transformers 4.57.6,
                                   hub 0.36.2, datasets 5.0.1, sentencepiece, protobuf); built by install.sh
/scratch/ghosh.anik/g/o/<RUN>/     ridge.json, hidden_states/*/sample_*.json metadata, extraction stats
/scratch/ghosh.anik/g/o/R00{3,4,6,7,8,9,10}/   SGD replication results (eval.json, probes; moved from o/)
/scratch/ghosh.anik/g/o/R002_sgd/  R002 SGD probes from 2 runs (no eval; hidden states gone)
```

**Pipeline** (`sbatch -p gpu --gres=gpu:h200:1 -c 8 --mem=<size> -t 08:00:00 ~/g/c/run.sh RUN`). Everything is GPU-bound, so there's no idle stage.

**Size `--mem` to the data**, since /dev/shm counts against it:
- ~96 GB for count/countdown (301 samples)
- ~160 GB for 1000+300 gsm8k-like runs
- ~200 GB for 300+100 at 2048 tokens

`--mem=450G` sat PENDING for 1.5 h, because H200 nodes have 512 GB shared by 8 GPUs. After lowering it (`scontrol update JobId=X MinMemoryNode=204800`, in MB), R023 and R024 started within a minute.

Steps:
1. Unpack the env tarball to `/tmp/$USER-genv-$JOBID`, then `conda-unpack`. Set `PYTHONNOUSERSITE=1` (ignores the polluted `~/.local`) and `PYTHONPATH=~/g/w/src`. Since 2026-11-16, `scr.sh`, `pm.sh`, `kt.sh`, `rg.sh` and `slp.sh` first delete any `/tmp/$USER-genv-<id>` whose job is not running. A SIGKILL'd job (exit 0:9) skips its EXIT trap and leaves its env dir behind. The reaper runs only if `squeue -t R` lists the job's own ID, so a failed squeue can never delete a live env, and the line ends in `; true` so `set -e` can't trip on it. `/dev/shm/$USER-<RUN>` dirs are not reaped.
2. `extract_hidden_states.py --config-path ~/g/c --config-name RUNx` writes to `/dev/shm/ghosh.anik-RUN`.
3. `ridge_count_probe.py`:
   - fp64 Gram per layer + a block-projected concat (512/layer), lambda chosen by 5-fold sequence-clustered CV, refit on all train;
   - eval MAE (per example + per token) and R², next to fitted baselines (constant median/mean, median/mean length − position);
   - a prompt-end → total length probe (layers 0, 8, 16, 24, 32, last + concat);
   - **L0 = embedding-only canary.**
4. The EXIT trap rsyncs everything except safetensors to `/scratch/.../g/o/RUN`, then wipes `/dev/shm` and `/tmp`.

New config: `~/g/c/mk.sh RUN MODEL DATA NTRAIN NEVAL [MAX_NEW_TOKENS]`.

**Cleanup done 2026-10-06:** deleted `/scratch/ghosh.anik/{ddtest (492 MB dd test file), uvc, o/R002/hidden_states (30 GB abandoned partial), o/R001d, o/R005 (partials), o/R011 (empty)}`, `~/w2`, `~/h`. **Still to delete once the conda pipeline is verified:** `~/e` (8.3 GB venv, the main home-quota user), the old `~/c ~/w ~/l` (archive configs into `~/g/old`), and `/scratch/ghosh.anik/o/R001{b,c}` (smoke data, used by test t.sh).

---

