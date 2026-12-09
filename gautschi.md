# Gautschi: what we can run on

Gautschi is Purdue RCAC's cluster (login nodes `login0x.gautschi.rcac.purdue.edu`),
scheduled by Slurm with backfill and multifactor priority. Figures are from `sinfo`,
`sacctmgr`, `scontrol` and `squeue`, read on 2026-12-03. Items marked **checked** were
tested in this project; the rest are read from the scheduler or given by the owner.

## Accounts
- `ciampitti` (submit with `-A ciampitti`) and `agronomy` (the owner also has access).
  Both allow the QOS `normal`, `standby`, `burst` and `preemptible`.
- Each account carries `gres/hp_cpu=48`: the lab's 48 cores. **Checked:** this is not a
  hard stop. Normal jobs on both accounts added up to 91 cores at once and started.
  Treat 48 per account as the agreement with the lab, and ask RCAC if it matters.
- Both accounts have `billing=0` minutes. Partitions that bill for time refuse our jobs
  (see `ai` below).
- Leave about 10 cores idle for other people (the lab agreed 8 to 10).

## Scheduler
- Cores and memory are allocated per job, and jobs can share a node.
- Default memory is about 1.9 GB per core. **Checked:** asking for more memory raises the
  CPU count to match (`--mem=48G` became 25 CPUs and `--mem=64G` became 33), so ask for
  memory you need and expect the CPU count to follow.
- A short time limit helps backfill start a job sooner.
- **Checked: `sbatch --test-only` start estimates are not reliable here.** It said
  6 to 7 December for small jobs on 3 December, but an 8-CPU hold job started in about
  8 seconds and the three Phase 3 jobs (25 to 33 CPUs) started within a minute. Submit the
  job and look at `squeue` instead of trusting the estimate. `salloc` has no `--test-only`.

## Partitions
| Partition | Hardware | Time limit | Use for | Usable by us |
| --- | --- | --- | --- | --- |
| `cpu` | 336 nodes x 192 cores, about 386 GB each | 14 days | All CPU work | Yes |
| `highmem` | 6 nodes x 192 cores, about 1.5 TB each | 1 day | Jobs needing much memory per node | Yes (384 cores and 8 submitted jobs per user) |
| `smallgpu` | 6 nodes x 128 cores, 2 L40 GPUs each | 12 h | Small GPU jobs: FT-Transformer, TabNet, LSTM | Yes (see caps below) |
| `ai` | H100 (8 per node) | 4 days | Large GPU jobs | **No, checked** |
| `cocosys` | H200 (8 per node) | 14 days | Large GPU jobs | **No**: open to accounts `rcac` and `cocosys` only |
| `profiling` | 2 nodes x 192 cores | 1 day | Profiling | 192 cores, 1 submitted job per user; not used |

- `ai`: **checked**, both `ciampitti` and `agronomy` get `AssocGrpBillingMinutes`
  ("Job violates accounting/QOS policy") for `normal`, `burst` and `preemptible`
  (`standby` is invalid there). Only the account owner or RCAC can change this. So the
  only GPUs we can use are the L40s on `smallgpu`.
- `smallgpu`: capped at 256 cores and 4 GPUs per account, and 8 submitted jobs per user.
  Each deep job asks for 64 cores plus 1 L40, so 4 jobs run at once and the rest wait with
  reason `MaxCpuPerAccount`. Asking for fewer cores does not help, because the 4-GPU cap
  still applies.

## QOS on the `cpu` partition
| QOS | Limit | Notes |
| --- | --- | --- |
| `normal` (the default) | 14 days, up to 20,000 submitted jobs | **Checked:** starts quickly when cores are free. Use it for anything longer than 4 hours or hard to resume. |
| `standby` | 4 hours | Runs on idle nodes. **Checked:** the deep CPU timing tests started at once under it. A job is cut at 4 hours, so scripts must be resumable. |
| `burst`, `preemptible` | | Meant for GPU partitions. The `ai` check above refused both. Not tested on `cpu`. |

## Current load (2026-12-03, about 21:30)
- `smallgpu` normal: 256 cores running (4 `deep` jobs, the full account cap), 4 more `deep`
  jobs waiting on `MaxCpuPerAccount`.
- `cpu`: 91 cores in `normal` (the Phase 3 jobs `test_bag`, `test_xgb`, `test_mlp`, the last
  on `agronomy`) and 66 in `standby` (three `deep_cpu` timing tests).
- FairShare for the user is 0.38; the account has 48 shares.
- Outage reservation `Dec11Outage`: 11 to 18 December 2026. Jobs that would still be
  running on 11 December 16:00 will not start before it or will be stopped.

## Which queue to use
| Job | Send to |
| --- | --- |
| Short and parallel (under 4 h, many independent pieces) | `cpu`, `standby`. Avoids the `normal` allowance. |
| Longer than 4 h, or hard to resume | `cpu`, `normal`, and keep the idle reserve in mind. |
| Needs a lot of memory | `highmem`, not more cores on `cpu`. |
| FT-Transformer, TabNet, LSTM-weather | `smallgpu` (L40, 12 h). Do not use `ai`. |

Make long runs resumable (the tuning scripts accept `--resume`; a seed file that exists is
skipped) so a cut standby job can be resubmitted.

## Before submitting
1. `sinfo -s`, `squeue -u $USER` and `squeue -A ciampitti` (and `-A agronomy`).
2. Keep about 10 cores idle across the two accounts.
3. Do not use `salloc` or a hold job unless a series of short interactive steps needs it.
   A hold job keeps the cores allocated even when idle, so plain `sbatch` is better.
4. Check `quota -s`: home is 25 GB. Finished folders live on `/depot` (`move_to_depot.sh`).
