# EPOSS on Amazon EC2

This directory holds everything behind the EC2 validation of EPOSS: the
infrastructure code, the runtime that enforces the plans, the planners and
the analyses, the plans and the raw logs of every run. The schedulers
(EPOSS and the baselines MOHEFT, HEFT, IC-PCP, GreedyCost) are those of this
repository (`../scheduler/`); `../scheduler_evaluation/poc.py` and
`../data/machines_poc.csv` describe the EC2 infrastructure to them.

```
README.md            this file
requirements.txt     Python packages for planning and analysis
infra/terraform/     AWS infrastructure (VPC, S3, ECR, IAM, instances)
runner/              coordinator and worker agents (plan enforcement)
tasks/               task images: synthtask (Epigenomics, CyberShake), mltask (ML pipeline)
profiling/           calibration and profiling plans, fits, fitted files
planning/            planners (track_a.py: Epigenomics, CyberShake; track_b.py: ML pipeline)
plans/               the plans that ran
campaigns/           campaign definitions (plans, seeds, blocks)
analysis/            analyses; analysis/out/ holds the results
runs/                raw logs, one directory per run
scripts/             AWS operations; rebuild-results.sh rebuilds every result from runs/
examples/            a hand-written 5-task plan, for local tests (scripts/local-test.sh)
```

## Rebuild the results (no AWS needed)

From the root of this repository:

```sh
python3.14 -m venv env
env/bin/pip install -r ec2/requirements.txt
ec2/scripts/rebuild-results.sh       # about 4 minutes
```

The scripts find the scheduler in the parent directory and use its
`env/bin/python`; set `EPOSS_SCHEDULER_REPO` and `PY` to use others.

The script refits the calibration and the ML-pipeline profile from the raw
logs and checks them against the committed fits. It then recomputes the
deadline sweeps and the plans, and checks every run's plan against the
rebuilt one. Finally it recomputes all campaign analyses and figures and
compares every file with the committed one. Output goes to
`ec2/build/rebuild/`. The script ends with one line per check, and it
exits non-zero if anything differs.

Least-squares fits differ in their last bits across numpy builds. The
fits are therefore checked within a relative 1e-9, and the planning steps
use the committed fits. EPOSS's plan can change with a last-bit change of
its inputs.

## Results

The internal names `trackA` (Epigenomics) and `trackB5` (machine-learning
pipeline) appear in directory, plan and run names.

| Workflow | Directory | Summary |
|---|---|---|
| Epigenomics, synthetic CPU load, d = 660 s | `analysis/out/trackA/` | `report.md` |
| CyberShake, synthetic CPU load, d = 360 s | `analysis/out/cybershake/` | `report.md` |
| Machine-learning pipeline on HIGGS, d = 270 s | `analysis/out/trackB5/` | `report.md` |
| Figures and the summary table for the paper | `analysis/out/figures/` | `summary.md` |

Each directory has `results.json` (every number in the report),
`task_rows.json` (one row per task execution) and figures; the pipeline's
also has `components.json` (makespans predicted given the drawn trial
counts). The deadline sweeps are in `analysis/out/cybershake-sweep/` and
`trackB5-sweep/`. The pipeline's profile is `profiling/profile_b3t.json`,
fitted from the profiling runs `runs/profileB3-F*` (their measurement
plans are `plans/profileB2-f{0,1}.json`).

## Raw logs

Each run is a directory in `runs/`:

- `plan.json`: the plan as executed. It records the schedule, the
  planner's parameters and its predictions.
- `events.jsonl`: every coordinator and agent event, with wall-clock
  timestamps. It also has the parameters drawn for the run and each task's
  own timings, as printed by the task.
- `summary.json`: for each task, the VM, inputs and outputs, and the read,
  exec and write durations. Durations are measured with
  `CLOCK_MONOTONIC_RAW`, which NTP slewing does not affect. For each VM, the
  instance, clock sync state, lease and billed time. For the run, makespan,
  deadline hit and cost.

Run names give the campaign: Epigenomics (`trackA-*`) and CyberShake
(`cybershake-*`) were run in several campaigns (with pilots; then IC-PCP,
`icpcp-*`; HEFT to 25 runs, `balance-*`; five more seeds for every
algorithm, `extend-*`), which together make the 30 runs per algorithm. The
machine-learning pipeline was run in one campaign (`trackB5-*`).
`icpcp-trackA-s10024` hit the run time limit and is excluded from the
analysis (listed in `report.md`); `icpcp-rerun-trackA-s10024` repeats it
with a longer limit. 
The AWS account number is replaced by `ACCOUNT_ID` in the bucket
name and the image registry host. The run logs are otherwise unchanged.

## Running the experiments again (AWS)

The experiments used on-demand instances in eu-central-1. They need
Terraform, the AWS CLI, podman or docker, and an account with the default
quotas. In `ec2/`:

```sh
cp infra/terraform/terraform.tfvars.example infra/terraform/terraform.tfvars  # edit
terraform -chdir=infra/terraform init && terraform -chdir=infra/terraform apply
scripts/pool.sh wait-provisioned    # workers provision and stop themselves
scripts/deploy-code.sh              # publish the runner to the bucket
scripts/push-image.sh tasks/synthtask && scripts/push-image.sh tasks/mltask
aws s3 cp higgs-2m.parquet s3://<bucket>/datasets/higgs-2m.parquet
scripts/coordinator.sh campaign campaigns/<name>.json    # one per campaign
aws s3 sync s3://<bucket>/runs/ runs/
# then empty the bucket and run terraform destroy
```

Calibration runs one plan per instance type
(`scripts/coordinator.sh run-plan plans/calib-<type>.json --start-vms --stop-vms`)
and profiling is a campaign (`campaigns/profileB3.json`); the fits are `profiling/fit_calibration.py`
and `profiling/fit_track_b.py`, the planners `planning/track_a.py` and
`planning/track_b.py` (the commands are in `scripts/rebuild-results.sh`).

The pipeline's dataset is not included. It is a 2M-row stratified subsample
of UCI HIGGS (CC BY 4.0), made by `tasks/mltask/prepare_dataset.py`; its
SHA-256 is in `planning/track_b_workflow.py`. Timing results on new
instances will differ from these runs. The hit-ratio comparisons, made
with plans computed from new profiles, are the reproducible claim.
