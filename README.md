# Efficient Probabilistic Workflow Scheduling for IaaS Clouds

This repository contains code and data used for the experiments presented
in the following manuscript:

	G. Russo Russo, R. Marotta, F. Cordari, F. Quaglia, V. Cardellini,
	P. Di Sanzo, "Efficient Probabilistic Workflow Scheduling for IaaS Clouds", 2026 (under review)

It holds the implementation of EPOSS and of the baseline algorithms, their
simulation-based evaluation and, in `ec2/`, the validation of EPOSS on
Amazon EC2.

## Repository layout

```
sched_experiments.py    single runs and the experiments of the manuscript
frontier_experiment.py  cost/makespan frontiers built by the schedulers
scheduler/              scheduling algorithms, workflow model, simulation, prediction
scheduler_evaluation/   workflow definitions; the EC2 infrastructure (poc.py)
data/                   VM types and prices (machines.csv; machines_poc.csv for EC2)
ec2/                    validation on Amazon EC2: infrastructure, runtime, plans,
                        raw run logs and analyses (see ec2/README.md)
```

## Requirements

Python 3 (the EC2 validation used Python 3.14). A virtual environment is
recommended:

```sh
python3 -m venv env
env/bin/pip install -r requirements.txt
```

## Running

A single execution of any scheduling algorithm can be launched as follows:

```sh
python sched_experiments.py --job <JOB> \
       --algorithm <ALG> \
       --deadline <DEADLINE_SECONDS> \
       --max_vmtypes <N>
```

Supported jobs are: `epigenomics`, `sipht`, `cybershake`, `montage`, `ligo`.

Available algorithms (the value of `--algorithm`):

 - **`EPOSS`** (our novel algorithm)
 - **`P-EPOSS`** (parallel version of EPOSS)
 - `Random`
 - `HEFT`
 - `MOHEFT`
 - `CloudMOHEFT`
 - `ICPCP` (IC-PCP)
 - `GreedyCost`
 - `Genetic`
 - `Dyna`

To see all the available options:

```sh
python sched_experiments.py -h
```

To run the full comparison of algorithms presented in the manuscript (it takes
several hours):

```sh
python sched_experiments.py --experiment a
```

The results are saved in `resultsMainComparison.csv`.

## Validation on Amazon EC2

`ec2/` runs the plans computed by EPOSS and by the baselines (MOHEFT, HEFT,
IC-PCP, GreedyCost) on EC2 instances, and compares the observed makespans,
deadline hit ratios and costs with the predicted ones. It includes the raw
logs of every run, so all its results can be rebuilt without AWS (in about
4 minutes):

```sh
env/bin/pip install -r ec2/requirements.txt
ec2/scripts/rebuild-results.sh
```

See `ec2/README.md` for the results, the format of the logs, and how to run
the experiments again on AWS.
