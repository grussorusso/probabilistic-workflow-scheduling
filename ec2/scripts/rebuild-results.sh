#!/usr/bin/env bash
# Rebuild every result of the proof of concept from the raw run logs, then
# compare it with the committed results.
#
#   scripts/rebuild-results.sh [RUNS_DIR] [BUILD_DIR]
#
# RUNS_DIR   raw run logs, one directory per run (default: runs/)
# BUILD_DIR  where the rebuilt files go (default: build/rebuild/); it mirrors
#            the repository layout (profiling/, plans/, analysis/out/) and
#            gets a symlink runs -> RUNS_DIR
#
# Python: $PY, else the scheduler repo's env/bin/python. The scheduler repo
# is $EPOSS_SCHEDULER_REPO; else the parent directory, when this repository is
# the scheduler repo's ec2/ subdirectory; else ../probabilistic-workflow-scheduling.
#
# Chain: calibration (synthtask runs) -> Epigenomics plans and CyberShake
# deadline sweep and plans -> their campaign analyses; machine-learning
# pipeline profile -> deadline sweep -> plans -> campaign analysis; figures.
# The comparison then checks the rebuilt files against the repository's and
# every run's plan.json against the rebuilt plan of the same name.
#
# Fits (calibration, profiles) go to BUILD_DIR/fitted/ and are checked
# against the committed ones within a relative 1e-9 (least squares differ
# in the last bits across numpy builds). The planning and analysis steps
# then read the committed fits, copied to BUILD_DIR/profiling/: the plans
# EPOSS finds are not continuous in the profile, so a last-bit difference
# can change them, and the point is to rebuild the plans that ran.
#
# campaign.py and replay.py (re)write replay.json in the run directories:
# replay.json is derived, not raw.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
RUNS=$(cd "${1:-$ROOT/runs}" && pwd)
BUILD=${2:-$ROOT/build/rebuild}
if [ -z "${EPOSS_SCHEDULER_REPO:-}" ]; then
  if [ -d "$ROOT/../scheduler" ]; then EPOSS_SCHEDULER_REPO=$ROOT/..   # ROOT is the scheduler repo's ec2/
  else EPOSS_SCHEDULER_REPO=$ROOT/../probabilistic-workflow-scheduling; fi
fi
export EPOSS_SCHEDULER_REPO=$(cd "$EPOSS_SCHEDULER_REPO" && pwd)
PY=${PY:-$EPOSS_SCHEDULER_REPO/env/bin/python}

mkdir -p "$BUILD"/{fitted/profiling,profiling,plans,analysis/out}
ln -sfn "$RUNS" "$BUILD/runs"
cd "$BUILD"    # the commands below use the repository's relative paths
step() { printf '\n== %s\n' "$*"; }
A="$ROOT/analysis" P="$ROOT/planning" F="$ROOT/profiling"
SWEEP=180,210,240,255,270,285,300,330,360,420
fitted() {  # path: check the refit against the committed file, then use the latter
  "$PY" "$A/compare_results.py" fitted "$ROOT" "$1" --ignore-key id
  cp "$ROOT/$1" "$1"
}

step "calibration (Track A, synthtask)"
"$PY" "$F/fit_calibration.py" runs/calib-*T085[38]*Z-* -o fitted/profiling/calibration.json
fitted profiling/calibration.json

step "Track A plans"
for alg in EPOSS MOHEFT HEFT GreedyCost ICPCP; do
  "$PY" "$P/track_a.py" --calibration profiling/calibration.json --algorithm $alg \
      --deadline 660 -o plans/A-$alg-d660.json
done

step "CyberShake (Track A calibration): deadline sweep, plans"
CS="--workflow cybershake --calibration profiling/calibration.json --scale 0.25 --mc-rel-error 0.005"
"$PY" "$P/track_a.py" $CS --sweep 240,270,300,330,360,390,420,480 -o analysis/out/cybershake-sweep
for alg in EPOSS MOHEFT HEFT GreedyCost ICPCP; do
  "$PY" "$P/track_a.py" $CS --algorithm $alg --deadline 360 --name cybershake-$alg-d360 \
      -o plans/CS-$alg-d360.json
done

step "Epigenomics and CyberShake: campaign analyses"
"$PY" "$A/campaign.py" runs/trackA-pilot-* runs/trackA-{EPOSS,MOHEFT,HEFT}-s* \
    runs/icpcp-pilot-trackA-* runs/icpcp-trackA-s* runs/icpcp-rerun-trackA-* \
    runs/balance-trackA-* runs/extend-trackA-* \
    --calibration profiling/calibration.json \
    --simulated plans/A-GreedyCost-d660.json -o analysis/out/trackA
"$PY" "$A/campaign.py" runs/cybershake-pilot-* runs/cybershake-{EPOSS,MOHEFT,HEFT}-s* \
    runs/icpcp-pilot-cybershake-* runs/icpcp-cybershake-s* runs/balance-cybershake-* runs/extend-cybershake-* \
    --calibration profiling/calibration.json \
    --simulated plans/CS-GreedyCost-d360.json -o analysis/out/cybershake

track_b() {  # key profile-id profiling-runs-glob profile deadline [extra campaign runs] [fit options]
  local key=$1 id=$2 glob=$3 prof=$4 d=$5 extra=${6:-} fitopts=${7:-} pre=${1/track/}
  step "Track ${pre}: profile $id"
  "$PY" "$F/fit_track_b.py" $glob --id "$id" $fitopts -o "fitted/$prof"
  fitted "$prof"
  step "Track ${pre}: deadline sweep"
  "$PY" "$P/track_b.py" --profile "$prof" --calibration profiling/calibration.json \
      --sweep $SWEEP -o "analysis/out/$key-sweep"
  step "Track ${pre}: plans at d = $d s"
  for alg in EPOSS MOHEFT HEFT GreedyCost; do
    "$PY" "$P/track_b.py" --profile "$prof" --calibration profiling/calibration.json \
        --algorithm $alg --deadline "$d" $([ "$key" = trackB ] || echo --name "$key-$alg-d$d") \
        -o "plans/$pre-$alg-d$d.json"
  done
  step "Track ${pre}: campaign analyses"
  "$PY" "$A/campaign.py" runs/$key-pilot-* runs/$key-{EPOSS,MOHEFT,HEFT}-s* $extra \
      --calibration profiling/calibration.json --profile "$prof" \
      --simulated "plans/$pre-GreedyCost-d$d.json" -o "analysis/out/$key"
}

# Machine-learning pipeline: two-phase trial model (fit_track_b.py --tpe-startup 10).
track_b trackB5 trackB-3t 'runs/profileB3-F*' profiling/profile_b3t.json 270 \
    'runs/trackB5-ICPCP-s*' '--tpe-startup 10'
"$PY" "$P/track_b.py" --profile profiling/profile_b3t.json --calibration profiling/calibration.json \
    --algorithm ICPCP --deadline 270 --name trackB5-ICPCP-d270 -o plans/B5-ICPCP-d270.json
"$PY" "$A/track_b_components.py" runs/trackB5-*-s* \
    --profile profiling/profile_b3t.json --calibration profiling/calibration.json \
    -o analysis/out/trackB5/components.json

# Further analyses of this repository, if present.
[ -f "$ROOT/scripts/rebuild-internal.sh" ] && . "$ROOT/scripts/rebuild-internal.sh"

step "figures"
"$PY" "$A/figures.py" analysis/out -o analysis/out/figures
"$PY" "$A/workflow_figure.py" runs/trackB5-*-s* -o analysis/out/figures
"$PY" "$A/track_b_task_table.py" runs/profileB3-F* -o analysis/out/figures

step "comparison with the repository"
"$PY" "$A/compare_results.py" "$BUILD" "$ROOT" --skip fitted --skip profiling
