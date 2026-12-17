#!/usr/bin/env bash
# Run a plan locally: Redis in a container, one agent process per VM of the
# plan (each with its own work dir, as if on separate hosts), the coordinator,
# and a file:// directory standing in for S3. No AWS access needed.
#
#   scripts/local-test.sh [PLAN [RUN OPTIONS...]]   (default: examples/hello5.json)
#
# RUN OPTIONS go to `eposs-coordinator run` (e.g. --seed 5). Each agent gets
# the vCPU count of its VM type in the plan (vm_types.<type>.vcpus, default 2).
#
# Needs: podman or docker, and the runner installed in .venv
# (python3 -m venv .venv && .venv/bin/pip install -e 'runner[dev]').
# Environment: DOCKER (default: podman if available, else docker),
# KEEP=1 to keep the temporary directory, OUT=DIR to keep the run logs in
# DIR/<run_id>/. CAMPAIGN=FILE runs `eposs-coordinator campaign FILE` instead
# (set "manage_vms": false in it; its plans must use PLAN's VMs).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PLAN="${1:-$ROOT/examples/hello5.json}"
shift || true
DOCKER="${DOCKER:-$(command -v podman >/dev/null && echo podman || echo docker)}"
VENV="$ROOT/.venv/bin"
PORT=16379
TMP="$(mktemp -d -t eposs-local-XXXXXX)"
REDIS_NAME="eposs-local-redis-$$"
PIDS=()

cleanup() {
  for p in "${PIDS[@]}"; do kill "$p" 2>/dev/null || true; done
  wait 2>/dev/null || true
  "$DOCKER" rm -f "$REDIS_NAME" >/dev/null 2>&1 || true
  if [[ "${KEEP:-0}" == 1 ]]; then echo "kept $TMP"; else rm -rf "$TMP"; fi
}
trap cleanup EXIT

echo "== building the task images"
for dir in "$ROOT"/tasks/*/; do
  [[ -f "$dir/Dockerfile" ]] || continue
  name="$(basename "$dir")"
  "$DOCKER" build -q -t "localhost/eposs-poc/$name:latest" "$dir" >/dev/null
  echo "   $name"
done

echo "== starting Redis on 127.0.0.1:$PORT"
"$DOCKER" run -d --rm --name "$REDIS_NAME" -p "127.0.0.1:$PORT:6379" \
  public.ecr.aws/docker/library/redis:7-alpine >/dev/null
export EPOSS_REDIS_URL="redis://127.0.0.1:$PORT/0"
for _ in $(seq 50); do
  "$DOCKER" exec "$REDIS_NAME" redis-cli ping >/dev/null 2>&1 && break; sleep 0.2
done

# SELinux hosts need relabeled bind mounts.
LABEL=""; command -v getenforce >/dev/null && [[ "$(getenforce)" == Enforcing ]] && LABEL=z

echo "== starting agents"
mapfile -t VMS < <("$VENV/python" -c 'import json,sys
p = json.load(open(sys.argv[1]))
for v in p["vms"]: print(v["id"], v["type"], p["vm_types"][v["type"]].get("vcpus", 2))' "$PLAN")
for line in "${VMS[@]}"; do
  read -r vm type vcpus <<<"$line"
  mkdir -p "$TMP/work/$vm"
  EPOSS_VM_ID="$vm" EPOSS_VM_TYPE="$type" EPOSS_WORK_DIR="$TMP/work/$vm" \
  EPOSS_DOCKER="$DOCKER" EPOSS_MOUNT_LABEL="$LABEL" EPOSS_VCPUS="$vcpus" \
    "$VENV/eposs-agent" >"$TMP/agent-$vm.log" 2>&1 &
  PIDS+=($!)
  echo "   $vm ($type, $vcpus vCPUs), log $TMP/agent-$vm.log"
done

echo "== running the plan"
set +e
export EPOSS_STORAGE_URI="file://$TMP/storage/" EPOSS_IMAGE_PREFIX="localhost/eposs-poc/"
  if [[ -n "${CAMPAIGN:-}" ]]; then  # agents from PLAN; the campaign's plans must use its VMs
    "$VENV/eposs-coordinator" campaign "$CAMPAIGN"
  else
    "$VENV/eposs-coordinator" run "$PLAN" --agent-timeout 30 --out "${OUT:-$TMP/out}" "$@"
  fi
rc=$?
set -e
echo "== storage after the run (intermediate objects = uploads):"
(cd "$TMP/storage" && find . -type f | sort | sed 's/^/   /')
exit $rc
