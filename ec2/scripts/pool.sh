#!/usr/bin/env bash
# Manage the EPOSS PoC instances created by infra/terraform, by tag.
#
#   scripts/pool.sh status
#   scripts/pool.sh start [SELECTOR...]     start workers (default: all) and wait until running
#   scripts/pool.sh stop  [SELECTOR...]     stop workers (default: all) and wait until stopped
#   scripts/pool.sh coordinator start|stop
#   scripts/pool.sh stop-all                stop workers and coordinator
#   scripts/pool.sh wait-provisioned        after the first apply: wait until all workers
#                                           have finished provisioning and stopped themselves
#
# SELECTOR is a VM id (e.g. c5.large-1) or an instance type (e.g. c6a.xlarge).
#
# Environment: EPOSS_PROJECT (default eposs-poc), AWS_REGION (default: the
# region in the Terraform outputs, else the AWS CLI default).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TF_DIR="$SCRIPT_DIR/../infra/terraform"
PROJECT="${EPOSS_PROJECT:-eposs-poc}"

if [[ -z "${AWS_REGION:-}" ]]; then
  AWS_REGION="$(terraform -chdir="$TF_DIR" output -raw region 2>/dev/null || true)"
  # Before the first apply there are no outputs: fall back to the CLI default.
  [[ "$AWS_REGION" =~ ^[a-z]{2}(-[a-z]+)+-[0-9]+$ ]] || AWS_REGION="$(aws configure get region)"
fi
export AWS_REGION

ec2() { aws ec2 --region "$AWS_REGION" "$@"; }

# Instance ids of non-terminated instances with the given Role, filtered by selectors.
ids_for() {
  local role="$1"; shift
  local filters=("Name=tag:Project,Values=$PROJECT" "Name=tag:Role,Values=$role"
                 "Name=instance-state-name,Values=pending,running,stopping,stopped")
  if [[ $# -eq 0 ]]; then
    ec2 describe-instances --filters "${filters[@]}" \
      --query 'Reservations[].Instances[].InstanceId' --output text
    return
  fi
  local sel out=""
  for sel in "$@"; do
    local key="tag:VmId"
    [[ "$sel" != *-[0-9]* ]] && key="instance-type"
    out+=" $(ec2 describe-instances --filters "${filters[@]}" "Name=$key,Values=$sel" \
      --query 'Reservations[].Instances[].InstanceId' --output text)"
  done
  echo $out
}

status() {
  ec2 describe-instances \
    --filters "Name=tag:Project,Values=$PROJECT" \
              "Name=instance-state-name,Values=pending,running,stopping,stopped" \
    --query 'Reservations[].Instances[].[Tags[?Key==`Role`]|[0].Value, Tags[?Key==`VmId`]|[0].Value, InstanceType, State.Name, PrivateIpAddress, PublicIpAddress, InstanceId]' \
    --output text | sort | column -t
}

start_ids() {
  [[ $# -eq 0 ]] && { echo "No matching instances." >&2; return 1; }
  ec2 start-instances --instance-ids "$@" --output text >/dev/null
  echo "Starting $# instance(s)..."
  ec2 wait instance-running --instance-ids "$@"
  echo "Running."
}

stop_ids() {
  [[ $# -eq 0 ]] && { echo "No matching instances." >&2; return 1; }
  ec2 stop-instances --instance-ids "$@" --output text >/dev/null
  echo "Stopping $# instance(s)..."
  ec2 wait instance-stopped --instance-ids "$@"
  echo "Stopped."
}

cmd="${1:-status}"; shift || true
case "$cmd" in
  status) status ;;
  start)  start_ids $(ids_for worker "$@") ;;
  stop)   stop_ids  $(ids_for worker "$@") ;;
  coordinator)
    case "${1:-}" in
      start) start_ids $(ids_for coordinator) ;;
      stop)  stop_ids  $(ids_for coordinator) ;;
      *) echo "usage: $0 coordinator start|stop" >&2; exit 2 ;;
    esac ;;
  stop-all) stop_ids $(ids_for worker) $(ids_for coordinator) ;;
  wait-provisioned)
    ids=$(ids_for worker)
    echo "Waiting for $(wc -w <<<"$ids") worker(s) to provision and stop themselves (a few minutes)..."
    # The AWS waiter gives up after 10 minutes; first boots are usually faster.
    ec2 wait instance-stopped --instance-ids $ids
    echo "All workers provisioned and stopped."
    status ;;
  -h|--help|help) sed -n '2,14p' "$0" ;;
  *) echo "Unknown command: $cmd (see $0 --help)" >&2; exit 2 ;;
esac
