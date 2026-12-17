#!/usr/bin/env bash
# Run `eposs-coordinator` on the coordinator instance, through SSM Run
# Command (no SSH needed), and print its output.
#
#   scripts/coordinator.sh agents
#   scripts/coordinator.sh vms status
#   scripts/coordinator.sh run-plan PLAN.json [run options...]
#       uploads the local plan to s3://<bucket>/plans/<sha256>.json, then
#       `eposs-coordinator run` on it (e.g. --start-vms --stop-vms)
#   scripts/coordinator.sh fetch RUN_ID [DIR]
#       download runs/RUN_ID/ (default DIR: ./runs)
#   scripts/coordinator.sh campaign CAMPAIGN.json
#       uploads the campaign's plans (local paths in "plans") and the campaign
#       with their S3 URIs, then starts `eposs-coordinator campaign` on the
#       coordinator as a transient systemd unit (eposs-campaign-<name>): it
#       keeps running after this script returns
#   scripts/coordinator.sh campaign-status NAME
#       print the campaign's progress log and the unit's state
#   scripts/coordinator.sh <any other eposs-coordinator arguments>
#
# The coordinator instance must be running (scripts/pool.sh coordinator start).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TF_DIR="$ROOT/infra/terraform"
REGION="$(terraform -chdir="$TF_DIR" output -raw region)"
BUCKET="$(terraform -chdir="$TF_DIR" output -raw bucket)"
COORD="$(terraform -chdir="$TF_DIR" output -json coordinator | jq -r .id)"

cmd="${1:?usage: see $0}"; shift
case "$cmd" in
  run-plan)
    plan="${1:?plan file}"; shift
    sha="$(sha256sum "$plan" | cut -c1-16)"
    aws s3 cp --quiet --region "$REGION" "$plan" "s3://$BUCKET/plans/$sha.json"
    set -- run "s3://$BUCKET/plans/$sha.json" "$@" ;;
  campaign)
    file="${1:?campaign file}"; name="$(jq -r .name "$file")"
    resolved="$(jq -c . "$file")"
    for k in $(jq -r '.plans | keys[]' "$file"); do
      plan="$(jq -r --arg k "$k" '.plans[$k]' "$file")"
      sha="$(sha256sum "$plan" | cut -c1-16)"
      aws s3 cp --quiet --region "$REGION" "$plan" "s3://$BUCKET/plans/$sha.json"
      resolved="$(jq -c --arg k "$k" --arg u "s3://$BUCKET/plans/$sha.json" '.plans[$k] = $u' <<<"$resolved")"
    done
    uri="s3://$BUCKET/campaigns/$name/campaign.json"
    aws s3 cp --quiet --region "$REGION" - "$uri" <<<"$resolved"
    remote="systemd-run --unit eposs-campaign-$name --collect /usr/local/bin/eposs-coordinator campaign $uri 2>&1" ;;
  campaign-status)
    name="${1:?campaign name}"
    aws s3 cp --quiet --region "$REGION" "s3://$BUCKET/campaigns/$name/progress.jsonl" - || true
    remote="systemctl is-active eposs-campaign-$name 2>&1; journalctl -u eposs-campaign-$name --no-pager -n 5 -o cat 2>&1" ;;
  fetch)
    run="${1:?run id}"; dest="${2:-runs}"
    aws s3 cp --quiet --recursive --region "$REGION" "s3://$BUCKET/runs/$run/" "$dest/$run/"
    echo "$dest/$run/"; exit 0 ;;
  *) set -- "$cmd" "$@" ;;
esac

# Quote the arguments for the remote shell.
[[ -n "${remote:-}" ]] || remote="/usr/local/bin/eposs-coordinator$(printf ' %q' "$@") 2>&1"
params="$(jq -cn --arg c "$remote" '{commands: [$c], executionTimeout: ["7200"]}')"
id="$(aws ssm send-command --region "$REGION" --instance-ids "$COORD" \
  --document-name AWS-RunShellScript --parameters "$params" \
  --query Command.CommandId --output text)"

while :; do
  sleep 3
  status="$(aws ssm get-command-invocation --region "$REGION" --command-id "$id" \
    --instance-id "$COORD" --query Status --output text 2>/dev/null || echo Pending)"
  case "$status" in Pending|InProgress|Delayed) continue ;; esac
  break
done
aws ssm get-command-invocation --region "$REGION" --command-id "$id" --instance-id "$COORD" \
  --query StandardOutputContent --output text
[[ "$status" == Success ]] || { echo "($status)" >&2; exit 1; }
