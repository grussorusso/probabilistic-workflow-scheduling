#!/usr/bin/env bash
# Build the runner wheel and publish it to s3://<bucket>/code/.
# Instances install it at the next agent start (worker boot, or
# `systemctl restart eposs-agent`) and at every `eposs-coordinator` call.
#
#   scripts/deploy-code.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TF_DIR="$ROOT/infra/terraform"
CODE_URI="$(terraform -chdir="$TF_DIR" output -raw code_uri)"
REGION="$(terraform -chdir="$TF_DIR" output -raw region)"
PY="$ROOT/.venv/bin/python"; [[ -x "$PY" ]] || PY=python3

rev="$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo nogit)"
git -C "$ROOT" diff --quiet HEAD -- runner 2>/dev/null || rev="$rev-dirty"
build_id="$(date -u +%Y%m%dT%H%M%SZ)-$rev"

tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT
"$PY" -m pip wheel --quiet --no-deps -w "$tmp" "$ROOT/runner"
whl="$(cd "$tmp" && ls *.whl)"
aws s3 cp --quiet --region "$REGION" "$tmp/$whl" "${CODE_URI}$build_id/$whl"
printf '%s' "$build_id/$whl" | aws s3 cp --quiet --region "$REGION" - "${CODE_URI}LATEST"
echo "published $build_id/$whl"
