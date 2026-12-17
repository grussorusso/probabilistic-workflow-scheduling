#!/usr/bin/env bash
# Build a task image and push it to its ECR repository.
#
#   scripts/push-image.sh tasks/testtask [NAME] [TAG]
#
# NAME defaults to the directory name (an ECR repository created by
# Terraform: see ecr_repositories), TAG to "latest".
# Environment: DOCKER (default: podman if available, else docker).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TF_DIR="$ROOT/infra/terraform"
DIR="${1:?usage: $0 DIR [NAME] [TAG]}"
NAME="${2:-$(basename "$DIR")}"
TAG="${3:-latest}"
DOCKER="${DOCKER:-$(command -v podman >/dev/null && echo podman || echo docker)}"

PREFIX="$(terraform -chdir="$TF_DIR" output -raw image_prefix)"
REGION="$(terraform -chdir="$TF_DIR" output -raw region)"
REGISTRY="${PREFIX%%/*}"
IMAGE="$PREFIX$NAME:$TAG"

aws ecr get-login-password --region "$REGION" | "$DOCKER" login -u AWS --password-stdin "$REGISTRY"
# Workers are x86_64.
"$DOCKER" build --platform linux/amd64 -t "$IMAGE" "$DIR"
"$DOCKER" push "$IMAGE"
echo "pushed $IMAGE"
