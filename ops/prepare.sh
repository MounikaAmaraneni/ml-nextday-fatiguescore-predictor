#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export AWS_PROFILE="${AWS_PROFILE:-fatigue-demo}" AWS_REGION=ap-southeast-2 AWS_PAGER=""
account=$(aws sts get-caller-identity --query Account --output text)
bucket="fatigue-demo-$account-$AWS_REGION"
registry="$account.dkr.ecr.$AWS_REGION.amazonaws.com"
if ! aws s3api head-bucket --bucket "$bucket" 2>/dev/null; then
  aws s3api create-bucket --bucket "$bucket" --create-bucket-configuration "LocationConstraint=$AWS_REGION"
fi
aws s3api put-bucket-versioning --bucket "$bucket" --versioning-configuration Status=Enabled
aws s3api put-public-access-block --bucket "$bucket" --public-access-block-configuration BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true
csv=data/raw/bedtime_screentime_sleep_debt.csv
hash=$(shasum -a 256 "$csv" | cut -d' ' -f1)
if ! aws s3api head-object --bucket "$bucket" --key "datasets/$hash/data.csv" >/dev/null 2>&1; then
  aws s3api put-object --bucket "$bucket" --key "datasets/$hash/data.csv" --body "$csv" --if-none-match '*' >/dev/null
fi
aws ecr get-login-password | docker login --username AWS --password-stdin "$registry"
for component in backend frontend; do
  repo="fatigue-$component"
  if ! aws ecr describe-repositories --repository-names "$repo" >/dev/null 2>&1; then
    aws ecr create-repository --repository-name "$repo" >/dev/null
  fi
  file=Dockerfile
  if [[ "$component" == frontend ]]; then file=frontend/Dockerfile; fi
  docker build --platform linux/amd64 --provenance=false -f "$file" -t "$registry/$repo:${RELEASE_TAG:?Set RELEASE_TAG}" .
  docker push "$registry/$repo:$RELEASE_TAG"
done

# SageMaker mounts its own input/output directories. Use the service's default
# training UID for that job while keeping the serving containers unprivileged.
printf 'FROM %s/fatigue-backend:%s\nUSER root\n' "$registry" "$RELEASE_TAG" |
  docker build --platform linux/amd64 --provenance=false -t "$registry/fatigue-backend:$RELEASE_TAG-training" -
docker push "$registry/fatigue-backend:$RELEASE_TAG-training"
