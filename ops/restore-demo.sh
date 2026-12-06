#!/usr/bin/env bash
# Rehydrate an archived demo after the temporary AWS storage has expired.
set -euo pipefail
cd "$(dirname "$0")/.."
dir=${1:?Supply the local backup directory}
export AWS_PROFILE=${AWS_PROFILE:-fatigue-demo} AWS_REGION=ap-southeast-2 AWS_PAGER=""
export DEMO_EMAIL=${DEMO_EMAIL:?Set the verified SES mailbox}
account=$(aws sts get-caller-identity --query Account --output text)
bucket=fatigue-demo-$account-$AWS_REGION
registry="$account.dkr.ecr.$AWS_REGION.amazonaws.com"
tag=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["image_tag"])' "$dir/approved.json")
key=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["key"])' "$dir/approved.json")
(cd "$dir" && shasum -a 256 -c SHA256SUMS)
docker load -i "$dir/images.tar.gz"
aws ecr get-login-password | docker login --username AWS --password-stdin "$registry"
for component in backend frontend; do
  repo=fatigue-$component
  aws ecr describe-repositories --repository-names "$repo" >/dev/null 2>&1 || aws ecr create-repository --repository-name "$repo" >/dev/null
  docker push "$registry/$repo:$tag"
done
docker push "$registry/fatigue-backend:$tag-training"
aws s3api head-bucket --bucket "$bucket" 2>/dev/null || aws s3api create-bucket --bucket "$bucket" --create-bucket-configuration LocationConstraint=$AWS_REGION >/dev/null
aws s3api put-public-access-block --bucket "$bucket" --public-access-block-configuration BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true
aws s3api put-bucket-versioning --bucket "$bucket" --versioning-configuration Status=Enabled
csv=data/raw/bedtime_screentime_sleep_debt.csv
hash=$(shasum -a 256 "$csv" | cut -d' ' -f1)
aws s3 cp "$csv" "s3://$bucket/datasets/$hash/data.csv" --only-show-errors
aws s3api put-bucket-lifecycle-configuration --bucket "$bucket" --lifecycle-configuration '{"Rules":[{"ID":"temporary-demo","Status":"Enabled","Filter":{"Prefix":""},"Expiration":{"Days":1},"NoncurrentVersionExpiration":{"NoncurrentDays":1}},{"ID":"empty-markers","Status":"Enabled","Filter":{"Prefix":""},"Expiration":{"ExpiredObjectDeleteMarker":true}}]}'
for repo in fatigue-backend fatigue-frontend; do
  aws ecr put-lifecycle-policy --repository-name "$repo" --lifecycle-policy-text '{"rules":[{"rulePriority":1,"description":"Expire demo images","selection":{"tagStatus":"any","countType":"sinceImagePushed","countUnit":"days","countNumber":1},"action":{"type":"expire"}}]}' >/dev/null
done
version=$(aws s3api put-object --bucket "$bucket" --key "$key" --body "$dir/model.tar.gz" --query VersionId --output text)
tmp=$(mktemp)
trap 'rm -f "$tmp"' EXIT
python3 - "$dir/approved.json" "$version" "$registry" "$tag" >"$tmp" <<'PY'
import json,subprocess,sys
path,version,registry,tag=sys.argv[1:]
release=json.load(open(path))
for name in ('frontend','backend'):
    repo='fatigue-'+name
    digest=subprocess.check_output(['aws','ecr','describe-images','--repository-name',repo,'--image-ids','imageTag='+tag,'--query','imageDetails[0].imageDigest','--output','text'],text=True).strip()
    release[name]=f'{registry}/{repo}@{digest}'
release['version']=version
print(json.dumps(release))
PY
bash ops/setup-demo.sh "$tmp"
