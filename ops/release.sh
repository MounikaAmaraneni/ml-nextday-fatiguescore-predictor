#!/usr/bin/env bash
# Deploy an approved JSON manifest. Reapplying an older manifest rolls back.
set -euo pipefail
cd "$(dirname "$0")/.."
manifest=${1:?Supply the release manifest}
read_field() { python3 -c 'import sys,json; print(json.load(open(sys.argv[1]))[sys.argv[2]])' "$manifest" "$1"; }
run=$(read_field run)
[[ "$run" =~ ^[a-zA-Z0-9_-]+$ ]]
export AWS_PROFILE=${AWS_PROFILE:-fatigue-demo} AWS_REGION=ap-southeast-2 AWS_PAGER=""
bucket=$(read_field bucket)
key=$(read_field key)
version=$(read_field version)
sha=$(read_field sha256)
backend=$(read_field backend)
frontend=$(read_field frontend)
role=fatigue-demo-ecr-pull
aws iam put-role-policy --role-name "$role" --policy-name fatigue-release-read --policy-document "{\"Version\":\"2012-10-17\",\"Statement\":[{\"Effect\":\"Allow\",\"Action\":\"s3:GetObjectVersion\",\"Resource\":\"arn:aws:s3:::$bucket/runs/*\"}]}"
host=$(aws ec2 describe-instances --filters Name=tag:Name,Values=fatigue-release-demo Name=instance-state-name,Values=running --query 'Reservations[].Instances[].PublicIpAddress | [0]' --output text)
remote=(ssh -o BatchMode=yes -i "$HOME/.ssh/fatigue-demo-ec2" "ec2-user@$host")
[[ "$key" =~ ^runs/[A-Za-z0-9_./-]+$ && "$version" =~ ^[A-Za-z0-9_.-]+$ && "$bucket" =~ ^[a-z0-9.-]+$ && "$sha" =~ ^[a-f0-9]{64}$ ]]
"${remote[@]}" bash -s -- "$run" "$bucket" "$key" "$version" "$sha" <<'NODE'
set -euo pipefail
run=$1
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
aws s3api get-object --region ap-southeast-2 --bucket "$2" --key "$3" --version-id "$4" "$tmp/model.tgz" >/dev/null
echo "$5  $tmp/model.tgz" | sha256sum -c -
tar -xzf "$tmp/model.tgz" -C "$tmp" --no-same-owner
dir="/opt/fatigue-demo/$run"
sudo mkdir -p "$dir"
for file in model.pkl preprocessor.pkl metrics.json; do
  test -s "$tmp/$file"
  if sudo test -e "$dir/$file"; then sudo cmp "$tmp/$file" "$dir/$file"; else sudo install -m 644 "$tmp/$file" "$dir/$file"; fi
done
sudo k3s kubectl create namespace fatigue-demo --dry-run=client -o yaml | sudo k3s kubectl apply -f -
sudo tee /usr/local/bin/fatigue-pull-auth >/dev/null <<'AUTH'
#!/bin/bash
set -euo pipefail
registry=004729942424.dkr.ecr.ap-southeast-2.amazonaws.com
token=$(aws ecr get-authorization-token --region ap-southeast-2 --query 'authorizationData[0].authorizationToken' --output text)
printf '{"auths":{"%s":{"auth":"%s"}}}' "$registry" "$token" | /usr/local/bin/k3s kubectl -n fatigue-demo create secret generic ecr-pull --type=kubernetes.io/dockerconfigjson --from-file=.dockerconfigjson=/dev/stdin --dry-run=client -o yaml | /usr/local/bin/k3s kubectl apply --server-side -f -
AUTH
sudo chmod 700 /usr/local/bin/fatigue-pull-auth
sudo /usr/local/bin/fatigue-pull-auth
printf '[Service]\nType=oneshot\nExecStart=/usr/local/bin/fatigue-pull-auth\n' | sudo tee /etc/systemd/system/fatigue-pull-auth.service >/dev/null
printf '[Timer]\nOnBootSec=2min\nOnUnitActiveSec=6h\n[Install]\nWantedBy=timers.target\n' | sudo tee /etc/systemd/system/fatigue-pull-auth.timer >/dev/null
sudo systemctl daemon-reload
sudo systemctl enable --now fatigue-pull-auth.timer
NODE
python3 ops/workloads.py "$backend" "$frontend" "$run" | "${remote[@]}" 'sudo k3s kubectl -n fatigue-demo apply -f -'
"${remote[@]}" 'set -e; for app in mongo backend frontend; do sudo k3s kubectl -n fatigue-demo rollout status deployment/$app --timeout=6m; done'
