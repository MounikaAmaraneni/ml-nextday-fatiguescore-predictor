#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export AWS_PROFILE=${AWS_PROFILE:-fatigue-demo} AWS_REGION=ap-southeast-2 AWS_PAGER=""
release=${1:?Supply tested ECR tag}
address=${DEMO_EMAIL:?Set the verified SES test email}
[[ "$address" =~ ^[A-Za-z0-9._+-]+@[A-Za-z0-9.-]+$ && "$release" =~ ^[a-zA-Z0-9_.-]+$ ]]
account=$(aws sts get-caller-identity --query Account --output text)
bucket=fatigue-demo-$account-$AWS_REGION
role=fatigue-demo-ecr-pull
policy=$(python3 - "$account" "$AWS_REGION" "$bucket" "$address" <<'PY'
import json,sys
account,region,bucket,address=sys.argv[1:]
def allow(actions,resource,**extra):
    return dict(Effect="Allow",Action=actions,Resource=resource,**extra)
rules=[allow("s3:PutObject",f"arn:aws:s3:::{bucket}/feedback/*"),
       allow("ecr:DescribeImages",f"arn:aws:ecr:{region}:{account}:repository/fatigue-backend"),
       allow("sagemaker:ListTrainingJobs","*"),
       allow("sagemaker:CreateTrainingJob",f"arn:aws:sagemaker:{region}:{account}:training-job/fatigue-*",
             Condition={"ForAllValues:StringEquals":{"sagemaker:InstanceTypes":["ml.m5.large"]}}),
       allow("iam:PassRole",f"arn:aws:iam::{account}:role/fatigue-demo-sagemaker",
             Condition={"StringEquals":{"iam:PassedToService":"sagemaker.amazonaws.com"}}),
       allow("ses:SendEmail",f"arn:aws:ses:{region}:{account}:identity/{address}",
             Condition={"ForAllValues:StringEquals":{"ses:Recipients":[address]}})]
print(json.dumps(dict(Version="2012-10-17",Statement=rules)))
PY
)
aws iam put-role-policy --role-name "$role" --policy-name fatigue-demo-workers --policy-document "$policy"
host=$(aws ec2 describe-instances --filters Name=tag:Name,Values=fatigue-release-demo Name=instance-state-name,Values=running --query 'Reservations[].Instances[].PublicIpAddress | [0]' --output text)
ssh=(ssh -i "$HOME/.ssh/fatigue-demo-ec2" "ec2-user@$host")
"${ssh[@]}" 'sudo mkdir -p /opt/fatigue-ops/ops /opt/fatigue-ops/data/raw'
COPYFILE_DISABLE=1 tar -cf - ops/{mail_worker,training_job,feedback_snapshot}.py data/raw/bedtime_screentime_sleep_debt.csv | "${ssh[@]}" 'sudo tar -xf - -C /opt/fatigue-ops'
"${ssh[@]}" bash -s -- "$address" "$bucket" "$release" <<'NODE'
set -euo pipefail
for worker in mail_worker feedback_snapshot; do
  if [[ $worker == mail_worker ]]; then interval=5min; else interval=24h; fi
  sudo tee "/etc/systemd/system/fatigue-$worker.service" >/dev/null <<UNIT
[Service]
Type=oneshot
Environment=AWS_REGION=ap-southeast-2 AWS_DEFAULT_REGION=ap-southeast-2 AWS_PAGER= MODEL_BUCKET=$2 TRAINING_RELEASE=$3 DEMO_EMAIL=$1 FEEDBACK_BASE_URL=http://localhost:18501
ExecStart=/usr/bin/python3 /opt/fatigue-ops/ops/$worker.py
UNIT
  printf '[Timer]\nOnBootSec=5min\nOnUnitActiveSec=%s\n[Install]\nWantedBy=timers.target\n' "$interval" | sudo tee "/etc/systemd/system/fatigue-$worker.timer" >/dev/null
done
sudo systemctl daemon-reload
sudo systemctl enable --now fatigue-{mail_worker,feedback_snapshot}.timer
NODE
