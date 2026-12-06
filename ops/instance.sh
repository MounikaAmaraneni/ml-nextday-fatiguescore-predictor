#!/usr/bin/env bash
set -euo pipefail
export AWS_PROFILE=${AWS_PROFILE:-fatigue-demo} AWS_REGION=ap-southeast-2 AWS_PAGER=""
group=sg-09b6fa0f4c1e1de4b
cidr=$(curl -4fsS https://checkip.amazonaws.com)/32
for port in 22; do
  if ! message=$(aws ec2 authorize-security-group-ingress --group-id "$group" --protocol tcp --port "$port" --cidr "$cidr" 2>&1); then
    [[ "$message" == *InvalidPermission.Duplicate* ]] || { echo "$message" >&2; exit 1; }
  fi
done
id=$(aws ec2 describe-instances --filters 'Name=tag:Name,Values=fatigue-release-demo' 'Name=instance-state-name,Values=pending,running,stopped' --query 'Reservations[].Instances[].InstanceId | [0]' --output text)
if [[ "$id" == None ]]; then
  ami=$(aws ssm get-parameter --name /aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-x86_64 --query Parameter.Value --output text)
  id=$(aws ec2 run-instances --image-id "$ami" --instance-initiated-shutdown-behavior terminate --instance-type c7i-flex.large --key-name fatigue-demo-ec2 --subnet-id subnet-000999523f15c62ed --security-group-ids "$group" --iam-instance-profile Name=fatigue-demo-ecr-pull --metadata-options HttpTokens=required,HttpPutResponseHopLimit=1 --block-device-mappings 'DeviceName=/dev/xvda,Ebs={VolumeSize=24,VolumeType=gp3,DeleteOnTermination=true}' --tag-specifications 'ResourceType=instance,Tags=[{Key=Name,Value=fatigue-release-demo}]' --query 'Instances[0].InstanceId' --output text)
elif [[ $(aws ec2 describe-instances --instance-ids "$id" --query 'Reservations[0].Instances[0].State.Name' --output text) == stopped ]]; then
  aws ec2 start-instances --instance-ids "$id" >/dev/null
fi
aws ec2 wait instance-running --instance-ids "$id"
host=$(aws ec2 describe-instances --instance-ids "$id" --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)
ssh_opts=(-o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=5 -i "$HOME/.ssh/fatigue-demo-ec2")
for i in {1..36}; do
  if ssh "${ssh_opts[@]}" "ec2-user@$host" true 2>/dev/null; then break; fi
  sleep 5
done
aws ec2 modify-instance-attribute --instance-id "$id" --instance-initiated-shutdown-behavior Value=terminate
ssh "${ssh_opts[@]}" "ec2-user@$host" 'if ! sudo shutdown --show >/dev/null 2>&1; then sudo shutdown -P +25 "Demo budget cutoff"; fi'
ssh "${ssh_opts[@]}" "ec2-user@$host" 'set -eo pipefail; if ! command -v k3s >/dev/null; then curl -sfL https://get.k3s.io | sudo sh -s - server --disable traefik --disable servicelb; fi; for i in {1..30}; do test -n "$(sudo k3s kubectl get nodes -o name)" && break; sleep 2; done; sudo k3s kubectl wait node --all --for=condition=Ready --timeout=120s'
echo "$id $host"
