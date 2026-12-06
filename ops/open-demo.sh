#!/usr/bin/env bash
set -euo pipefail
export AWS_PROFILE=${AWS_PROFILE:-fatigue-demo} AWS_REGION=ap-southeast-2
host=$(aws ec2 describe-instances --filters Name=tag:Name,Values=fatigue-release-demo Name=instance-state-name,Values=running --query 'Reservations[].Instances[].PublicIpAddress | [0]' --output text)
echo 'Open http://localhost:18501 while this terminal is running.'
exec ssh -o ExitOnForwardFailure=yes -i "$HOME/.ssh/fatigue-demo-ec2" -L 127.0.0.1:18501:127.0.0.1:18501 "ec2-user@$host" 'sudo k3s kubectl -n fatigue-demo port-forward service/frontend 18501:8501'
