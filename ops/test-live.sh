#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export AWS_PROFILE=${AWS_PROFILE:-fatigue-demo} AWS_REGION=ap-southeast-2
run=${1:?Supply expected run ID}
[[ "$run" =~ ^[a-zA-Z0-9_-]+$ ]]
host=$(aws ec2 describe-instances --filters Name=tag:Name,Values=fatigue-release-demo Name=instance-state-name,Values=running --query 'Reservations[].Instances[].PublicIpAddress | [0]' --output text)
remote=(ssh -i "$HOME/.ssh/fatigue-demo-ec2" "ec2-user@$host")
result=$("${remote[@]}" "sudo k3s kubectl -n fatigue-demo exec -i deployment/frontend -- python - $run" <ops/smoke.py)
read -r pid score <<<"$result"
[[ "$pid" =~ ^[0-9a-f]{32}$ ]]
"${remote[@]}" "sudo k3s kubectl -n fatigue-demo exec deployment/mongo -- mongosh --quiet --eval 'const col=db.getSiblingDB(\"RestPred\").predictions; const row=col.findOne({_id:\"$pid\"}); if(!row.training_consent || row.actual_rating!==5) quit(1); if(col.deleteOne({_id:\"$pid\"}).deletedCount!==1) quit(2)'"
echo "Live score: $score. Verified consent, private feedback, model version and operator-only training."
