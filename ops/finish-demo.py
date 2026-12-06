"""Remove the expiring demo resources after verifying the local release archive."""
import argparse
import hashlib
import json
from pathlib import Path

from training_job import aws

p=argparse.ArgumentParser(description=__doc__)
p.add_argument("archive",type=Path)
p.add_argument("--instance-id",required=True)
args=p.parse_args()
root=args.archive
release=json.loads((root/"approved.json").read_text())
for line in (root/"SHA256SUMS").read_text().splitlines():
    digest,name=line.split()
    with (root/name).open("rb") as stream:
        if hashlib.file_digest(stream,"sha256").hexdigest()!=digest:
            raise SystemExit(f"Backup verification failed for {name}")
bucket=release["bucket"]
account=aws("sts","get-caller-identity")["Account"]
if bucket!=f"fatigue-demo-{account}-ap-southeast-2":
    raise SystemExit("Unexpected bucket")
reservations = aws("ec2", "describe-instances", "--instance-ids", args.instance_id)["Reservations"]
instances = [instance for reservation in reservations for instance in reservation["Instances"]]
if any({"Key": "Name", "Value": "fatigue-release-demo"} not in instance["Tags"] for instance in instances):
    raise SystemExit("Unexpected instance tag")
if aws("sagemaker","list-training-jobs","--name-contains","fatigue-","--status-equals","InProgress")["TrainingJobSummaries"]:
    raise SystemExit("Training still running")
if instances:
    aws("ec2","terminate-instances","--instance-ids",args.instance_id)
# Delete only objects from the isolated demo bucket. Keep any new feedback
# or unexpected content until its owner has reviewed its retention.
current=aws("s3api","list-object-versions","--bucket",bucket)
versions=current.get("Versions",[])+current.get("DeleteMarkers",[])
unexpected=[v["Key"] for v in versions if not v["Key"].startswith(("datasets/","runs/"))]
if unexpected:
    raise SystemExit("Bucket contains feedback or other data. Review before deleting.")
for v in versions:
    aws("s3api","delete-object","--bucket",bucket,"--key",v["Key"],"--version-id",v["VersionId"])
aws("s3api","delete-bucket","--bucket",bucket)
for repo in ("fatigue-backend","fatigue-frontend"):
    aws("ecr","delete-repository","--repository-name",repo,"--force")
if instances:
    aws("ec2","wait","instance-terminated","--instance-ids",args.instance_id)
