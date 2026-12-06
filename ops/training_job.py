"""Submit or inspect one bounded SageMaker job using the operator's AWS CLI identity."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

REGION = "ap-southeast-2"


def aws(*args):
    env = dict(os.environ, AWS_REGION=REGION, AWS_PAGER="")
    result = subprocess.check_output(["aws", *args, "--output", "json"], env=env)
    return json.loads(result) if result.strip() else None


def setup_role(account, bucket):
    role = "fatigue-demo-sagemaker"
    trust = {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Effect": "Allow",
                "Principal": {"Service": "sagemaker.amazonaws.com"},
                "Action": "sts:AssumeRole",
                "Condition": {"StringEquals": {"aws:SourceAccount": account}},
            }
        ],
    }
    roles = aws("iam", "list-roles", "--query", "Roles[].RoleName")
    if role not in roles:
        aws(
            "iam",
            "create-role",
            "--role-name",
            role,
            "--assume-role-policy-document",
            json.dumps(trust),
        )
    bucket_arn = f"arn:aws:s3:::{bucket}"
    permissions = [
        (["s3:ListBucket", "s3:GetBucketLocation"], bucket_arn),
        (["s3:GetObject"], [bucket_arn + "/datasets/*", bucket_arn + "/feedback/*"]),
        (["s3:PutObject"], bucket_arn + "/runs/*"),
        (["ecr:GetAuthorizationToken"], "*"),
        (
            ["ecr:BatchGetImage", "ecr:GetDownloadUrlForLayer", "ecr:BatchCheckLayerAvailability"],
            f"arn:aws:ecr:{REGION}:{account}:repository/fatigue-backend",
        ),
        (
            [
                "logs:CreateLogStream",
                "logs:CreateLogGroup",
                "logs:PutLogEvents",
                "logs:DescribeLogStreams",
            ],
            f"arn:aws:logs:{REGION}:{account}:log-group:/aws/sagemaker/TrainingJobs*",
        ),
    ]
    policy = {
        "Version": "2012-10-17",
        "Statement": [
            {"Effect": "Allow", "Action": actions, "Resource": resource}
            for actions, resource in permissions
        ],
    }
    aws(
        "iam",
        "put-role-policy",
        "--role-name",
        role,
        "--policy-name",
        "training-io",
        "--policy-document",
        json.dumps(policy),
    )
    return f"arn:aws:iam::{account}:role/{role}"


def channel(name, uri):
    return {
        "ChannelName": name,
        "DataSource": {
            "S3DataSource": {
                "S3DataType": "S3Prefix",
                "S3Uri": uri,
                "S3DataDistributionType": "FullyReplicated",
            }
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", required=True)
    parser.add_argument("--feedback", help="S3 prefix containing labels.csv")
    parser.add_argument("--instance", default="ml.m5.large")
    parser.add_argument("--setup-role", action="store_true")
    args = parser.parse_args()
    account = aws("sts", "get-caller-identity")["Account"]
    bucket = f"fatigue-demo-{account}-{REGION}"
    role = f"arn:aws:iam::{account}:role/fatigue-demo-sagemaker"
    if args.setup_role:
        print(setup_role(account, bucket))
        return
    digest = aws(
        "ecr",
        "describe-images",
        "--repository-name",
        "fatigue-backend",
        "--image-ids",
        f"imageTag={args.release}-training",
    )["imageDetails"][0]["imageDigest"]
    csv = Path(__file__).resolve().parents[1] / "data/raw/bedtime_screentime_sleep_debt.csv"
    dataset = hashlib.sha256(csv.read_bytes()).hexdigest()
    channels = [channel("baseline", f"s3://{bucket}/datasets/{dataset}/")]
    if args.feedback:
        channels.append(channel("feedback", args.feedback))
    run = (
        "fatigue-"
        + hashlib.sha256(
            (digest + dataset + str(args.feedback) + args.instance).encode()
        ).hexdigest()[:24]
    )
    job = {
        "TrainingJobName": run,
        "RoleArn": role,
        "AlgorithmSpecification": {
            "TrainingImage": f"{account}.dkr.ecr.{REGION}.amazonaws.com/fatigue-backend@{digest}",
            "TrainingInputMode": "File",
            "ContainerEntrypoint": ["python", "-m", "src.pipeline.managed_training"],
        },
        "InputDataConfig": channels,
        "OutputDataConfig": {"S3OutputPath": f"s3://{bucket}/runs/"},
        "ResourceConfig": {"InstanceType": args.instance, "InstanceCount": 1, "VolumeSizeInGB": 20},
        "StoppingCondition": {"MaxRuntimeInSeconds": 1200},
        "Environment": {
            "FATIGUE_TRAINING_PROFILE": "xgboost",
            "LOKY_MAX_CPU_COUNT": "2",
            "OMP_NUM_THREADS": "1",
        },
    }
    existing = aws("sagemaker", "list-training-jobs", "--name-contains", run)[
        "TrainingJobSummaries"
    ]
    if not any(j["TrainingJobName"] == run for j in existing):
        aws("sagemaker", "create-training-job", "--cli-input-json", json.dumps(job))
    print(run)


if __name__ == "__main__":
    main()
