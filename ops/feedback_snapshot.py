"""Run on the K3s node. Snapshot eligible labels and request at most one CPU job per dataset."""

import csv
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from training_job import aws

minimum = int(os.getenv("MIN_NEW_LABELS", "25"))
state = Path("/var/lib/fatigue-feedback")
state.mkdir(exist_ok=True)
export = """from pymongo import MongoClient
import json,os
client=MongoClient(os.environ['MONGODB_URI'])
cursor=client.RestPred.predictions.find({'training_consent':True,'actual_rating':{'$gte':1,'$lte':10}}, {'features':1,'actual_rating':1}).sort('_id',1)
for row in cursor:
    print(json.dumps([row['_id'],row['features'],row['actual_rating']]))
"""
result = subprocess.check_output(
    [
        "/usr/local/bin/k3s",
        "kubectl",
        "-n",
        "fatigue-demo",
        "exec",
        "deployment/backend",
        "--",
        "python",
        "-c",
        export,
    ],
    text=True,
)
rows = [json.loads(line) for line in result.splitlines()]
previous = state / "submitted.json"
seen = set(json.loads(previous.read_text())) if previous.exists() else set()
if len({r[0] for r in rows} - seen) < minimum:
    print(f"Waiting for {minimum} new consented ratings")
    sys.exit(0)
in_flight = aws(
    "sagemaker",
    "list-training-jobs",
    "--status-equals",
    "InProgress",
    "--name-contains",
    "fatigue-",
)["TrainingJobSummaries"]
if in_flight:
    print("A fatigue training run is in progress; the next check will retry")
    sys.exit(0)
fields = sorted(rows[0][1])
output = io.StringIO()
writer = csv.DictWriter(output, fieldnames=[*fields, "next_day_fatigue_score"])
writer.writeheader()
for _, features, rating in rows:
    if sorted(features) != fields:
        raise ValueError("Feedback contains multiple feature schemas")
    writer.writerow(dict(features, next_day_fatigue_score=rating))
data = output.getvalue().encode()
digest = hashlib.sha256(data).hexdigest()
bucket = os.environ["MODEL_BUCKET"]
key = f"feedback/{digest}/labels.csv"
with tempfile.NamedTemporaryFile() as f:
    f.write(data)
    f.flush()
    upload = subprocess.run(
        [
            "aws",
            "s3api",
            "put-object",
            "--bucket",
            bucket,
            "--key",
            key,
            "--body",
            f.name,
            "--if-none-match",
            "*",
        ],
        capture_output=True,
        text=True,
    )
    if upload.returncode and "PreconditionFailed" not in upload.stderr:
        raise RuntimeError(upload.stderr.strip())
release = os.environ["TRAINING_RELEASE"]
subprocess.run(
    [
        sys.executable,
        str(Path(__file__).with_name("training_job.py")),
        "--release",
        release,
        "--instance",
        "ml.m5.large",
        "--feedback",
        f"s3://{bucket}/feedback/{digest}/",
    ],
    check=True,
)
tmp = previous.with_suffix(".tmp")
tmp.write_text(json.dumps([r[0] for r in rows]))
tmp.replace(previous)
