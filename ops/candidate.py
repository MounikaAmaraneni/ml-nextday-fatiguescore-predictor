"""Generate a release manifest from a completed SageMaker job and immutable image digests."""

import argparse
import hashlib
import json
from pathlib import Path
import tarfile
import tempfile
from urllib.parse import urlparse

from training_job import aws, REGION

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("job")
p.add_argument("image_tag")
p.add_argument(
    "--previous", type=Path, help="Compare against a reviewed release on the same baseline"
)
args = p.parse_args()
job = aws("sagemaker", "describe-training-job", "--training-job-name", args.job)
if job["TrainingJobStatus"] != "Completed":
    raise SystemExit("Training must complete before release")
uri = urlparse(job["ModelArtifacts"]["S3ModelArtifacts"])
bucket, key = uri.netloc, uri.path.lstrip("/")
version = aws("s3api", "head-object", "--bucket", bucket, "--key", key)["VersionId"]
with tempfile.TemporaryDirectory() as tmp:
    artifact = Path(tmp) / "model.tar.gz"
    aws(
        "s3api",
        "get-object",
        "--bucket",
        bucket,
        "--key",
        key,
        "--version-id",
        version,
        str(artifact),
    )
    checksum = hashlib.sha256(artifact.read_bytes()).hexdigest()
    with tarfile.open(artifact) as bundle:
        files = {m.name.removeprefix("./"): m for m in bundle if m.isfile()}
        for name in ("model.pkl", "preprocessor.pkl", "metrics.json"):
            if name not in files or not files[name].size:
                raise SystemExit("Missing artifact " + name)
        metrics = json.load(bundle.extractfile(files["metrics.json"]))
account = aws("sts", "get-caller-identity")["Account"]
manifest = dict(
    run=args.job,
    image_tag=args.image_tag,
    bucket=bucket,
    key=key,
    version=version,
    sha256=checksum,
    input_columns=metrics["input_columns"],
    test_metrics=metrics.get("test_metrics"),
)
manifest["baseline"] = next(
    ch["DataSource"]["S3DataSource"]["S3Uri"]
    for ch in job["InputDataConfig"]
    if ch["ChannelName"] == "baseline"
)
manifest["training_image"] = job["AlgorithmSpecification"]["TrainingImage"]
if args.previous:
    previous = json.loads(args.previous.read_text())
    if previous["baseline"] != manifest["baseline"]:
        raise SystemExit("The evaluation dataset changed. Re-evaluate both models on one holdout.")
    if manifest["test_metrics"]["rmse"] > previous["test_metrics"]["rmse"]:
        raise SystemExit("Candidate RMSE regressed on the common baseline")
for component in ("backend", "frontend"):
    repo = "fatigue-" + component
    digest = aws(
        "ecr",
        "describe-images",
        "--repository-name",
        repo,
        "--image-ids",
        "imageTag=" + args.image_tag,
    )["imageDetails"][0]["imageDigest"]
    manifest[component] = f"{account}.dkr.ecr.{REGION}.amazonaws.com/{repo}@{digest}"
print(json.dumps(manifest, indent=2))
