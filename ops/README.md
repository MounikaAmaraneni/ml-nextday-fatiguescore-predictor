# Fatigue demo release

Run the commands from the repository root with Docker Desktop running. An operator signs in to AWS using the project profile. Prediction clients have no AWS credentials. The single-node Sydney demo uses three separate deployments and one MongoDB PVC. Access Streamlit through an SSH tunnel. The history page is appropriate for a private team demo.

## Train a developer candidate

After testing the proposed code, publish its Git tag and submit a bounded job. The research pipeline compares the available regressors. The managed demo profile retunes XGBoost, the team's selected model. Both use the same input schema and baseline split. The clock limit is 1,200 seconds. The normal scheduled instance is CPU only.

```sh
export AWS_PROFILE=fatigue-demo AWS_REGION=ap-southeast-2 AWS_PAGER=""
export RELEASE_TAG=$(git rev-parse --short HEAD)
bash ops/prepare.sh
python3 ops/training_job.py --release "$RELEASE_TAG" --setup-role
python3 ops/training_job.py --release "$RELEASE_TAG"
```

## Review and restore a release

Generate a candidate manifest from a completed job. For later releases, supply the previous manifest to check the held-out RMSE. Review the metrics, feature schema, and changes to training or evaluation code in the team's Git pull request. Any authorized teammate can review. Only an operator with AWS deployment access can apply the selected manifest. The first release uses the project's initial model review.

```sh
python3 ops/candidate.py "$JOB_NAME" "$RELEASE_TAG" > candidate.json
# Later releases also pass --previous ops/releases/approved.json.
export DEMO_EMAIL=your-verified-sandbox-address
bash ops/setup-demo.sh ops/releases/approved.json
bash ops/open-demo.sh
```

Restoring an earlier reviewed manifest uses the same setup command. It pins the application image digests, S3 object version, and model checksum. Preserve the referenced S3 versions and ECR digests for rollback. Mongo data resides on the EC2 disk. Terminating the instance deletes its disk.

## Live checks

`ops/test-live.sh` checks the deployed run ID, gets a prediction, rejects missing authorization and missing consent, saves one rating, verifies it in MongoDB and removes the synthetic record. The app exposes private rating tickets valid for two days. The SES demo sends instructions to a verified mailbox only. The email contains a private code and a link to the locally forwarded Streamlit app.

The EC2 host checks for queued reminders every five minutes and checks training eligibility daily while running. At least 25 newly rated, consented predictions trigger an S3 dataset snapshot and a CPU training request. The snapshot contains features and actual ratings. The team reviews every candidate before deployment. A separate representative real-user evaluation set will be needed to measure accuracy on real users.

## Restore after cleanup

The operator keeps the approved model bundle, a saved Docker archive, the release manifest and checksums together on the Mac. After AWS storage cleanup, set `DEMO_EMAIL` and run `bash ops/restore-demo.sh /path/to/backup`. The script restores the pinned model bytes, republishes the images, recreates one demo node, and exercises prediction and feedback. S3 assigns a new object version on restoration. The node has a 25-minute termination deadline. The temporary stores also have expiry policies. For the private demo, `ops/open-demo.sh` prints the address and maintains the tunnel.
