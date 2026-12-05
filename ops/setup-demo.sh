#!/usr/bin/env bash
# Restore an approved release from the bucket and its two ECR digests.
set -euo pipefail
cd "$(dirname "$0")/.."
manifest=${1:?Supply an approved release manifest}
export DEMO_EMAIL=${DEMO_EMAIL:?Supply the verified demo address}
tag=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["image_tag"])' "$manifest")
bash ops/instance.sh
bash ops/release.sh "$manifest"
bash ops/workers.sh "$tag"
bash ops/test-live.sh "$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["run"])' "$manifest")"
