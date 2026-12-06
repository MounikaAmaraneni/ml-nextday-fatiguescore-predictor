"""Send one opted-in reminder from the demo host using its SES role."""

import hashlib
import json
import os
import secrets
import subprocess
import sys

prefix = [
    "/usr/local/bin/k3s",
    "kubectl",
    "-n",
    "fatigue-demo",
    "exec",
    "-i",
    "deployment/backend",
    "--",
    "python",
    "-c",
]
db = """from pymongo import MongoClient
from datetime import datetime,timezone
import os,json,sys
c=MongoClient(os.environ['MONGODB_URI']).RestPred.predictions
args=json.load(sys.stdin)
"""


def query(code, args):
    return subprocess.check_output(prefix + [db + code], input=json.dumps(args), text=True).strip()


address = os.environ["DEMO_EMAIL"]
token = secrets.token_urlsafe(24)
digest = hashlib.sha256(token.encode()).hexdigest()
pid = query(
    """row=c.find_one_and_update({'reminder':'queued','feedback_until':{'$gt':datetime.now(timezone.utc)}},{'$set':{'email_hash':args,'reminder':'sending'}})
print(row['_id'] if row else '')""",
    digest,
)
if not pid:
    sys.exit(0)
link = os.environ["FEEDBACK_BASE_URL"].rstrip("/") + "/?feedback_id=" + pid
message = f"""Tomorrow morning, rate how fatigued you actually felt on waking. Choose one number from 1 (fully alert) to 10 (exhausted). Open {link} and enter your private code {token}. The code expires two days after your prediction. Only submit if you consent to retraining. For this private demo, open the link on the Mac with the demo tunnel running."""
content = {
    "Simple": {
        "Subject": {"Data": "Your next-day fatigue rating"},
        "Body": {"Text": {"Data": message}},
    }
}
payload = dict(FromEmailAddress=address, Destination={"ToAddresses": [address]}, Content=content)
sent = subprocess.run(
    ["aws", "sesv2", "send-email", "--cli-input-json", "file:///dev/stdin"],
    input=json.dumps(payload),
    text=True,
    stdout=subprocess.DEVNULL,
)
query(
    "c.update_one({'_id':args[0],'email_hash':args[1]},{'$set':{'reminder':args[2]}})",
    [pid, digest, "queued" if sent.returncode else "sent"],
)
sys.exit(sent.returncode)
