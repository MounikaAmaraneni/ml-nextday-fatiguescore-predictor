"""Exercise the internal API from the deployed frontend. Test feedback is removed by the operator."""

import sys

import httpx

api = httpx.Client(base_url="http://backend:8000", timeout=20)
info = api.get("/model/info").raise_for_status().json()
assert info["run_id"] == sys.argv[1], info.get("run_id")
record = {name: values["median"] for name, values in info["training_stats"].items()}
reply = api.post("/predict?feedback=true", json={"records": [record]}).raise_for_status().json()
prediction = reply["predictions"][0]
score = prediction["next_day_fatigue_score"]
assert 1 <= score <= 10
pid = prediction["prediction_id"]
endpoint = f"/predictions/{pid}/feedback"
assert api.put(endpoint, json={"rating": 5, "consent": True}).status_code == 401
auth = {"Authorization": "Bearer " + prediction["feedback_token"]}
assert api.put(endpoint, headers=auth, json={"rating": 5, "consent": False}).status_code == 422
api.put(endpoint, headers=auth, json={"rating": 5, "consent": True}).raise_for_status()
assert api.post("/train").status_code == 403
print(pid, score)
