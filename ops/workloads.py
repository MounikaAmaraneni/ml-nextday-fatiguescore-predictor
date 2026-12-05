"""Render the reviewed release as Kubernetes resources."""

import json
import os
import sys

backend, frontend, run = sys.argv[1:]
resources = []


def workload(name, image, port, env=None, probe=None, mounts=None, volumes=None):
    labels = {"app": name}
    container = {
        "name": name,
        "image": image,
        "ports": [{"containerPort": port}],
        "env": [{"name": k, "value": v} for k, v in (env or {}).items()],
        "volumeMounts": mounts or [],
        "readinessProbe": probe or {"tcpSocket": {"port": port}},
    }
    spec = {
        "automountServiceAccountToken": False,
        "imagePullSecrets": [{"name": "ecr-pull"}],
        "containers": [container],
        "volumes": volumes or [],
    }
    strategy = (
        {"type": "Recreate"}
        if name == "mongo"
        else {"type": "RollingUpdate", "rollingUpdate": {"maxUnavailable": 0, "maxSurge": 1}}
    )
    resources.append(
        {
            "apiVersion": "apps/v1",
            "kind": "Deployment",
            "metadata": {"name": name},
            "spec": {
                "replicas": 1,
                "selector": {"matchLabels": labels},
                "strategy": strategy,
                "template": {"metadata": {"labels": labels}, "spec": spec},
            },
        }
    )
    resources.append(
        {
            "apiVersion": "v1",
            "kind": "Service",
            "metadata": {"name": name},
            "spec": {"selector": labels, "ports": [{"port": port}]},
        }
    )
    return container


resources.append(
    {
        "apiVersion": "v1",
        "kind": "PersistentVolumeClaim",
        "metadata": {"name": "history"},
        "spec": {
            "accessModes": ["ReadWriteOnce"],
            "storageClassName": "local-path",
            "resources": {"requests": {"storage": "1Gi"}},
        },
    }
)
mongo = workload(
    "mongo",
    "mongo:8.0",
    27017,
    mounts=[{"name": "history", "mountPath": "/data/db"}],
    volumes=[{"name": "history", "persistentVolumeClaim": {"claimName": "history"}}],
)
mongo["args"] = ["--bind_ip_all", "--wiredTigerCacheSizeGB", "0.25"]
workload(
    "backend",
    backend,
    8000,
    {
        "MODEL_RUN_ID": run,
        "DEMO_EMAIL": os.getenv("DEMO_EMAIL", ""),
        "MONGODB_URI": "mongodb://mongo:27017/?serverSelectionTimeoutMS=3000",
    },
    {
        "exec": {
            "command": [
                "python",
                "-c",
                "import json,urllib.request; h=json.load(urllib.request.urlopen('http://localhost:8000/health',timeout=4)); assert h['model_loaded'] and h['mongodb']",
            ]
        },
        "timeoutSeconds": 8,
    },
    [{"name": "model", "mountPath": "/app/final_models", "readOnly": True}],
    [{"name": "model", "hostPath": {"path": "/opt/fatigue-demo/" + run, "type": "Directory"}}],
)
workload(
    "frontend",
    frontend,
    8501,
    {"API_URL": "http://backend:8000", "MANAGED_DEPLOYMENT": "1"},
    {"httpGet": {"path": "/_stcore/health", "port": 8501}},
)
print(json.dumps({"apiVersion": "v1", "kind": "List", "items": resources}))
