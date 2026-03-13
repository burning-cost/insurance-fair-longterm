"""Run tests - use sys.executable's site-packages in subprocess PYTHONPATH."""

import os
import sys
import time
import base64
import re

import requests

headers = {
    "Authorization": "Bearer REDACTED",
    "Content-Type": "application/json"
}
host = "https://dbc-150a27f5-e1e7.cloud.databricks.com"

WORKSPACE_DIR = "/Workspace/insurance-fair-longterm"

notebook_content = r'''# Insurance Fair Longterm Test Runner v8
# COMMAND ----------
%pip install "statsmodels>=0.14.4" pandas scipy numpy "jinja2>=3.1" scikit-learn pytest --quiet

# COMMAND ----------
import subprocess, sys, os, site

# Install the package
r1 = subprocess.run(
    [sys.executable, "-m", "pip", "install",
     "/Workspace/insurance-fair-longterm", "--quiet"],
    capture_output=True, text=True
)
print("Install rc:", r1.returncode)
print("statsmodels location:", __import__("statsmodels").__file__)

# Build PYTHONPATH using current sys.path (includes newly installed packages)
# Filter out old databricks system path to avoid conflict
good_paths = [p for p in sys.path if p and os.path.isdir(p)]
pythonpath = os.pathsep.join(good_paths)
print("Using PYTHONPATH (first 200 chars):", pythonpath[:200])

# COMMAND ----------
import subprocess, sys, os, site

good_paths = [p for p in sys.path if p and os.path.isdir(p)]
pythonpath = os.pathsep.join(good_paths)

result = subprocess.run(
    [sys.executable, "-m", "pytest",
     "/Workspace/insurance-fair-longterm/tests/",
     "-v", "--tb=short",
     "--import-mode=importlib",
     "-p", "no:cacheprovider"],
    capture_output=True, text=True,
    env={**os.environ,
         "PYTHONPATH": pythonpath,
         "PYTHONDONTWRITEBYTECODE": "1"},
)
output = result.stdout + (result.stderr or "")
print("Return code:", result.returncode)
print(output[-7000:])
if result.returncode != 0:
    raise Exception("Tests failed rc=" + str(result.returncode) + "\n" + output[-2000:])
dbutils.notebook.exit("PASSED")
'''

notebook_path = f"{WORKSPACE_DIR}/test_runner_v8"
nb_content_b64 = base64.b64encode(notebook_content.encode()).decode()
response = requests.post(
    f"{host}/api/2.0/workspace/import",
    headers=headers,
    json={
        "path": notebook_path,
        "format": "SOURCE",
        "language": "PYTHON",
        "content": nb_content_b64,
        "overwrite": True,
    }
)
print(f"Notebook import: {response.status_code}")

response = requests.post(
    f"{host}/api/2.1/jobs/runs/submit",
    headers=headers,
    json={
        "run_name": "insurance-fair-longterm-tests-v8",
        "tasks": [{
            "task_key": "run_tests",
            "notebook_task": {"notebook_path": notebook_path},
        }],
        "queue": {"enabled": True},
    }
)
print(f"Job submit: {response.status_code}")
if response.status_code != 200:
    print(response.text); sys.exit(1)

run_id = response.json()["run_id"]
print(f"Run ID: {run_id}")

while True:
    time.sleep(25)
    r = requests.get(f"{host}/api/2.1/jobs/runs/get?run_id={run_id}", headers=headers)
    d = r.json()
    state = d["state"]
    life = state["life_cycle_state"]
    print(f"  State: {life}")
    if life in ("TERMINATED", "SKIPPED", "INTERNAL_ERROR"):
        result_state = state.get("result_state", "UNKNOWN")
        print(f"  Result: {result_state}")

        for t in d.get("tasks", []):
            task_run_id = t.get("run_id")
            if not task_run_id:
                continue
            r2 = requests.get(
                f"{host}/api/2.1/jobs/runs/get-output?run_id={task_run_id}",
                headers=headers,
            )
            out = r2.json()
            nb = out.get("notebook_output", {})
            nb_result = nb.get("result", "")
            if nb_result:
                print("\n--- NOTEBOOK EXIT VALUE ---")
                clean = re.sub(r'\x1b\[[0-9;]*m', '', nb_result)
                print(clean[:3000])
            err_trace = out.get("error_trace", "")
            if err_trace:
                print("\n--- ERROR TRACE ---")
                clean = re.sub(r'\x1b\[[0-9;]*m', '', err_trace)
                print(clean[:8000])

        sys.exit(0 if result_state == "SUCCESS" else 1)
