"""Run tests on Databricks - install pytest properly."""

import os
import sys
import time
import base64

import requests

headers = {
    "Authorization": "Bearer REDACTED",
    "Content-Type": "application/json"
}
host = "https://dbc-150a27f5-e1e7.cloud.databricks.com"

WORKSPACE_DIR = "/Workspace/insurance-fair-longterm"

notebook_content = '''# Insurance Fair Longterm Test Runner v3
# COMMAND ----------
%pip install statsmodels pandas scipy numpy jinja2 scikit-learn pytest --quiet

# COMMAND ----------
import subprocess, sys, os

# Find the pip-installed pytest
result = subprocess.run(
    [sys.executable, "-m", "pip", "install", "-e",
     "/Workspace/insurance-fair-longterm", "--quiet"],
    capture_output=True, text=True
)
print("Install:", result.returncode, result.stderr[-300:] if result.stderr else "")

# COMMAND ----------
import subprocess, sys
result = subprocess.run(
    [sys.executable, "-m", "pytest",
     "/Workspace/insurance-fair-longterm/tests/",
     "-v", "--tb=long"],
    capture_output=True, text=True,
    cwd="/Workspace/insurance-fair-longterm"
)
full_output = result.stdout[-6000:] + (result.stderr[-1000:] if result.stderr else "")
print(full_output)
if result.returncode != 0:
    raise Exception("FAILED with return code " + str(result.returncode) + "\\nSee output above")
dbutils.notebook.exit("PASSED")
'''

notebook_path = f"{WORKSPACE_DIR}/test_runner_v3"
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
        "run_name": "insurance-fair-longterm-tests-v3",
        "tasks": [{
            "task_key": "run_tests",
            "notebook_task": {
                "notebook_path": notebook_path,
            },
        }],
        "queue": {"enabled": True},
    }
)
print(f"Job submit: {response.status_code}")
if response.status_code != 200:
    print(response.text)
    sys.exit(1)

run_id = response.json()["run_id"]
print(f"Run ID: {run_id}")

print("Polling for job completion...")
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
            if task_run_id:
                r2 = requests.get(
                    f"{host}/api/2.1/jobs/runs/get-output?run_id={task_run_id}",
                    headers=headers,
                )
                out = r2.json()
                nb = out.get("notebook_output", {})
                nb_result = nb.get("result", "")
                if nb_result:
                    print("\n--- NOTEBOOK EXIT ---")
                    print(nb_result[:3000])
                err_trace = out.get("error_trace", "")
                if err_trace:
                    print("\n--- ERROR TRACE ---")
                    print(err_trace[:5000])

        if result_state == "SUCCESS":
            print("\nALL TESTS PASSED")
            sys.exit(0)
        else:
            print("\nTESTS FAILED")
            sys.exit(1)
