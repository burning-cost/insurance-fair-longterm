"""Run tests for insurance-fair-longterm on Databricks via Jobs API (serverless)."""

import os
import sys
import time
import base64

os.environ["DATABRICKS_HOST"] = "https://dbc-150a27f5-e1e7.cloud.databricks.com/"
os.environ["DATABRICKS_TOKEN"] = "REDACTED"

import requests

headers = {
    "Authorization": f"Bearer {os.environ['DATABRICKS_TOKEN']}",
    "Content-Type": "application/json"
}
host = os.environ["DATABRICKS_HOST"].rstrip("/")

WORKSPACE_DIR = "/Workspace/insurance-fair-longterm"
LOCAL_SRC = "/home/ralph/burning-cost/repos/insurance-fair-longterm"

print("Uploading files to Databricks workspace...")
import subprocess
result = subprocess.run(
    ["databricks", "workspace", "import-dir", "--overwrite",
     LOCAL_SRC, WORKSPACE_DIR],
    capture_output=True, text=True,
    env={**os.environ,
         "DATABRICKS_HOST": "https://dbc-150a27f5-e1e7.cloud.databricks.com/",
         "DATABRICKS_TOKEN": "REDACTED"}
)
print("Upload done. STDERR:", result.stderr[:500])

notebook_content = """# Insurance Fair Longterm Test Runner
# COMMAND ----------
%pip install statsmodels pandas scipy numpy jinja2 scikit-learn --quiet

# COMMAND ----------
import subprocess, sys, os

# Install the package in editable mode
result = subprocess.run(
    [sys.executable, "-m", "pip", "install", "-e",
     "/Workspace/insurance-fair-longterm", "--quiet"],
    capture_output=True, text=True
)
print("Install stdout:", result.stdout[-2000:])
print("Install stderr:", result.stderr[-1000:])

# COMMAND ----------
# Run pytest
result = subprocess.run(
    [sys.executable, "-m", "pytest",
     "/Workspace/insurance-fair-longterm/tests/",
     "-v", "--tb=short",
     "--no-header"],
    capture_output=True, text=True,
    cwd="/Workspace/insurance-fair-longterm"
)
print(result.stdout[-6000:])
if result.stderr:
    print("STDERR:", result.stderr[-1000:])
if result.returncode != 0:
    raise Exception(f"Tests failed with return code {result.returncode}")
print("ALL TESTS PASSED")
"""

# Upload notebook
notebook_path = f"{WORKSPACE_DIR}/test_runner_nb"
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

# Submit with serverless compute
response = requests.post(
    f"{host}/api/2.1/jobs/runs/submit",
    headers=headers,
    json={
        "run_name": "insurance-fair-longterm-tests",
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
    time.sleep(20)
    r = requests.get(
        f"{host}/api/2.1/jobs/runs/get?run_id={run_id}",
        headers=headers,
    )
    state = r.json()["state"]
    life = state["life_cycle_state"]
    print(f"  State: {life}")
    if life in ("TERMINATED", "SKIPPED", "INTERNAL_ERROR"):
        result_state = state.get("result_state", "UNKNOWN")
        print(f"  Result: {result_state}")

        r2 = requests.get(
            f"{host}/api/2.1/jobs/runs/get-output?run_id={run_id}",
            headers=headers,
        )
        output = r2.json()
        if "notebook_output" in output:
            print("\n--- NOTEBOOK OUTPUT ---")
            print(output["notebook_output"].get("result", "")[-5000:])
        if "error" in output:
            print("\n--- ERROR ---")
            print(output["error"])
        if "error_trace" in output:
            print(output["error_trace"][:3000])

        if result_state == "SUCCESS":
            print("\nTESTS PASSED")
            sys.exit(0)
        else:
            print("\nTESTS FAILED")
            sys.exit(1)
