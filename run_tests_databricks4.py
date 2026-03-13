"""Run tests on Databricks - debug mode."""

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

notebook_content = '''# Insurance Fair Longterm Test Runner v4
# COMMAND ----------
%pip install statsmodels pandas scipy numpy jinja2 scikit-learn pytest --quiet

# COMMAND ----------
import subprocess, sys, os

# Reinstall after %pip
subprocess.run([sys.executable, "-m", "pip", "install", "-e",
    "/Workspace/insurance-fair-longterm", "--quiet"], capture_output=True, text=True)

# Run pytest, write output to file
result = subprocess.run(
    [sys.executable, "-m", "pytest",
     "/Workspace/insurance-fair-longterm/tests/",
     "-v", "--tb=long", "--no-header"],
    capture_output=True, text=True,
    cwd="/Workspace/insurance-fair-longterm"
)
output = result.stdout + ("\\nSTDERR: " + result.stderr if result.stderr else "")
# Write to DBFS so we can read it
with open("/tmp/test_output.txt", "w") as f:
    f.write(output)
# Also display via exception message for capture
summary_lines = [l for l in output.split("\\n") if any(x in l for x in ["PASSED", "FAILED", "ERROR", "error", "==="])]
summary = "\\n".join(summary_lines[-60:])
full_tail = output[-5000:]
print("Return code:", result.returncode)
print("--- SUMMARY ---")
print(summary)
print("--- TAIL ---")
print(full_tail)
if result.returncode != 0:
    raise Exception("Tests failed rc=" + str(result.returncode) + "\\n" + full_tail[-2000:])
dbutils.notebook.exit("PASSED|" + summary[:500])
'''

notebook_path = f"{WORKSPACE_DIR}/test_runner_v4"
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
        "run_name": "insurance-fair-longterm-tests-v4",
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
                print(nb_result[:5000])
            err_trace = out.get("error_trace", "")
            if err_trace:
                print("\n--- ERROR TRACE ---")
                # Strip ANSI color codes
                import re
                clean = re.sub(r'\x1b\[[0-9;]*m', '', err_trace)
                print(clean[:8000])

        sys.exit(0 if result_state == "SUCCESS" else 1)
