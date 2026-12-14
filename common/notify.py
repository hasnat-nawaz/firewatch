"""
Send a short message to Discord when a pipeline run finishes or fails.
Needs DISCORD_WEBHOOK_URL in .env (or in the environment). Without it, it just prints.
"""
import os

import requests
from dotenv import load_dotenv

load_dotenv()


# Post a message to the Discord webhook; never let a notification problem crash the pipeline.
def send(message):
    url = os.getenv("DISCORD_WEBHOOK_URL")
    if not url:
        print(f"[notify] {message}  (no DISCORD_WEBHOOK_URL set, message not sent)")
        return False
    try:
        requests.post(url, json={"content": message[:1900]}, timeout=10).raise_for_status()
        return True
    except requests.RequestException as e:
        print(f"[notify] could not reach Discord: {e}")
        return False


# Prefect hook: called when a flow run succeeds.
def on_success(flow, flow_run, state):
    send(f"FireWatch-PK: `{flow.name}` finished OK (run {flow_run.name}).")


# Prefect hook: called when a flow run fails.
def on_failure(flow, flow_run, state):
    send(f"FireWatch-PK: `{flow.name}` FAILED (run {flow_run.name}): {state.message}")
