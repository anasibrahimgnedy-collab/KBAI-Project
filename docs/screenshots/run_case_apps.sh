#!/usr/bin/env bash
# Starts one Streamlit instance for a capture phase (see capture_cases.js). Usage: run_case_apps.sh <name> <port> <data_dir> <eval_dir> <llm> <embedder|-> 
# ANTHROPIC_API_KEY must already be in the environment for anthropic: models. Prints the PID.
set -euo pipefail
name=$1; port=$2; data=$3; evald=$4; llm=$5; emb=${6:--}
mkdir -p "$data" "$evald"
export KB_DATA_DIR=$data KB_EVAL_DIR=$evald KB_LLM=$llm
if [ "$emb" != "-" ]; then export KB_EMBEDDER=$emb; else unset KB_EMBEDDER || true; fi
nohup streamlit run app.py --server.port "$port" --server.headless true --browser.gatherUsageStats false \
  > "${LOG_DIR:-/tmp}/app_$name.log" 2>&1 &
echo $! > "${LOG_DIR:-/tmp}/app_$name.pid"
echo "started $name on port $port, pid $(cat "${LOG_DIR:-/tmp}/app_$name.pid")"
