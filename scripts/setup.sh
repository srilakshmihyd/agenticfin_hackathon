#!/usr/bin/env bash
# Prepare a fresh checkout to run the pipeline and the dashboard.
# Safe to run again: it only creates what is missing. Used by hand on a laptop
# and by the Coder template's startup script, so both get the same environment.
set -euo pipefail
cd "$(dirname "$0")/.."

if command -v uv >/dev/null 2>&1; then
  [ -d .venv ] || uv venv
  uv pip install --quiet --python .venv/bin/python -r requirements.txt
else
  [ -d .venv ] || python3 -m venv .venv
  .venv/bin/pip install --quiet -r requirements.txt
fi
mkdir -p runs
echo "setup ok: $(.venv/bin/python --version), streamlit $(.venv/bin/streamlit --version | awk '{print $NF}')"