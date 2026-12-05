#!/usr/bin/env bash
# Start the dashboard on port 8501. Settings live in .streamlit/config.toml so
# that this script, a bare `streamlit run`, and the Coder app all behave alike.
set -euo pipefail
cd "$(dirname "$0")/.."
exec .venv/bin/streamlit run dashboard.py
