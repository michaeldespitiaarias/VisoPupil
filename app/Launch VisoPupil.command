#!/bin/bash
cd "$(dirname "$0")"

# Prefer the isolated virtualenv that a future install/install.sh sets up
# (VisoPupil/.venv/ at the repo root). Falls back to the system
# `python3` if no venv is present, which lets developers who installed
# the dependencies globally keep using their existing setup.
VENV_PY="$(cd .. && pwd)/.venv/bin/python"
if [ -x "$VENV_PY" ]; then
    PY="$VENV_PY"
else
    PY="python3"
fi

# PYTHONDONTWRITEBYTECODE=1 keeps every subprocess from creating
# __pycache__/*.pyc under the VisoPupil tree. Child processes inherit
# this ONLY through the env var.
PYTHONDONTWRITEBYTECODE=1 "$PY" "VisoPupil GUI.py"
