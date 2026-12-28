#!/usr/bin/env sh
# One command to run ScholarScout on Linux or macOS: ./start.sh
set -e
cd "$(dirname "$0")"
if [ ! -d .venv ]; then
  python3 -m venv .venv
  .venv/bin/python -m pip install -q -r requirements.txt
fi
exec .venv/bin/python -m scholarscout "$@"
