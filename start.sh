#!/usr/bin/env sh
# One command to run ScholarScout on Linux or macOS: ./start.sh
set -e
cd "$(dirname "$0")"
[ -d .venv ] || python3 -m venv .venv
# Install on the first run, after a failed install, and when the requirements change.
if ! cmp -s requirements.txt .venv/installed-requirements.txt; then
  .venv/bin/python -m pip install -q -r requirements.txt
  cp requirements.txt .venv/installed-requirements.txt
fi
exec .venv/bin/python -m scholarscout "$@"
