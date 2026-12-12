#!/usr/bin/env bash
# Push the current checkout to the VPS and restart the site.
#   ./deploy/deploy.sh            (uses host "luka98122.com")
# First-time setup (venv, systemd unit, nginx include) is described in the files next to this one.
set -euo pipefail
HOST="${1:-luka98122.com}"
DEST="src/repos/WordleNet"
cd "$(dirname "$0")/.."

rsync -az --delete \
  --exclude '.git/' --exclude '.venv/' --exclude '.cache/' --exclude '.claude/' \
  --exclude '__pycache__/' --exclude '*.egg-info/' --exclude '.pytest_cache/' --exclude '.ruff_cache/' \
  --exclude 'paper/' --exclude '.DS_Store' \
  ./ "$HOST:$DEST/"

# The model takes a few seconds to load, so retry the health check until the app answers.
ssh "$HOST" "sudo systemctl restart wordlenet-web && curl -fsS --retry 15 --retry-delay 1 --retry-connrefused http://127.0.0.1:7500/projects/healthz && echo && systemctl is-active wordlenet-web"
