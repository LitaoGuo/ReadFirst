#!/usr/bin/env bash
# Install dependencies. The query path is CPU-only; nothing here needs a GPU.
set -euo pipefail
cd "$(dirname "$0")/.."

python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -e .

if [ ! -f .env ]; then
  cp .env.example .env
  echo "Wrote .env. Fill in a key for the backend you intend to run."
fi
echo "Setup complete. Activate with: source .venv/bin/activate"
