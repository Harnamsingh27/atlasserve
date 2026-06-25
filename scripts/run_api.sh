#!/usr/bin/env bash
set -euo pipefail
uvicorn atlasserve.api:app --reload
