#!/usr/bin/env bash
set -euo pipefail
python -m atlasserve.ingest --docs data/docs --db outputs/atlas.db
