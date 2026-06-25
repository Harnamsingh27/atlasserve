#!/usr/bin/env bash
set -euo pipefail
python -m atlasserve.evaluate --db outputs/atlas.db --qa eval/qa_pairs.json
