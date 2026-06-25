#!/usr/bin/env bash
set -euo pipefail
python -m atlasserve.reranker --train --db outputs/atlas.db --output-dir outputs/reranker
