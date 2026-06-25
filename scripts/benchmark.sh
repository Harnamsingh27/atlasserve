#!/usr/bin/env bash
set -euo pipefail
python -m atlasserve.benchmark --keras-model-dir outputs/reranker --model-dir outputs/saved_model/1
