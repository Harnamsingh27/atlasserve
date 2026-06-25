#!/usr/bin/env bash
set -euo pipefail
python -m atlasserve.export_savedmodel --model-dir outputs/reranker --export-dir outputs/saved_model/1
