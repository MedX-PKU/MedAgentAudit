#!/usr/bin/env bash
set -euo pipefail

SCRIPT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_ROOT}/../.." && pwd)"

cd "${PROJECT_ROOT}"

uv run python \
  "${SCRIPT_ROOT}/run_stratified_analysis.py"

uv run python \
  "${SCRIPT_ROOT}/build_stratified_analysis.py"
