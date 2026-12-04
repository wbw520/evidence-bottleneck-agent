#!/usr/bin/env bash
# Hosted reader (OpenAI API) on 1,000 MentalBench accounts: the single prompt, and the decision over the EBA notes of Qwen3.8-27B
# (after `mentalbench.sh eba-merge qwen38_27b G`). Only MentalBench text is sent; E-DAIC must never be sent to a hosted API.
#   bash scripts/hosted_reader.sh <single|ceb> <key file>        the key file holds one line: OPENAI_API_KEY=...
set -euo pipefail
source "$(dirname "$0")/paths.sh"
COND=${1:?single | ceb}; KEY=${2:?key file}
run code/api_readout.py build --dataset mb --cond $COND
run code/api_readout.py run --dataset mb --cond $COND --key-file "$KEY"
