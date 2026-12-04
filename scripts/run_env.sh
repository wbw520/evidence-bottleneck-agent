#!/usr/bin/env bash
# Runs one script of code/ with the settings every step uses:   bash scripts/run_env.sh code/<script>.py <args ...>
#   EBA_PYTHON   interpreter (default: python)
#   EBA_DRY=1    print the command instead of running it
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export TOKENIZERS_PARALLELISM=false
export VLLM_USE_FLASHINFER_SAMPLER=0      # decoding is greedy; the FlashInfer sampler would only be JIT-compiled at start-up
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
if [ "${EBA_DRY:-0}" = 1 ]; then echo "+ ${EBA_PYTHON:-python} $*"; exit 0; fi
exec "${EBA_PYTHON:-python}" "$@"
