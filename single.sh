#!/bin/bash

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/kreka/research/sangwu/torchtitan}"
VENV_PATH="${VENV_PATH:-${PROJECT_DIR}/.venv}"
MODULE="${MODULE:-torchtitan_recipes.b300}"
CONFIG="${CONFIG:-llama3_70b_fsdp8_tp8_b300_128k}"
WORLD_SIZE="${WORLD_SIZE:-1}"
RANK="${RANK:-0}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
MASTER_PORT="${MASTER_PORT:-29500}"
TOKENIZER_DIR="${TOKENIZER_DIR:-${PROJECT_DIR}/assets/hf/DeepSeek-V2}"

if [[ -f "${PROJECT_DIR}/.env" ]]; then
  set -a
  source "${PROJECT_DIR}/.env"
  set +a
fi

if [[ ! -x "${VENV_PATH}/bin/torchrun" ]]; then
  echo "Missing torchrun at ${VENV_PATH}/bin/torchrun" >&2
  exit 1
fi

if [[ ! -f "${TOKENIZER_DIR}/tokenizer.json" ]]; then
  echo "Missing tokenizer.json in ${TOKENIZER_DIR}" >&2
  exit 1
fi

if [[ "${WORLD_SIZE}" -gt 1 && -z "${MASTER_ADDR:-}" ]]; then
  echo "MASTER_ADDR is required for a multi-node run" >&2
  exit 1
fi

cd "${PROJECT_DIR}"

export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.2}"
export EP_JIT_NVCC_COMPILER="${EP_JIT_NVCC_COMPILER:-${CUDA_HOME}/bin/nvcc}"
export EP_JIT_CACHE_DIR="${EP_JIT_CACHE_DIR:-/tmp/deep_ep_jit}"
export EP_SUPPRESS_NCCL_CHECK="${EP_SUPPRESS_NCCL_CHECK:-1}"
export EP_REUSE_NCCL_COMM="${EP_REUSE_NCCL_COMM:-0}"
export NCCL_NET_PLUGIN="${NCCL_NET_PLUGIN:-/opt/hpcx/nccl_spectrum-x_plugin/lib/libnccl-net.so.0.0.0}"
export NCCL_COLLNET_ENABLE="${NCCL_COLLNET_ENABLE:-1}"
export NCCL_IB_QPS_PER_CONNECTION="${NCCL_IB_QPS_PER_CONNECTION:-1}"
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-eth0}"
export NCCL_IB_TIMEOUT="${NCCL_IB_TIMEOUT:-22}"
export NCCL_IB_RETRY_CNT="${NCCL_IB_RETRY_CNT:-7}"
export NCCL_CROSS_NIC="${NCCL_CROSS_NIC:-0}"
export NCCL_DEBUG="${NCCL_DEBUG:-INFO}"
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC="${TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC:-1800}"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True,garbage_collection_threshold:0.8}"
export LD_LIBRARY_PATH="/opt/hpcx/nccl_spectrum-x_plugin/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

LOG_DIR="${LOG_DIR:-${PROJECT_DIR}/outputs/cluster_logs/${CONFIG}}"
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/node-${RANK}.log"

if [[ "${WORLD_SIZE}" -eq 1 ]]; then
  exec > >(tee -a "${LOG_FILE}") 2>&1
  exec "${VENV_PATH}/bin/torchrun" \
    --standalone \
    --nproc-per-node "${NPROC_PER_NODE}" \
    -m torchtitan.train \
    --module "${MODULE}" \
    --config "${CONFIG}"
fi

exec > >(tee -a "${LOG_FILE}") 2>&1
exec "${VENV_PATH}/bin/torchrun" \
  --nnodes "${WORLD_SIZE}" \
  --nproc-per-node "${NPROC_PER_NODE}" \
  --node-rank "${RANK}" \
  --rdzv-backend c10d \
  --rdzv-endpoint "${MASTER_ADDR}:${MASTER_PORT}" \
  -m torchtitan.train \
  --module "${MODULE}" \
  --config "${CONFIG}"
