#!/bin/bash
# Launcher for dense (non-MoE) MXFP8 torchtitan runs on B300 nodes.
# Same contract as single.sh (WORLD_SIZE = number of nodes, RANK = node rank,
# MASTER_ADDR/MASTER_PORT for multi-node) minus the DeepEP JIT environment,
# which dense models do not need. Extra torchtitan CLI overrides can be passed
# via EXTRA_ARGS, e.g. EXTRA_ARGS="--training.steps 20".

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/kreka/research/sangwu/torchtitan}"
VENV_PATH="${VENV_PATH:-${PROJECT_DIR}/.venv}"
MODULE="${MODULE:-torchtitan_recipes.b300}"
CONFIG="${CONFIG:-llama3_70b_mxfp8_hsdp8_b300}"
WORLD_SIZE="${WORLD_SIZE:-1}"
RANK="${RANK:-0}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
MASTER_PORT="${MASTER_PORT:-29500}"
TOKENIZER_DIR="${TOKENIZER_DIR:-${PROJECT_DIR}/assets/hf/Llama-3.1}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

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
export NCCL_NET_PLUGIN="${NCCL_NET_PLUGIN:-/opt/hpcx/nccl_spectrum-x_plugin/lib/libnccl-net.so.0.0.0}"
# Keep CollNet off globally: torchtitan enables it only for the communicator
# named by parallelism.collnet_axis (the HSDP gradient all-reduce). A global 1
# would give the SHARP SAT trees to the world communicator instead.
export NCCL_COLLNET_ENABLE="${NCCL_COLLNET_ENABLE:-0}"
export NCCL_IB_QPS_PER_CONNECTION="${NCCL_IB_QPS_PER_CONNECTION:-1}"
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-eth0}"
export NCCL_IB_TIMEOUT="${NCCL_IB_TIMEOUT:-22}"
export NCCL_IB_RETRY_CNT="${NCCL_IB_RETRY_CNT:-7}"
export NCCL_CROSS_NIC="${NCCL_CROSS_NIC:-0}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC="${TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC:-1800}"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True,garbage_collection_threshold:0.8}"
export LD_LIBRARY_PATH="/opt/hpcx/nccl_spectrum-x_plugin/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
# Share the inductor cache across the 8 local ranks so the 70B compile is paid once per node.
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-/tmp/torchinductor_${CONFIG}}"

LOG_DIR="${LOG_DIR:-${PROJECT_DIR}/outputs/cluster_logs/${CONFIG}}"
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/node-${RANK}.log"

# shellcheck disable=SC2206
EXTRA_ARGS_ARR=(${EXTRA_ARGS})

exec > >(tee -a "${LOG_FILE}") 2>&1
if [[ "${WORLD_SIZE}" -eq 1 ]]; then
  exec "${VENV_PATH}/bin/torchrun" \
    --standalone \
    --nproc-per-node "${NPROC_PER_NODE}" \
    -m torchtitan.train \
    --module "${MODULE}" \
    --config "${CONFIG}" \
    "${EXTRA_ARGS_ARR[@]}"
fi

exec "${VENV_PATH}/bin/torchrun" \
  --nnodes "${WORLD_SIZE}" \
  --nproc-per-node "${NPROC_PER_NODE}" \
  --node-rank "${RANK}" \
  --rdzv-backend c10d \
  --rdzv-endpoint "${MASTER_ADDR}:${MASTER_PORT}" \
  -m torchtitan.train \
  --module "${MODULE}" \
  --config "${CONFIG}" \
  "${EXTRA_ARGS_ARR[@]}"
