# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""B300 cluster training configurations."""

import os

import torchtitan.models.deepseek_v3.config_registry as deepseek_config_registry
import torchtitan.models.llama3.config_registry as llama3_config_registry
from torchtitan import trainer
from torchtitan.components import loss
from torchtitan.components.quantization import MXFP8LinearConverter
from torchtitan.config import CompileConfig
from torchtitan.distributed import activation_checkpoint
from torchtitan.models import deepseek_v3, llama3
from torchtitan.models.common.config_utils import decoder_vocab_size

# Number of GPUs per B300 node. HSDP shards within a node and replicates
# across nodes so the per-GPU memory footprint does not depend on node count.
_GPUS_PER_NODE = 8


def _num_nodes() -> int:
    """Infer the node count from torchrun's WORLD_SIZE (total ranks).

    Falls back to a single node when WORLD_SIZE is unset (e.g. when the config
    is built outside of torchrun).
    """
    world_size = int(os.environ.get("WORLD_SIZE", _GPUS_PER_NODE))
    if world_size % _GPUS_PER_NODE != 0:
        raise ValueError(
            f"WORLD_SIZE ({world_size}) must be a multiple of {_GPUS_PER_NODE}"
        )
    return world_size // _GPUS_PER_NODE


def deepseek_v3_debugmodel_deepep_bf16_ep8_b300() -> trainer.Trainer.Config:
    config = deepseek_config_registry.deepseek_v3_debugmodel()
    config.model_spec = deepseek_v3.model_registry(
        "debugmodel",
        attn_backend="flex",
        moe_comm_backend="deepep",
    )
    config.dump_folder = "./outputs/deepep_bf16_ep8_b300"
    config.parallelism.data_parallel_shard_degree = 8
    config.parallelism.expert_parallel_degree = 8
    config.activation_checkpoint = activation_checkpoint.FullAC.Config()
    config.checkpoint.enable = False
    config.training.num_tokens_per_microbatch_per_dp_rank = 2048
    config.training.max_context_length = 2048
    config.training.steps = 128
    config.training.disable_cuda_graphs = True
    return config


def deepseek_118b_deepep_hsdp11x4_tp2_pp2_ep8_b300() -> trainer.Trainer.Config:
    config = deepseek_config_registry.deepseek_v3_671b()
    config.dump_folder = "./outputs/deepseek_118b_deepep_176_b300"
    config.hf_assets_path = "./assets/hf/DeepSeek-V2"
    config.model_spec = deepseek_v3.model_registry(
        "118B",
        attn_backend="flex",
        moe_comm_backend="deepep",
    )
    assert isinstance(config.loss, loss.ChunkedLossWrapper.Config)
    assert isinstance(config.loss.loss_fn, loss.CrossEntropyLoss.Config)
    config.loss.loss_fn.global_vocab_size = decoder_vocab_size(config.model_spec)

    config.parallelism.data_parallel_replicate_degree = 11
    config.parallelism.data_parallel_shard_degree = 4
    config.parallelism.tensor_parallel_degree = 2
    config.parallelism.pipeline_parallel_degree = 2
    config.parallelism.pipeline_parallel_schedule = "1F1B"
    config.parallelism.num_pp_microbatches = 4
    config.parallelism.expert_parallel_degree = 8
    config.parallelism.fsdp_reshard_after_forward = "always"

    config.activation_checkpoint = activation_checkpoint.FullAC.Config()
    config.checkpoint.enable = False
    config.optimizer.implementation = "fused_opt_states_bf16"
    config.training.num_tokens_per_microbatch_per_dp_rank = 2048
    config.training.max_context_length = 2048
    config.training.steps = 128
    config.training.disable_cuda_graphs = True
    return config


def llama3_8b_tp8_b300_smoke() -> trainer.Trainer.Config:
    config = llama3_config_registry.llama3_debugmodel()
    config.dump_folder = "./outputs/llama3_8b_tp8_b300_smoke"
    config.model_spec = llama3.model_registry("8B")
    assert isinstance(config.loss, loss.ChunkedLossWrapper.Config)
    assert isinstance(config.loss.loss_fn, loss.CrossEntropyLoss.Config)
    config.loss.loss_fn.global_vocab_size = decoder_vocab_size(config.model_spec)

    config.parallelism.data_parallel_replicate_degree = 1
    config.parallelism.data_parallel_shard_degree = 1
    config.parallelism.tensor_parallel_degree = 8
    config.activation_checkpoint = activation_checkpoint.FullAC.Config()

    config.checkpoint.enable = False
    config.validator.enable = False
    config.optimizer.implementation = "fused_opt_states_bf16"
    config.training.num_tokens_per_microbatch_per_dp_rank = 8192
    config.training.max_context_length = 8192
    config.training.steps = 16
    return config


def llama3_70b_fsdp8_tp8_b300_128k() -> trainer.Trainer.Config:
    config = llama3_config_registry.llama3_70b()
    config.dump_folder = "./outputs/llama3_70b_fsdp8_tp8_b300_128k"
    config.hf_assets_path = "./assets/hf/Llama-3.1"

    config.parallelism.data_parallel_replicate_degree = 1
    config.parallelism.data_parallel_shard_degree = 8
    config.parallelism.tensor_parallel_degree = 8
    config.parallelism.fsdp_reshard_after_forward = "always"

    config.profiler.enable_profiling = False
    config.validator.enable = False
    config.checkpoint.enable = True
    config.checkpoint.interval = 1000
    config.checkpoint.keep_latest_k = 3
    config.optimizer.implementation = "fused_opt_states_bf16"
    config.lr_scheduler.warmup_steps = 2000
    config.lr_scheduler.decay_ratio = 0.9
    config.lr_scheduler.decay_type = "cosine"
    config.lr_scheduler.min_lr_factor = 0.1
    config.metrics.log_freq = 10
    config.training.steps = 128_000
    return config


def llama3_70b_mxfp8_hsdp8_b300() -> trainer.Trainer.Config:
    """Dense Llama 3 70B with MXFP8 linears, HSDP (shard=8 per node).

    Mirrors the PyTorch/Crusoe 2K-GPU MXFP8 reference setup (Llama3-70B, HSDP,
    no TP): TP + MXFP8 is still broken under torch.compile (pytorch/ao#2393).
    The replicate degree is inferred from WORLD_SIZE so the same config runs on
    1 node (FSDP=8) and on 20 nodes (HSDP=20x8) with an identical per-GPU
    memory profile. Mock run: no checkpointing, no validation, streaming C4.
    """
    config = llama3_config_registry.llama3_70b()
    config.dump_folder = "./outputs/llama3_70b_mxfp8_hsdp8_b300"
    config.hf_assets_path = "./assets/hf/Llama-3.1"

    # MXFP8 needs torch.compile for competitive dynamic-quantization perf.
    config.compile = CompileConfig(enable=True)
    config.model_spec = llama3.model_registry(
        "70B",
        converters=[
            MXFP8LinearConverter.Config(
                # Quantize every decoder-layer Linear (fused wqkv, wo, w1/w2/w3);
                # keep lm_head in bf16 as in the torchao/torchtitan reference runs.
                fqns=["layers"],
                model_compile_enabled=True,
            ),
        ],
    )
    assert isinstance(config.loss, loss.ChunkedLossWrapper.Config)
    assert isinstance(config.loss.loss_fn, loss.CrossEntropyLoss.Config)
    config.loss.loss_fn.global_vocab_size = decoder_vocab_size(config.model_spec)

    config.parallelism.data_parallel_replicate_degree = _num_nodes()
    config.parallelism.data_parallel_shard_degree = _GPUS_PER_NODE
    config.parallelism.tensor_parallel_degree = 1
    config.parallelism.fsdp_reshard_after_forward = "always"
    # SHARP only for the cross-node gradient all-reduce. The launcher must keep
    # NCCL_COLLNET_ENABLE=0 so the world communicator does not grab the SAT trees.
    config.parallelism.collnet_axis = "dp_replicate"

    config.activation_checkpoint = activation_checkpoint.FullAC.Config()
    config.profiler.enable_profiling = False
    config.validator.enable = False
    config.checkpoint.enable = False
    config.optimizer.implementation = "fused_opt_states_bf16"
    config.lr_scheduler.warmup_steps = 50
    config.metrics.log_freq = 10
    # 8 x 8192 tokens per rank per step: sized to fill a large share of the
    # 275GB B300 with the full-AC 70B (see values yaml for the cluster run).
    config.training.num_tokens_per_microbatch_per_dp_rank = 8 * 8192
    config.training.max_context_length = 8192
    config.training.steps = 500
    return config
