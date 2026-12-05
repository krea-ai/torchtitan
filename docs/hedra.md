# Running the B300 recipes on hedra

hedra is Krea's second B300 cluster (RKE2, 16 nodes x 8 B300, RoCE fabric instead of moonlite's
InfiniBand). This is how this checkout was set up on a hedra dev machine and used to run
`llama3_70b_mxfp8_hsdp8_b300` (`torchtitan_recipes/b300.py`), first on one node and then on all 16
nodes. It mirrors the moonlite setup (`/kreka/research/sangwu/torchtitan`), which `dense_mxfp8.sh`
was written for.

## Layout

| Path | What |
|---|---|
| `/kreka/research/gabriel/torchtitan` | this checkout, branch `g/s/b300-testing` (on Weka, so every node sees it) |
| `.venv/` | the Python environment (gitignored) |
| `assets/hf/Llama-3.1/` | Llama 3.1 tokenizer (gitignored) |
| `.env` | `HF_TOKEN=...` (gitignored, mode 600) |
| `/kreka/misc/python` | uv-managed CPython builds, shared like on moonlite |
| `dense_mxfp8_hedra.sh` | hedra launcher (below) |
| `requirements-b300.txt` | pinned packages of the moonlite venv the recipe ran with |

## Setup, once per checkout

Run these from the checkout on the dev machine (`ssh hedra-dev`).

```bash
cd /kreka/research/gabriel/torchtitan

# 1. uv (installs to ~/.local/bin) and Python 3.12.14 in the shared /kreka/misc/python
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH=$HOME/.local/bin:$PATH
export UV_PYTHON_INSTALL_DIR=/kreka/misc/python
uv python install 3.12.14
uv venv --python 3.12.14 .venv

# 2. torch nightly for CUDA 13.0, first so the pins below don't pull a different torch
uv pip install --python .venv --prerelease=allow \
  --index-url https://download.pytorch.org/whl/nightly/cu130 \
  "torch==2.15.0.dev20261004+cu130"

# 3. everything else at the moonlite versions, then torchtitan itself (editable, no deps)
uv pip install --python .venv -r requirements-b300.txt
uv pip install --python .venv --no-deps -e .

# 4. check
.venv/bin/python -c "import torch,torchao,triton; print(torch.__version__, torch.version.cuda, torch.cuda.nccl.version(), torchao.__version__, triton.__version__, torch.cuda.device_count())"
.venv/bin/python -c "import torchtitan.train, torchtitan_recipes.b300; print('torchtitan imports ok')"
```

Expected: `2.15.0.dev20261004+cu130 13.0 (2, 30, 7) 0.18.0 3.8.0 8`.

Differences from the moonlite venv:
- **torch `2.15.0.dev20261004+cu130`, not `dev20260831`.** The moonlite nightly is no longer on the
  PyTorch index; this is the closest one still published. NCCL is the same (2.30.7); triton comes with it.
- **No `deep_ep`.** moonlite built it from a local source tree; the dense recipes don't use it
  (that's the difference between `dense_mxfp8.sh` and `single.sh`).

`requirements-b300.txt` is `pip freeze` of the moonlite venv minus torch, triton, the `nvidia-*` wheels
(torch pulls the matching ones), `deep_ep` and the editable torchtitan.

### Tokenizer and Hugging Face token

The recipe reads the tokenizer from `assets/hf/Llama-3.1`. It was copied from the moonlite checkout
(`/kreka/research/sangwu/torchtitan/assets/hf/Llama-3.1`, same md5 for `tokenizer.json`). On a fresh
cluster, download it instead with `scripts/download_hf_assets.py` (Llama 3.1 is gated: the token needs
access).

`.env` holds `HF_TOKEN`, the org read token (Infisical `/huggingface`, Kubernetes secret
`default/huggingface-secret`). Keep it out of git (`.env` is in `.gitignore`) and `chmod 600` it.

## The launcher: `dense_mxfp8_hedra.sh`

A copy of `dense_mxfp8.sh` (left unchanged for moonlite) with these differences:

| | moonlite (`dense_mxfp8.sh`) | hedra (`dense_mxfp8_hedra.sh`) |
|---|---|---|
| `PROJECT_DIR` default | `/kreka/research/sangwu/torchtitan` | `/kreka/research/gabriel/torchtitan` |
| NCCL net plugin | HPC-X Spectrum-X plugin from `/opt/hpcx` | `NCCL_NET_PLUGIN=none`: NCCL's built-in IB/RoCE transport. Forced, because the train image sets `spcx` by default, and `/opt/hpcx` doesn't exist on hedra |
| CollNet / SHARP | on for the HSDP all-reduce (`parallelism.collnet_axis`) | off (no SHARP on hedra), so `collnet_axis` is a no-op |
| RoCE | n/a | `NCCL_IB_ADDR_FAMILY=AF_INET6` (the fabric NICs only have IPv6 GIDs), `NCCL_IB_TC=104` (the provider's lossless traffic class), `NCCL_NET_DISABLE_INTRA=1`. Only used multi-node; on one node everything goes over NVLink |

Everything else (`WORLD_SIZE`/`RANK`/`MASTER_ADDR` contract, `MODULE`, `CONFIG`, `TOKENIZER_DIR`,
`EXTRA_ARGS`, logs) is the same.

## Single node (dev machine)

The dev machine needs the node's 8 GPUs.

```bash
cd /kreka/research/gabriel/torchtitan
EXTRA_ARGS="--training.steps 20" ./dense_mxfp8_hedra.sh   # smoke test
./dense_mxfp8_hedra.sh                                     # full recipe (500 steps by default)
```

The log is `outputs/cluster_logs/llama3_70b_mxfp8_hsdp8_b300/node-0.log`. The 20-step smoke test on
2026-12-04, 8 B300:

| Step | Loss | GPU memory | Tokens/s per GPU | TFLOPS per GPU |
|---|---|---|---|---|
| 1 (includes compile) | 12.23 | 217 GiB (81%) | 258 | 124 |
| 10 | 13.79 | 218 GiB | 1,761 | 848 |
| 20 | 10.62 | 218 GiB | 3,512 | 1,691 |

Step 1 includes about 4 minutes of `torch.compile`. The `Error running lspci` warnings at start-up are
harmless (`lspci` isn't in the image; torchtitan falls back to the device name).

## Multi-node (PyTorchJob)

The 16-node run (128 GPUs) uses this checkout and venv from every pod (they're on Weka) and runs
`dense_mxfp8_hedra.sh` in each pod. The job was rendered from the research repo's train chart and lives
in the inference-cluster repo at `hedra/manual/train/llama3-70b-mxfp8-hsdp8.yaml` (the research repo is
getting a `train/v3-hedra-b300` chart for the same thing). What it needs beyond the moonlite job:
- **RoCE NICs in the pod:** the Multus annotation `k8s.v1.cni.cncf.io/networks` with the 16 fabric
  networks (`default/roce-net-eth2@eth2` ... `eth17`), `rdma/rdma_shared_device: 1` and the `IPC_LOCK`
  capability (otherwise RDMA hits the 8 MiB memlock limit).
- **NCCL:** `NCCL_NET_PLUGIN=none`, and `NCCL_IB_HCA` set to `=mlx5_0:1,...,mlx5_15:1` (the leading
  `=` means exact names, so `mlx5_1` doesn't also match `mlx5_10`..`mlx5_15`).
- **`--comm.init_timeout_seconds 3600`:** the first step includes compile, and ranks that finish
  compiling wait in a collective for the slowest node; the default watchdog killed a run.
- **No `apt` in the start command:** use `getent hosts` instead of `nslookup` to wait for the other pods
  (a stalled `apt install dnsutils` on one pod failed a 16-node start).
- KAI scheduling as on moonlite: queue `research`, non-preemptible, PriorityClass `training-8-gpu`
  (the job is gang-scheduled: all pods or none).
