# deepseek-v4.1-v100

1Cat-vLLM engine snapshot for serving
[DeepSeek-V4.1-Flash-1017 EXL3 franken-v100](https://huggingface.co/philbert440/DeepSeek-V4.1-Flash-1017-EXL3-franken-v100)
at its native 1,048,576-token context on 8x V100-SXM2-32GB, plus a prebuilt SM70 wheel.

This release rebases the EXL3 SM70 routed-expert support cleanly onto latest upstream
`1CatAI/1Cat-vLLM` `main` (`16d9cbf1c1e4`), replacing the older Oct-2026 `#1031` branch.
It picks up all upstream PP2/DSpark long-context deadlock fixes (`#1294`, `#1373`, `#1381`,
`#1437`, `#1482`), the streaming multi-tool-call hold-back guard (`#13`), native V4.1
FP8 dense and vision paths, TP4-sharded KV (`VLLM_V41_KV_SHARD=1`, giving a 2.31M-token
KV pool in pure GPU VRAM), zero-repack split-safetensors Engram reads, same-checkpoint
DSpark loading, and bundled `v41k.so` / `v41sk.so` / `v41q8.so` extensions inside the wheel.

- Model page: https://philtompkins.com/models/deepseek-v4.1-flash
- Checkpoint: https://huggingface.co/philbert440/DeepSeek-V4.1-Flash-1017-EXL3-franken-v100
- Upstream engine: https://github.com/1CatAI/1Cat-vLLM

## Exact base

| | |
|---|---|
| Upstream | 1Cat-vLLM `main` @ [`16d9cbf1c1e4`](https://github.com/1CatAI/1Cat-vLLM/commit/16d9cbf1c1e4) |
| EXL3 SM70 port | `csrc/sm70_turbomind/ops/exl3_moe_sm70.cu`, `vllm/models/deepseek_v41/moe_exl3.py`, `vllm/model_executor/layers/quantization/exl3.py` |
| Direct Engram IO | `csrc/gguf_shared_engram.h` + `deepseek_v41_engram_io.py` split-safetensors reader (`model-00047/48.safetensors`, zero 191 GB repacking) and deterministic Engram hash auto-computation |
| Same-checkpoint DSpark | `vllm/config/speculative.py` resolves 3-layer `DSparkDeepseekV41ForCausalLM` directly from `deepseek_v41` checkpoints |
| Snapshot tags | [`ds41-v100-20261209`](https://github.com/philbert440/deepseek-v4.1-v100/tree/ds41-v100-20261209) (current), [`ds41-vision-20261025b`](https://github.com/philbert440/deepseek-v4.1-v100/tree/ds41-vision-20261025b) |

## Hardware

- 8x V100-SXM2-32GB on NVLink, two quads of four (PP2 x TP4, cut at layer 20, one pipeline stage per quad).
  With `VLLM_V41_KV_SHARD=1`, PP0 holds ~28.8 GiB of weights per GPU and PP1 holds ~27.7 GiB plus the DSpark drafter, leaving 2.26 to 3.59 GiB per GPU for a 2,308,835-token KV pool (2.20x concurrency at 1,048,576 context) in pure GPU VRAM.
- Host RAM for OS page-cached Engram tables (191 GB across `model-00047` and `model-00048`).
- Disk: 218.6 GB for the EXL3 pack plus the two official Engram shards (101.5 GB each).
- CUDA 12.8 (CUDA 13 dropped Volta), Python 3.12, torch 2.10 cu128.

## Install (prebuilt wheel)

```bash
# Download 1cat_vllm-1.5.5.dev20261209+ds41v100.g16d9cbf1c.cu128-cp312-cp312-linux_x86_64.whl and SHA256SUMS from
# https://github.com/philbert440/deepseek-v4.1-v100/releases/tag/ds41-v100-20261209
sha256sum -c SHA256SUMS
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python ./1cat_vllm-1.5.5.dev20261209+ds41v100.g16d9cbf1c.cu128-cp312-cp312-linux_x86_64.whl ninja --torch-backend=cu128
```

The wheel is built from the tagged tree with `TORCH_CUDA_ARCH_LIST=7.0`, `CMAKE_CUDA_ARCHITECTURES=70`, CUDA 12.8, gcc 14, and torch 2.10.0+cu128 on Ubuntu 24.04 (glibc 2.39). It bundles `v41k.so`, `v41sk.so`, and `v41q8.so` under `vllm/models/deepseek_v41/_v41k/` plus all SM70 C++/CUDA extensions.

From source:

```bash
TORCH_CUDA_ARCH_LIST=7.0 CMAKE_CUDA_ARCHITECTURES=70 FLASH_ATTN_V100_CUDA_ARCH_LIST=7.0 \
  CC=gcc-14 CXX=g++-14 CUDA_HOME=/usr/local/cuda-12.8 \
  python benchmarks/deepseek_v41/v41k/build.py
mkdir -p vllm/models/deepseek_v41/_v41k
cp benchmarks/deepseek_v41/v41k/build/{v41k.so,v41sk.so,v41q8.so} vllm/models/deepseek_v41/_v41k/
TORCH_CUDA_ARCH_LIST=7.0 CMAKE_CUDA_ARCHITECTURES=70 FLASH_ATTN_V100_CUDA_ARCH_LIST=7.0 \
  CC=gcc-14 CXX=g++-14 CUDA_HOME=/usr/local/cuda-12.8 \
  uv pip install -e . --torch-backend=cu128 --no-build-isolation
```

## Model download

```bash
hf download philbert440/DeepSeek-V4.1-Flash-1017-EXL3-franken-v100 --local-dir ds41-franken-v100
hf download deepseek-ai/DeepSeek-V4.1-Flash-1017 model-00047-of-00048.safetensors model-00048-of-00048.safetensors \
  --revision 1bae0e1088993b9b82de08f59de5be5a34e42170 --local-dir ds41-franken-v100
DS41_MODEL=$PWD/ds41-franken-v100 v100/verify_engram.sh
```

The pack holds the EXL3 experts and all official dense, vision, and DSpark tensors. The two Engram shards are unmodified and read directly from `model-00047-of-00048.safetensors` and `model-00048-of-00048.safetensors` without repacking.

## Launch

```bash
cp v100/ds41.env.example ds41.env   # edit DS41_MODEL, DS41_PYTHON, DS41_GPUS_A / DS41_GPUS_C
source ds41.env
v100/serve_ds41.sh --dry-run --strict   # pre-flight check (GPUs, NVLink quads, shards, port, CLI args)
v100/serve_ds41.sh                      # detached tmux session; pass --foreground to stay attached
./v100/smoke.py http://127.0.0.1:$DS41_PORT
```

[`v100/serve_ds41.sh`](v100/serve_ds41.sh) runs PP2 x TP4 cut at layer 20, `--max-model-len 1048576`, `--max-num-batched-tokens 1024`, `--gpu-memory-utilization 0.95`, `VLLM_V41_NATIVE=1`, `VLLM_V41_BATCH=1`, `VLLM_V41_KV_SHARD=1`, `VLLM_V41_SESSION_PREFIX=1`, `VLLM_V41_VISION=1`, and DSpark k=5 (`FULL_DECODE_ONLY` CUDA graphs). NUMA worker node bindings are auto-detected per GPU from sysfs (`DS41_NUMA_NODES=off` disables `--numa-bind`). With passwordless sudo, the launcher sets CPU governor to `performance` and locks V100 SM clocks to 1530 MHz (`DS41_HOST_TUNING=0` skips both).

## Verified on 8x V100-SXM2-32GB (`ds41-v100-20261209`)

Measured on 8x V100-SXM2-32GB (1530 MHz SM locked), PP2 x TP4, `philbert440/DeepSeek-V4.1-Flash-1017-EXL3-franken-v100`, `v100/serve_ds41.sh`:

| Check | Result |
|---|---|
| EXL3 SM70 kernel suite (`test_exl3_moe.py`) | 41/41 passed (10.8s) |
| Server boot + CUDA graph capture (`[6, 12, 18, 24]`) | 160s ready, 2,308,835-token GPU KV pool (2.20x at 1M) |
| 849,974-token fresh prefill + needle (`#14`) | 1,186.0s prefill (714 tok/s), 34.4 tok/s decode, exact needle `VOLTA950K`, DSpark AL 4.23 |
| 938,240-token cached + uncached prefill (`#14`) | 849,344 cached (90.53% hit) + 88,896 uncached in 129.5s, 30.7 tok/s decode, zero deadlock |
| 938,240-token fresh prefill + needle (`#14`) | 1,280.7s prefill (733 tok/s), 33.0 tok/s decode, exact needle `EXL3_CLEAN`, DSpark AL 3.94 |
| 2,048-token DSpark k=5 decode stability (`#14`) | 80.36 tok/s (25.49s), mean acceptance length 4.64 (72.9% draft acceptance), zero freezes |
| Vision multimodal check | `Red` (1.78s) |
| Streaming parallel tool calls (1 / 2 / 3 / 5 calls, `#13`) | 4/4 passed, `broken=0` |

## Credits

- 1CatAI for [1Cat-vLLM](https://github.com/1CatAI/1Cat-vLLM), the SM70 vLLM fork built on [vLLM](https://github.com/vllm-project/vllm).
- PLI Labs for [#1031](https://github.com/1CatAI/1Cat-vLLM/pull/1031) and the original V100 launcher structure.
- 0xSero, HeNryous and the sudoingX lineage, and Mia-AiLab for the EXL3 expert packs.
- DeepSeek for DeepSeek-V4.1-Flash and the reference inference implementation.

## License

Apache-2.0, as upstream: see [LICENSE](LICENSE). Vendored components keep their own licenses and notices.
