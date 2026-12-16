# deepseek-v4.1-v100

1Cat-vLLM engine snapshots for serving
[DeepSeek-V4.1-Flash-1214 EXL3 franken-v100](https://huggingface.co/philbert440/DeepSeek-V4.1-Flash-1214-EXL3-franken-v100)
(`3.125 bpw` routed experts, 40/40 calibrated `mul1`, zero 2-bit layers) and
[DeepSeek-V4.1-Flash-1017 EXL3 franken-v100](https://huggingface.co/philbert440/DeepSeek-V4.1-Flash-1017-EXL3-franken-v100)
at their native 1,048,576-token context on 8x V100-32GB, plus a prebuilt SM70 wheel.

`main` rebases the EXL3 SM70 routed-expert support cleanly onto upstream
`1CatAI/1Cat-vLLM` `main` (`16d9cbf1c1e4`), replacing the older Oct-2026 `#1031` branch.
It picks up all upstream PP2/DSpark long-context deadlock fixes (`#1294`, `#1373`, `#1381`,
`#1437`, `#1482`), the streaming multi-tool-call hold-back guard (`#13`), native V4.1
FP8 dense and vision paths, TP4-sharded KV (`VLLM_V41_KV_SHARD=1`), zero-repack
split-safetensors Engram reads, same-checkpoint DSpark loading, and bundled
`v41k.so` / `v41sk.so` / `v41q8.so` extensions inside the wheel.

> **Branch note (`main` vs `ds41-1214-opt`):**
> - **`main` (`v100/serve_ds41.sh`, `VLLM_V41_NATIVE=1`)** is end-to-end verified on the **`1017`** pack (`ds41-v100-20261209`, see table below). The **`1214`** `3.125 bpw` pack adds `+1.34 GiB/GPU` on Stage 0 and `+1.73 GiB/GPU` on Stage 1 over `1017` and has **not yet been end-to-end verified on `main`** (with `VLLM_V41_VISION=1` holding ~0.91 GiB on Stage 0 GPU VRAM, Stage 0 weights approach ~30.1 GiB; `VLLM_V41_VISION=0` or `--gpu-memory-utilization` tuning may be required on `main`).
> - **`ds41-1214-opt` (`VLLM_DS41_*` SM70 engine with host-streamed vision)** is the branch end-to-end verified on the **`1214`** `3.125 bpw` pack (see the [1214 model card](https://huggingface.co/philbert440/DeepSeek-V4.1-Flash-1214-EXL3-franken-v100) for full post-fix numbers).

- Model page: https://philtompkins.com/models/deepseek-v4.1-flash
- Checkpoint (1214, recommended): https://huggingface.co/philbert440/DeepSeek-V4.1-Flash-1214-EXL3-franken-v100
- Checkpoint (1017, verified on `main` / `ds41-v100-20261209`): https://huggingface.co/philbert440/DeepSeek-V4.1-Flash-1017-EXL3-franken-v100
- Upstream engine: https://github.com/1CatAI/1Cat-vLLM

## Exact base

| | |
|---|---|
| Upstream | 1Cat-vLLM `main` @ [`16d9cbf1c1e4`](https://github.com/1CatAI/1Cat-vLLM/commit/16d9cbf1c1e4) |
| EXL3 SM70 port | `csrc/sm70_turbomind/ops/exl3_moe_sm70.cu`, `vllm/models/deepseek_v41/moe_exl3.py`, `vllm/model_executor/layers/quantization/exl3.py` |
| Direct Engram IO | `csrc/gguf_shared_engram.h` + `deepseek_v41_engram_io.py` split-safetensors reader (`model-00047/48.safetensors`, zero 203 GB / 189 GiB repacking) and deterministic Engram hash auto-computation |
| Same-checkpoint DSpark | `vllm/config/speculative.py` resolves 3-layer `DSparkDeepseekV41ForCausalLM` directly from `deepseek_v41` checkpoints |
| Snapshot tags / branches | [`ds41-v100-20261209`](https://github.com/philbert440/deepseek-v4.1-v100/tree/ds41-v100-20261209) (`1Cat-vLLM` `main`), [`ds41-1214-opt`](https://github.com/philbert440/deepseek-v4.1-v100/tree/ds41-1214-opt) (`VLLM_DS41_*` 1214-verified SM70 branch), [`ds41-vision-20261025b`](https://github.com/philbert440/deepseek-v4.1-v100/tree/ds41-vision-20261025b) |

## Hardware

- **GPUs:** 8x V100-32GB (256 GiB total VRAM; 16 GB V100s do not fit all 40 EXL3 layers). Verified on 8x V100-SXM2-32GB in two NVLink quads (PP2 x TP4, cut at layer 20, one pipeline stage per quad); PCIe-only and mixed SXM2+PCIe 8x V100 rigs have been reported working with the launcher flags below ([#15](https://github.com/philbert440/deepseek-v4.1-v100/issues/15)).
  On `main` (`VLLM_V41_KV_SHARD=1`), the verified `1017` pack holds ~28.8 GiB of weights per GPU on PP0 and ~27.7 GiB plus the DSpark drafter on PP1, leaving 2.26 to 3.59 GiB per GPU for a 2,308,835-token KV pool (2.20x concurrency at 1,048,576 context) in pure GPU VRAM. On `ds41-1214-opt` (host-streamed vision), the `1214` `3.125 bpw` pack loads 27.81 GiB on PP0 and leaves a 1,114,537-token eager GPU KV pool (1.06x at 1M).
- **Host RAM:** 256 GiB minimum; 314–384 GiB comfortably caches the 189 GiB (203 GB) Engram tables (`model-00047` / `model-00048`) in OS page cache; 512–768+ GiB additionally enables large host-RAM KV prefix cache offloading (`DS41_KV_OFFLOAD_GB`).
- **Disk:**
  - `1214` pack: **231.8 GB (`215.9 GiB`)** for the EXL3 pack + **203.1 GB (`189.1 GiB`)** for the two official `1214` Engram shards (**~435 GB / ~405 GiB** total on NVMe).
  - `1017` pack: **218.6 GB (`203.6 GiB`)** for the EXL3 pack + **203.1 GB (`189.1 GiB`)** for the two official `1017` Engram shards (**~422 GB / ~393 GiB** total on NVMe).
- **Software:** CUDA 12.8 (CUDA 13 dropped Volta), Python 3.12, torch 2.10 cu128. Prebuilt wheel targets glibc >= 2.39 (Ubuntu 24.04 / Debian 13); build from source on older distros.

### System RAM Tiers & Low-RAM Setup

All GPU-side optimizations (EXL3 kernels, FP8 dense paths, DSpark, CUDA graphs, KV sharding) work at **zero extra host RAM**. To avoid host-RAM OOMs or `RuntimeError: Direct I/O run sharing` during checkpoint load on hosts with less than ~400 GiB RAM ([#15](https://github.com/philbert440/deepseek-v4.1-v100/issues/15)), `v100/serve_ds41.sh` defaults to `--load-format safetensors --safetensors-load-strategy lazy`:

| System RAM | Loader (`v100/serve_ds41.sh` defaults) | Engram (`189 GiB` / `203 GB`) | Host-RAM KV Offload (`DS41_KV_OFFLOAD_GB`) | Notes |
|---|---|---|---|---|
| **~256 GiB** (e.g. 251 GiB usable, [#10](https://github.com/philbert440/deepseek-v4.1-v100/issues/10)) | `safetensors` + `lazy` (default) | OS page cache / NVMe streaming (do not pin resident unless >=245 GiB free) | `0` (disabled) | Put `DS41_ENGRAM_DIR` on fast NVMe; cap ZFS ARC (`zfs_arc_max`) if using ZFS so ARC does not starve workers |
| **300–384 GiB** (e.g. 314 GiB, [#15](https://github.com/philbert440/deepseek-v4.1-v100/issues/15)) | `safetensors` + `lazy` (default — **do not** use `eager`) | Fits in OS page cache or resident RAM (~208 GiB) | `0` (or `16`–`32` only if >340 GiB free) | Lazy loading avoids eager-load OOM & Direct-I/O rank errors (measured `25.3 GiB` peak host RSS on `ds41-1214-opt` with `lazy` + non-resident Engram) |
| **512–768+ GiB** | `safetensors` + `lazy` (default) | Fully resident in RAM (pin to NUMA node 0 only if node 0 alone has >=256 GiB) | `64`–`96` (`--kv-offloading-size 96`, experimental on `main`) | `--kv-offloading-size` is split across all 8 workers (`12 GiB`/GPU at 96 GiB → ~9–10M tokens of host-RAM KV prefix cache) |

If invoking `vllm.entrypoints.openai.api_server` directly instead of `v100/serve_ds41.sh`, always include:

```bash
--load-format safetensors --safetensors-load-strategy lazy
```

### Other Hardware Variations (PCIe / Mixed V100s, Single-NUMA, ZFS)

- **PCIe-only or mixed SXM2 + PCIe 8x V100 rigs (reported in [#15](https://github.com/philbert440/deepseek-v4.1-v100/issues/15)):**
  - Set `export DS41_ALLOW_PCIE=1` so preflight warns instead of refusing non-NVLink stages.
  - `DS41_CUSTOM_ALL_REDUCE=auto` (default) automatically switches to `--disable-custom-all-reduce` (PyNCCL) whenever a TP4 stage lacks full NVLink P2P; override with `DS41_CUSTOM_ALL_REDUCE=0` or `1`.
  - Group the 4 fastest/NVLink-connected GPUs together in `DS41_GPUS_A` and the remaining 4 in `DS41_GPUS_C` (prefer putting SXM2/NVLink peers in the same TP4 stage rather than splitting them across stages).
  - If PCIe P2P hangs on a motherboard without ACS disabled, users have reported setting `export NCCL_P2P_DISABLE=1` resolves it (not locally tested here).
- **GPU clock & power limits:** `v100/serve_ds41.sh` queries each selected GPU's own `clocks.max.sm` instead of hardcoding `1530 MHz`, so mixed SXM2 (`1530 MHz`), V100-PCIe (`1380 MHz`), and V100S-PCIe (`1597 MHz`) cards lock cleanly (and never touches GPUs outside `DS41_GPUS_A`/`DS41_GPUS_C` or under `--dry-run`). On power-capped cards (e.g. 180W / 1425 MHz, [#10](https://github.com/philbert440/deepseek-v4.1-v100/issues/10)) or containers without passwordless sudo, set `export DS41_GPU_SM_CLOCK=1425` or `export DS41_HOST_TUNING=0`.
- **Single-NUMA hosts (Threadripper PRO / 1P EPYC, [#10](https://github.com/philbert440/deepseek-v4.1-v100/issues/10)):** `serve_ds41.sh` auto-detects per-GPU NUMA nodes from sysfs and binds all workers to node `0` (override with `DS41_NUMA_NODES=off` to disable `--numa-bind`).
- **ZFS / NVMe storage:** If Engram shards live on ZFS, put `DS41_ENGRAM_DIR` on a dataset with `recordsize=16K` (matching random 256-byte row preads) and cap `zfs_arc_max` (e.g. 32–64 GiB) on <=384 GiB hosts so ARC does not evict model pages.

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

## Model download (`DeepSeek-V4.1-Flash-1214`)

```bash
hf download philbert440/DeepSeek-V4.1-Flash-1214-EXL3-franken-v100 --local-dir ds41-1214-franken-v100
hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --revision 1589ebaad349c28fa53ee02584ff0b48c1728522 \
  model-00047-of-00048.safetensors model-00048-of-00048.safetensors \
  --local-dir ds41-1214-franken-v100
DS41_MODEL=$PWD/ds41-1214-franken-v100 v100/verify_engram.sh
```

The pack holds the 40/40 calibrated EXL3 routed experts (`3.125 bpw`: `L00–L04` `K=4` Tech2wild, `L05–L17` & `L23–L39` `K=3` nixlab, `L18–L22` `K=3` diffbot — zero 2-bit layers) and all official `1214` dense, vision, and DSpark tensors. The two Engram shards are unmodified and read directly from `model-00047-of-00048.safetensors` and `model-00048-of-00048.safetensors` without repacking.

> **1214 Engram shards required:** Always download `model-00047/48` from `deepseek-ai/DeepSeek-V4.1-Flash-1214` — do **not** reuse `1017` Engram shards with `1214`. `v100/verify_engram.sh` defaults to verifying `1214` digests (`DS41_ENGRAM_VERSION=1214`) and writes `.sha256-ok` sidecars that `v100/serve_ds41.sh` enforces at preflight (set `DS41_ENGRAM_VERSION=1017` when serving the `1017` pack).

## Launch

```bash
cp v100/ds41.env.example ds41.env   # edit DS41_MODEL, DS41_PYTHON, DS41_GPUS_A / DS41_GPUS_C
source ds41.env
v100/serve_ds41.sh --dry-run --strict   # pre-flight check (GPUs, NVLink quads, shards, port, CLI args)
v100/serve_ds41.sh                      # detached tmux session; pass --foreground to stay attached
./v100/smoke.py http://127.0.0.1:$DS41_PORT
```

[`v100/serve_ds41.sh`](v100/serve_ds41.sh) runs PP2 x TP4 cut at layer 20, `--load-format safetensors --safetensors-load-strategy lazy`, `--max-model-len 1048576`, `--max-num-batched-tokens 1024`, `--gpu-memory-utilization 0.95`, `VLLM_V41_NATIVE=1`, `VLLM_V41_BATCH=1`, `VLLM_V41_KV_SHARD=1`, `VLLM_V41_SESSION_PREFIX=1`, `VLLM_V41_VISION=1`, and DSpark k=5 (`FULL_DECODE_ONLY` CUDA graphs). NUMA worker node bindings are auto-detected per GPU from sysfs (`DS41_NUMA_NODES=off` disables `--numa-bind`). With passwordless sudo, the launcher sets CPU governor to `performance` and locks each V100 to its supported max SM clock (`DS41_GPU_SM_CLOCK=auto`, or `DS41_HOST_TUNING=0` to skip both).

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
- Tech2wild, nixlab, and diffbot for the `1214` calibrated EXL3 expert packs (`3.125 bpw`).
- 0xSero, HeNryous and the sudoingX lineage, and Mia-AiLab for the `1017` EXL3 expert packs.
- DeepSeek for DeepSeek-V4.1-Flash and the reference inference implementation.

## License

Apache-2.0, as upstream: see [LICENSE](LICENSE). Vendored components keep their own licenses and notices.
