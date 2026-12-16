#!/bin/bash
# Check the two official Engram shards against their published sha256 (default: 1214) and write the
# <shard>.sha256-ok sidecars. Reads DS41_ENGRAM_DIR (default: $DS41_MODEL) and optional
# DS41_ENGRAM_VERSION=1214|1017|auto (default: 1214). Takes a few minutes per 101.5 GB shard.
set -euo pipefail
dir=${DS41_ENGRAM_DIR:-${DS41_MODEL:?set DS41_ENGRAM_DIR or DS41_MODEL}}
ver=${DS41_ENGRAM_VERSION:-1214}

# deepseek-ai/DeepSeek-V4.1-Flash-1017 @ 1bae0e1088993b9b82de08f59de5be5a34e42170 (LFS sha256)
declare -A want_1017=(
  [model-00047-of-00048.safetensors]=76a05106ece259be83d1bfea0dcb54f23377864ee60fd321690f35e6698a2af5
  [model-00048-of-00048.safetensors]=9dc51433e195bc78b5ad846b68643cc0351d3b174e5e4309222d3b7402c83afd
)
# deepseek-ai/DeepSeek-V4.1-Flash-1214 @ 1589ebaad349c28fa53ee02584ff0b48c1728522 (LFS sha256)
declare -A want_1214=(
  [model-00047-of-00048.safetensors]=d2f2b00b1913d0c508acee1c04051c648ce9dcf4e0328702fc5f0ed4d14dc7bf
  [model-00048-of-00048.safetensors]=56f2a0e34e77d02ced3a9a25569283b1836dd0480faeb5c26811d9fdb70e9ead
)

shards=(model-00047-of-00048.safetensors model-00048-of-00048.safetensors)
declare -A got_hash=()
matched_ver=""
for s in "${shards[@]}"; do
  f="$dir/$s"
  [ -s "$f" ] || { echo "missing: $f" >&2; exit 1; }
  got=$(sha256sum "$(readlink -f "$f")" | cut -d' ' -f1)
  this_ver=""
  if [[ "$ver" == "1017" || "$ver" == "auto" ]] && [[ "$got" == "${want_1017[$s]}" ]]; then
    this_ver="1017"
  elif [[ "$ver" == "1214" || "$ver" == "auto" ]] && [[ "$got" == "${want_1214[$s]}" ]]; then
    this_ver="1214"
  else
    echo "MISMATCH: $s ($got; expected ${ver})" >&2
    exit 1
  fi
  if [[ -n "$matched_ver" && "$matched_ver" != "$this_ver" ]]; then
    echo "ERROR: mixed Engram revisions ($matched_ver vs $this_ver) in $dir — never mix 1017 and 1214 shards" >&2
    exit 1
  fi
  matched_ver="$this_ver"
  got_hash[$s]="$got"
  echo "ok ($this_ver): $s"
done

# Write sidecars only after both shards verify against the same revision.
for s in "${shards[@]}"; do
  echo "${got_hash[$s]}  $s  $matched_ver" > "$dir/$s.sha256-ok"
done
echo "Verified DeepSeek-V4.1-Flash-${matched_ver} Engram shards in $dir"
