#!/usr/bin/env bash
# Split CUDA compiler wrapper for PolyStrata on Intel Mac + macuda:
#   1. Device-compile <.cu> -> sm_86 fatbin using Docker (nvidia/cuda:13.0.3-devel-ubuntu24.04, --network=none).
#   2. Host-compile <.cu> -> Mach-O <.o> using toolchain/llvm clang++ --cuda-host-only, embedding the fatbin.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${MACUDA_REPO_ROOT:-$(cd "$SCRIPT_DIR/.." && pwd)}"
PROJECT_ROOT="${MACUDA_PROJECT_ROOT:-$(cd "$REPO_ROOT/.." && pwd)}"

# The vendored macuda shim (third_party/intel-mac-cuda) and the CUDA headers tools/build_macuda_shim.sh fetched into it;
# cmake/backends/macuda.cmake passes both, and the C++ compiler, explicitly
SHIM_ROOT="${MACUDA_SHIM_ROOT:-$REPO_ROOT/third_party/intel-mac-cuda/vendor/macuda/cuda-shim}"
CUDA_PATH="${MACUDA_CUDA_PATH:-$SHIM_ROOT/cuda-13}"
CLANG="${MACUDA_CLANG:-$PROJECT_ROOT/toolchain/llvm/bin/clang++}"
ARCH="${MACUDA_ARCH:-sm_86}"
CUDA_IMAGE="${MACUDA_CUDA_IMAGE:-nvidia/cuda:13.0.3-devel-ubuntu24.04}"
DOCKER_BIN="${MACUDA_DOCKER:-$(command -v docker || echo /Applications/Docker.app/Contents/Resources/bin/docker)}"
CONTAINER_NAME="${MACUDA_NVCC_CONTAINER:-polystrata-nvcc-daemon}"
WORK_ROOT="${MACUDA_WORK_ROOT:-/tmp/polystrata-nvcc}"

if [ ! -x "$CLANG" ]; then
  echo "macuda_nvcc.sh: clang++ not found at $CLANG" >&2
  exit 1
fi

src=""
out=""
std="-std=c++17"
host_opt="-O2"
dep_flags=()
host_flags=()
nvcc_extra=()
raw_inc=()
raw_isys=()
defs=()

next_kind=""
for arg in "$@"; do
  if [ -n "$next_kind" ]; then
    case "$next_kind" in
      -o) out="$arg" ;;
      -I) raw_inc+=("$arg") ;;
      -isystem) raw_isys+=("$arg") ;;
      -D) defs+=("-D$arg") ;;
      -U) defs+=("-U$arg") ;;
      -MF) dep_flags+=("-MF" "$arg") ;;
      -MT) dep_flags+=("-MT" "$arg") ;;
      -MQ) dep_flags+=("-MQ" "$arg") ;;
      -include) host_flags+=("-include" "$arg") ;;
    esac
    next_kind=""
    continue
  fi

  case "$arg" in
    *.cu)
      src="$arg"
      ;;
    -o|-I|-isystem|-D|-U|-MF|-MT|-MQ|-include)
      next_kind="$arg"
      ;;
    -I*)
      raw_inc+=("${arg#-I}")
      ;;
    -D*|-U*)
      defs+=("$arg")
      ;;
    -std=*)
      std="$arg"
      ;;
    -O0|-O1|-O2|-O3|-Os|-Ofast)
      host_opt="$arg"
      ;;
    -MD|-MMD|-MP)
      dep_flags+=("$arg")
      ;;
    -g|-fPIC|-fvisibility=*|-fno-exceptions|-fno-rtti|-pthread|-DNDEBUG)
      host_flags+=("$arg")
      ;;
    -mavx|-mavx2|-mfma|-mf16c|-mbmi|-mbmi2|-mpopcnt|-march=*|-mtune=*)
      host_flags+=("$arg")
      ;;
    -W*)
      host_flags+=("$arg")
      ;;
    -use_fast_math|--use_fast_math|--expt-relaxed-constexpr|--extended-lambda|-lineinfo|--ptxas-options=*|-Xptxas=*|--maxrregcount=*)
      nvcc_extra+=("$arg")
      ;;
    -Xcompiler=*)
      host_flags+=("${arg#-Xcompiler=}")
      ;;
    *)
      # Ignore unrecognized CUDA-only flags or pass generic compile options safely
      case "$arg" in
        -x|-c|--cuda-host-only|-gencode|-arch=*) ;;
        *) host_flags+=("$arg") ;;
      esac
      ;;
  esac
done

if [ -z "$src" ] || [ -z "$out" ]; then
  echo "Usage: macuda_nvcc.sh <src.cu> -o <out.o> [flags...]" >&2
  exit 2
fi

# Canonicalize source path when possible
if [ -f "$src" ]; then
  src_abs="$(cd "$(dirname "$src")" && pwd)/$(basename "$src")"
else
  src_abs="$src"
fi

case "$src_abs" in
  "$REPO_ROOT"/*)
    rel_src="${src_abs#$REPO_ROOT/}"
    dev_src="/work/repo/$rel_src"
    ;;
  *)
    echo "macuda_nvcc.sh: source must live inside $REPO_ROOT (got $src_abs)" >&2
    exit 1
    ;;
esac

out_dir="$(dirname "$out")"
mkdir -p "$out_dir" "$WORK_ROOT/repo" "$WORK_ROOT/fatbins"

out_key="$(printf '%s' "$out" | shasum -a 256 | cut -c1-16)"
fatbin_name="${out_key}_$(basename "$src_abs" .cu).fatbin"
fatbin_host="$WORK_ROOT/fatbins/$fatbin_name"
fatbin_dev="/work/fatbins/$fatbin_name"

# Build include lists for both host and device
host_inc=()
dev_inc=()
for inc in ${raw_inc[@]+"${raw_inc[@]}"}; do
  [ -z "$inc" ] && continue
  host_inc+=("-I$inc")
  inc_abs="$inc"
  if [ -d "$inc" ]; then
    inc_abs="$(cd "$inc" && pwd)"
  fi
  case "$inc_abs" in
    "$REPO_ROOT"/*)
      dev_inc+=("-I/work/repo/${inc_abs#$REPO_ROOT/}")
      ;;
    "$REPO_ROOT")
      dev_inc+=("-I/work/repo")
      ;;
  esac
done

for inc in ${raw_isys[@]+"${raw_isys[@]}"}; do
  [ -z "$inc" ] && continue
  host_inc+=("-isystem" "$inc")
  inc_abs="$inc"
  if [ -d "$inc" ]; then
    inc_abs="$(cd "$inc" && pwd)"
  fi
  case "$inc_abs" in
    "$REPO_ROOT"/*)
      dev_inc+=("-isystem" "/work/repo/${inc_abs#$REPO_ROOT/}")
      ;;
  esac
done

# Acquire lightweight directory lock for repo sync + daemon check
acquire_lock() {
  local lockdir="$WORK_ROOT/.sync.lock"
  local tries=0
  while ! mkdir "$lockdir" 2>/dev/null; do
    tries=$((tries + 1))
    if [ "$tries" -gt 1200 ]; then
      # Stale lock fallback after 60s
      rm -rf "$lockdir"
    fi
    sleep 0.05
  done
}

release_lock() {
  rmdir "$WORK_ROOT/.sync.lock" 2>/dev/null || true
}

ensure_synced_and_container() {
  acquire_lock
  trap release_lock EXIT RETURN

  # Fast incremental sync of engine/ excluding build dirs and artifacts
  mkdir -p "$WORK_ROOT/repo/engine"
  rsync -rt --delete \
    --exclude='build/' \
    --exclude='build*/' \
    --exclude='*.o' \
    --exclude='*.a' \
    --exclude='*.fatbin' \
    "$REPO_ROOT/engine/" "$WORK_ROOT/repo/engine/"

  if [ ! -x "$DOCKER_BIN" ]; then
    echo "macuda_nvcc.sh: docker not found at $DOCKER_BIN" >&2
    exit 1
  fi

  local running=""
  running="$("$DOCKER_BIN" inspect -f '{{.State.Running}}' "$CONTAINER_NAME" 2>/dev/null || true)"
  if [ "$running" != "true" ]; then
    "$DOCKER_BIN" rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true
    "$DOCKER_BIN" run -d \
      --name "$CONTAINER_NAME" \
      --network=none \
      --platform linux/amd64 \
      -v "$WORK_ROOT:/work" \
      "$CUDA_IMAGE" \
      sleep infinity >/dev/null
  fi
  release_lock
  trap - EXIT RETURN
}

# Filter host compiler defines away from nvcc if needed, keep standard -D flags
dev_defs=()
for d in ${defs[@]+"${defs[@]}"}; do
  case "$d" in
    -D_ALLOW_UNSUPPORTED_LIBCPP) ;;
    *) dev_defs+=("$d") ;;
  esac
done

arch_num="${ARCH#sm_}"
arch_num="${arch_num%a}"
nvcc_args=(
  --fatbin
  --no-compress
  -gencode "arch=compute_${arch_num},code=${ARCH}"
  --extended-lambda
  --expt-relaxed-constexpr
  "$std"
)
if [ "${#nvcc_extra[@]}" -gt 0 ]; then
  nvcc_args+=("${nvcc_extra[@]}")
fi

if [ "${MACUDA_REUSE_FATBIN:-0}" = "1" ] && [ -s "$fatbin_host" ]; then
  :
else
  ensure_synced_and_container
  "$DOCKER_BIN" exec -u "$(id -u):$(id -g)" "$CONTAINER_NAME" \
    nvcc "${nvcc_args[@]}" ${dev_inc[@]+"${dev_inc[@]}"} ${dev_defs[@]+"${dev_defs[@]}"} -o "$fatbin_dev" "$dev_src"
fi

if [ ! -s "$fatbin_host" ]; then
  echo "macuda_nvcc.sh: expected fatbin $fatbin_host was not created" >&2
  exit 1
fi

SYSROOT="${MACUDA_SYSROOT:-$(xcrun --show-sdk-path 2>/dev/null || sh "$SHIM_ROOT/build/sdk.sh")}"

# Clang host-only CUDA compilation embedding the sm_86 fatbin
"$CLANG" \
  "$std" \
  "$host_opt" \
  -DNDEBUG \
  -isysroot "$SYSROOT" \
  -x cuda \
  --cuda-host-only \
  "--offload-arch=${ARCH}" \
  "--cuda-path=$CUDA_PATH" \
  -nocudalib \
  -Wno-unknown-cuda-version \
  -D_ALLOW_UNSUPPORTED_LIBCPP \
  "-I$SHIM_ROOT/compat-x86_64" \
  "-I$CUDA_PATH/include/cccl" \
  -include "$SHIM_ROOT/spike/tinycudart_compat.h" \
  ${host_inc[@]+"${host_inc[@]}"} \
  ${defs[@]+"${defs[@]}"} \
  ${host_flags[@]+"${host_flags[@]}"} \
  ${dep_flags[@]+"${dep_flags[@]}"} \
  -Xclang -fcuda-include-gpubinary \
  -Xclang "$fatbin_host" \
  -c "$src_abs" \
  -o "$out"
