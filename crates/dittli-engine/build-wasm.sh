#!/usr/bin/env bash
# Builds the four WebAssembly variants of the engine into packages/tts-core/engine/:
#   dittli.wasm            simd128, single thread (works without cross-origin isolation)
#   dittli-relaxed.wasm    + relaxed SIMD (fused multiply-add where the CPU has it)
#   dittli-mt.wasm         + threads on shared memory (needs crossOriginIsolated)
#   dittli-mt-relaxed.wasm + both
# The threaded builds rebuild std with atomics; on stable that needs RUSTC_BOOTSTRAP and the
# rust-src component. The toolchain is pinned in rust-toolchain.toml and local paths are
# remapped, so CI can rebuild and compare against the committed files.
set -euo pipefail
cd "$(dirname "$0")"
T=wasm32-unknown-unknown
OUT=../../packages/tts-core/engine
mkdir -p "$OUT"
FEAT=${FEATURES:-}
CARGO_HOME=${CARGO_HOME:-$HOME/.cargo}
REMAP="--remap-path-prefix=$(rustc --print sysroot)=/rustc \
  --remap-path-prefix=$CARGO_HOME=/cargo --remap-path-prefix=$PWD=/dittli-engine"

build() { # name target-features [cargo args]
  local name=$1 features=$2
  shift 2
  RUSTFLAGS="-C target-feature=$features ${LINK:-} $REMAP" \
    cargo build --release --target $T --target-dir target/wasm-$name ${FEAT:+--features $FEAT} "$@"
  cp target/wasm-$name/$T/release/dittli_engine.wasm "$OUT/$name.wasm"
}

build dittli +simd128
build dittli-relaxed +simd128,+relaxed-simd

export RUSTC_BOOTSTRAP=1
LINK="-C link-arg=--shared-memory -C link-arg=--import-memory -C link-arg=--max-memory=1073741824 \
  -C link-arg=--export=__wasm_init_tls -C link-arg=--export=__tls_size \
  -C link-arg=--export=__tls_align -C link-arg=--export=__tls_base \
  -C link-arg=--export=__stack_pointer"
build dittli-mt +atomics,+bulk-memory,+simd128 -Z build-std=std,panic_abort
build dittli-mt-relaxed +atomics,+bulk-memory,+simd128,+relaxed-simd -Z build-std=std,panic_abort
ls -l "$OUT"
