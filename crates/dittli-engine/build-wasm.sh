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

st() { # name extra-target-features
  RUSTFLAGS="-C target-feature=+simd128$2 $REMAP" \
    cargo build --release --target $T --target-dir target/wasm-$1 ${FEAT:+--features $FEAT}
  cp target/wasm-$1/$T/release/dittli_engine.wasm "$OUT/$1.wasm"
}

mt() {
  RUSTC_BOOTSTRAP=1 RUSTFLAGS="-C target-feature=+atomics,+bulk-memory,+simd128$2 \
    -C link-arg=--shared-memory -C link-arg=--import-memory \
    -C link-arg=--max-memory=1073741824 \
    -C link-arg=--export=__wasm_init_tls -C link-arg=--export=__tls_size \
    -C link-arg=--export=__tls_align -C link-arg=--export=__tls_base \
    -C link-arg=--export=__stack_pointer $REMAP" \
    cargo build --release --target $T --target-dir target/wasm-$1 ${FEAT:+--features $FEAT} \
    -Z build-std=std,panic_abort
  cp target/wasm-$1/$T/release/dittli_engine.wasm "$OUT/$1.wasm"
}

st dittli ""
st dittli-relaxed ",+relaxed-simd"
mt dittli-mt ""
mt dittli-mt-relaxed ",+relaxed-simd"
ls -l "$OUT"
