#!/usr/bin/env bash
# Builds the four WebAssembly variants of the engine into packages/tts-core/engine/:
#   kitten.wasm            simd128, single thread (works without cross-origin isolation)
#   kitten-relaxed.wasm    + relaxed SIMD (fused multiply-add where the CPU has it)
#   kitten-mt.wasm         + threads on shared memory (needs crossOriginIsolated)
#   kitten-mt-relaxed.wasm + both
# The threaded builds rebuild std with atomics; on stable that needs RUSTC_BOOTSTRAP and the
# rust-src component.
set -euo pipefail
cd "$(dirname "$0")"
T=wasm32-unknown-unknown
OUT=../../packages/tts-core/engine
mkdir -p "$OUT"
FEAT=${FEATURES:-}

st() { # name extra-target-features
  RUSTFLAGS="-C target-feature=+simd128$2" \
    cargo build --release --target $T --target-dir target/wasm-$1 ${FEAT:+--features $FEAT}
  cp target/wasm-$1/$T/release/kitten_engine.wasm "$OUT/$1.wasm"
}

mt() {
  RUSTC_BOOTSTRAP=1 RUSTFLAGS="-C target-feature=+atomics,+bulk-memory,+simd128$2 \
    -C link-arg=--shared-memory -C link-arg=--import-memory \
    -C link-arg=--max-memory=1073741824 \
    -C link-arg=--export=__wasm_init_tls -C link-arg=--export=__tls_size \
    -C link-arg=--export=__tls_align -C link-arg=--export=__tls_base \
    -C link-arg=--export=__stack_pointer" \
    cargo build --release --target $T --target-dir target/wasm-$1 ${FEAT:+--features $FEAT} \
    -Z build-std=std,panic_abort
  cp target/wasm-$1/$T/release/kitten_engine.wasm "$OUT/$1.wasm"
}

st kitten ""
st kitten-relaxed ",+relaxed-simd"
mt kitten-mt ""
mt kitten-mt-relaxed ",+relaxed-simd"
ls -l "$OUT"
