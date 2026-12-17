//! C ABI for the WebAssembly build (no wasm-bindgen): the host copies weights and inputs into
//! buffers from `kitten_alloc`, calls `kitten_load` once and `kitten_synthesize` per run, then
//! reads the waveform and durations from the returned pointers.

use crate::model::{Model, Output, Rng};
use crate::weights::Weights;
use std::cell::RefCell;

#[cfg(feature = "profile")]
#[link(wasm_import_module = "env")]
extern "C" {
    fn kitten_mark(p: *const u8, n: usize);
}

fn mark(_name: &str, _v: &[f32]) {
    #[cfg(feature = "profile")]
    unsafe {
        kitten_mark(_name.as_ptr(), _name.len())
    }
}

thread_local! {
    static MODEL: RefCell<Option<Model>> = const { RefCell::new(None) };
    static OUT: RefCell<Option<Output>> = const { RefCell::new(None) };
}

#[no_mangle]
pub extern "C" fn kitten_alloc(n: usize) -> *mut u8 {
    let mut v = Vec::<u8>::with_capacity(n.max(1));
    let p = v.as_mut_ptr();
    std::mem::forget(v);
    p
}

/// # Safety
/// `p` and `n` must come from one `kitten_alloc(n)` call.
#[no_mangle]
pub unsafe extern "C" fn kitten_free(p: *mut u8, n: usize) {
    drop(Vec::from_raw_parts(p, 0, n.max(1)));
}

/// Parses the weight file at `p[..n]`. Returns 0, or -1 on a malformed file.
///
/// # Safety
/// `p[..n]` must be readable.
#[no_mangle]
pub unsafe extern "C" fn kitten_load(p: *const u8, n: usize) -> i32 {
    let buf = std::slice::from_raw_parts(p, n);
    match Weights::parse(buf) {
        Ok(w) => {
            MODEL.with(|m| *m.borrow_mut() = Some(Model::new(w)));
            0
        }
        Err(_) => -1,
    }
}

/// Synthesises `tokens[..n]` with `style[..256]`. `seed` 0 turns the source noise off.
/// Returns the number of samples, or -1 when no model is loaded.
///
/// # Safety
/// `tokens[..n]` and `style[..256]` must be readable.
#[no_mangle]
pub unsafe extern "C" fn kitten_synthesize(
    tokens: *const u32,
    n: usize,
    style: *const f32,
    speed: f32,
    seed: u32,
) -> i32 {
    let tokens: Vec<usize> = std::slice::from_raw_parts(tokens, n)
        .iter()
        .map(|&t| t as usize)
        .collect();
    let style = std::slice::from_raw_parts(style, 256);
    MODEL.with(|m| {
        let m = m.borrow();
        let Some(model) = m.as_ref() else { return -1 };
        let mut rng = Rng::new(seed as u64);
        let out = model.synthesize(
            &tokens,
            style,
            speed,
            if seed == 0 { None } else { Some(&mut rng) },
            &mut mark,
        );
        let len = out.wav.len() as i32;
        OUT.with(|o| *o.borrow_mut() = Some(out));
        len
    })
}

#[no_mangle]
pub extern "C" fn kitten_wav() -> *const f32 {
    OUT.with(|o| {
        o.borrow()
            .as_ref()
            .map_or(std::ptr::null(), |o| o.wav.as_ptr())
    })
}

#[no_mangle]
pub extern "C" fn kitten_durations() -> *const u32 {
    OUT.with(|o| {
        o.borrow()
            .as_ref()
            .map_or(std::ptr::null(), |o| o.durations.as_ptr())
    })
}

/// Parks a helper thread in the `par_for` pool; never returns. The host calls it from each extra
/// worker after it set the worker's stack pointer and TLS block.
#[cfg(target_feature = "atomics")]
#[no_mangle]
pub extern "C" fn kitten_worker() {
    crate::par::worker_loop()
}

/// Threads that take part in `par_for`: 1 for the single-thread build.
#[no_mangle]
pub extern "C" fn kitten_threads() -> u32 {
    crate::par::threads() as u32
}

#[no_mangle]
pub extern "C" fn kitten_tile_count() -> u32 {
    crate::ops::CONV_TILES.len() as u32
}

/// Selects the convolution register tile; the host times each on the device and keeps the best.
#[no_mangle]
pub extern "C" fn kitten_set_tile(i: u32) {
    crate::ops::set_conv_tile(i as usize)
}
