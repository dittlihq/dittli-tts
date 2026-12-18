//! `par_for`: runs `f(0..n)` on the calling thread plus any helper threads.
//!
//! Built with the `atomics` target feature (the threaded WebAssembly build), helpers are other
//! instances of this module on the same shared memory, each parked in `worker_loop`. The caller
//! publishes a job, everyone claims indices from one counter tagged with the job's generation, and
//! the caller waits until all indices are done. Indices write disjoint outputs, so results do not
//! depend on how many threads ran. Without the feature, `par_for` is a plain loop.

/// A raw pointer that may be shared between the threads of one `par_for`, for writes to
/// disjoint parts of one buffer.
#[derive(Clone, Copy)]
pub struct Shared<T>(pub *mut T);
unsafe impl<T> Send for Shared<T> {}
unsafe impl<T> Sync for Shared<T> {}

impl<T> Shared<T> {
    pub fn new(s: &mut [T]) -> Self {
        Shared(s.as_mut_ptr())
    }
    /// # Safety
    /// `off..off + len` must lie in the buffer and no other thread may touch it meanwhile.
    #[allow(clippy::mut_from_ref)]
    #[inline(always)]
    pub unsafe fn slice(&self, off: usize, len: usize) -> &mut [T] {
        std::slice::from_raw_parts_mut(self.0.add(off), len)
    }
}

#[cfg(not(target_feature = "atomics"))]
#[inline]
pub fn par_for(n: usize, f: &(dyn Fn(usize) + Sync)) {
    for i in 0..n {
        f(i);
    }
}

#[cfg(not(target_feature = "atomics"))]
pub fn threads() -> usize {
    1
}

#[cfg(target_feature = "atomics")]
pub use pool::{par_for, threads, worker_loop};

#[cfg(target_feature = "atomics")]
mod pool {
    use core::arch::wasm32::{memory_atomic_notify, memory_atomic_wait32};
    use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering::SeqCst};

    static SEQ: AtomicU32 = AtomicU32::new(0); // job generation, helpers sleep on it
    static NEXT: AtomicU64 = AtomicU64::new(0); // generation << 32 | unclaimed indices
    static DONE: AtomicU32 = AtomicU32::new(0); // indices finished in the current job
    static COUNT: AtomicU32 = AtomicU32::new(0);
    static JOB: [AtomicUsize; 2] = [AtomicUsize::new(0), AtomicUsize::new(0)];
    static HELPERS: AtomicU32 = AtomicU32::new(0);
    // set while a job runs: a par_for inside a job item runs as a plain loop
    static IN_JOB: AtomicBool = AtomicBool::new(false);

    const SPIN: u32 = 1 << 14;

    pub fn threads() -> usize {
        1 + HELPERS.load(SeqCst) as usize
    }

    type Job = *const (dyn Fn(usize) + Sync);

    /// Claims and runs indices of job `gen` until none are left. `NEXT` holds the generation and
    /// the count of unclaimed indices, so a claim never depends on anything else read earlier: a
    /// successful claim proves job `gen` is still running, hence `JOB` still holds its closure.
    fn work(gen: u32, f: &(dyn Fn(usize) + Sync), n: u32) {
        loop {
            let cur = NEXT.load(SeqCst);
            let left = cur as u32;
            if (cur >> 32) as u32 != gen || left == 0 {
                return;
            }
            if NEXT
                .compare_exchange_weak(cur, cur - 1, SeqCst, SeqCst)
                .is_err()
            {
                continue;
            }
            f((left - 1) as usize);
            if DONE.fetch_add(1, SeqCst) + 1 == n {
                unsafe { memory_atomic_notify(DONE.as_ptr() as *mut i32, 1) };
            }
        }
    }

    pub fn par_for(n: usize, f: &(dyn Fn(usize) + Sync)) {
        if n <= 1 || HELPERS.load(SeqCst) == 0 || IN_JOB.load(SeqCst) {
            for i in 0..n {
                f(i);
            }
            return;
        }
        IN_JOB.store(true, SeqCst);
        let n32 = n as u32;
        let gen = SEQ.load(SeqCst).wrapping_add(1);
        // SAFETY: a fat pointer is two words; helpers rebuild it the same way, and use it only
        // while this call waits for the job to finish.
        let parts: [usize; 2] =
            unsafe { core::mem::transmute(f as *const (dyn Fn(usize) + Sync + '_)) };
        JOB[0].store(parts[0], SeqCst);
        JOB[1].store(parts[1], SeqCst);
        COUNT.store(n32, SeqCst);
        DONE.store(0, SeqCst);
        NEXT.store((gen as u64) << 32 | n32 as u64, SeqCst);
        SEQ.store(gen, SeqCst);
        unsafe { memory_atomic_notify(SEQ.as_ptr() as *mut i32, u32::MAX) };
        work(gen, f, n32);
        let mut spins = 0;
        loop {
            let d = DONE.load(SeqCst);
            if d >= n32 {
                break;
            }
            if spins < SPIN {
                spins += 1;
                core::hint::spin_loop();
            } else {
                unsafe { memory_atomic_wait32(DONE.as_ptr() as *mut i32, d as i32, 1_000_000) };
            }
        }
        IN_JOB.store(false, SeqCst);
    }

    /// Entry point of a helper thread; never returns.
    pub fn worker_loop() -> ! {
        HELPERS.fetch_add(1, SeqCst);
        let mut seen = SEQ.load(SeqCst);
        loop {
            let mut spins = 0;
            let gen = loop {
                let g = SEQ.load(SeqCst);
                if g != seen {
                    break g;
                }
                if spins < SPIN {
                    spins += 1;
                    core::hint::spin_loop();
                } else {
                    unsafe { memory_atomic_wait32(SEQ.as_ptr() as *mut i32, g as i32, -1) };
                }
            };
            seen = gen;
            let parts = [JOB[0].load(SeqCst), JOB[1].load(SeqCst)];
            let n = COUNT.load(SeqCst);
            // SAFETY: `work` runs `f` only after a claim tagged `gen` succeeded, which proves job
            // `gen` was still running when `parts` was read. A stale `n` only affects who sends
            // the final notify, and the caller's wait has a timeout.
            let f: Job = unsafe { core::mem::transmute(parts) };
            work(gen, unsafe { &*f }, n);
        }
    }
}
