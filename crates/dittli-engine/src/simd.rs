//! Four-lane f32 vectors: wasm simd128 in the browser build, SSE2 natively, scalar otherwise.

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod imp {
    use core::arch::wasm32::*;
    #[derive(Clone, Copy)]
    pub struct F4(pub v128);
    impl F4 {
        #[inline(always)]
        pub fn splat(v: f32) -> F4 {
            F4(f32x4_splat(v))
        }
        #[inline(always)]
        pub fn load(s: &[f32]) -> F4 {
            assert!(s.len() >= 4);
            F4(unsafe { v128_load(s.as_ptr() as *const v128) })
        }
        /// # Safety
        /// `p[..4]` must be readable.
        #[inline(always)]
        pub unsafe fn loadp(p: *const f32) -> F4 {
            F4(v128_load(p as *const v128))
        }
        /// # Safety
        /// `p[..4]` must be writable.
        #[inline(always)]
        pub unsafe fn storep(self, p: *mut f32) {
            v128_store(p as *mut v128, self.0)
        }
        /// # Safety
        /// `*p` must be readable.
        #[inline(always)]
        pub unsafe fn splatp(p: *const f32) -> F4 {
            F4(v128_load32_splat(p as *const u32))
        }
        #[inline(always)]
        pub fn store(self, s: &mut [f32]) {
            assert!(s.len() >= 4);
            unsafe { v128_store(s.as_mut_ptr() as *mut v128, self.0) }
        }
        #[inline(always)]
        pub fn add(self, o: F4) -> F4 {
            F4(f32x4_add(self.0, o.0))
        }
        #[inline(always)]
        pub fn sub(self, o: F4) -> F4 {
            F4(f32x4_sub(self.0, o.0))
        }
        #[inline(always)]
        pub fn mul(self, o: F4) -> F4 {
            F4(f32x4_mul(self.0, o.0))
        }
        #[inline(always)]
        pub fn round(self) -> F4 {
            F4(f32x4_nearest(self.0))
        }
        #[inline(always)]
        pub fn abs(self) -> F4 {
            F4(f32x4_abs(self.0))
        }
        /// lanes where self > o take a, others b
        #[inline(always)]
        pub fn gt_select(self, o: F4, a: F4, b: F4) -> F4 {
            F4(v128_bitselect(a.0, b.0, f32x4_gt(self.0, o.0)))
        }
        #[inline(always)]
        pub fn hsum(self) -> f32 {
            f32x4_extract_lane::<0>(self.0)
                + f32x4_extract_lane::<1>(self.0)
                + (f32x4_extract_lane::<2>(self.0) + f32x4_extract_lane::<3>(self.0))
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod imp {
    use core::arch::x86_64::*;
    #[derive(Clone, Copy)]
    pub struct F4(pub __m128);
    impl F4 {
        #[inline(always)]
        pub fn splat(v: f32) -> F4 {
            F4(unsafe { _mm_set1_ps(v) })
        }
        #[inline(always)]
        pub fn load(s: &[f32]) -> F4 {
            assert!(s.len() >= 4);
            F4(unsafe { _mm_loadu_ps(s.as_ptr()) })
        }
        /// # Safety
        /// `p[..4]` must be readable.
        #[inline(always)]
        pub unsafe fn loadp(p: *const f32) -> F4 {
            F4(_mm_loadu_ps(p))
        }
        /// # Safety
        /// `p[..4]` must be writable.
        #[inline(always)]
        pub unsafe fn storep(self, p: *mut f32) {
            _mm_storeu_ps(p, self.0)
        }
        /// # Safety
        /// `*p` must be readable.
        #[inline(always)]
        pub unsafe fn splatp(p: *const f32) -> F4 {
            F4(_mm_set1_ps(*p))
        }
        #[inline(always)]
        pub fn store(self, s: &mut [f32]) {
            assert!(s.len() >= 4);
            unsafe { _mm_storeu_ps(s.as_mut_ptr(), self.0) }
        }
        #[inline(always)]
        pub fn add(self, o: F4) -> F4 {
            F4(unsafe { _mm_add_ps(self.0, o.0) })
        }
        #[inline(always)]
        pub fn sub(self, o: F4) -> F4 {
            F4(unsafe { _mm_sub_ps(self.0, o.0) })
        }
        #[inline(always)]
        pub fn mul(self, o: F4) -> F4 {
            F4(unsafe { _mm_mul_ps(self.0, o.0) })
        }
        #[inline(always)]
        pub fn round(self) -> F4 {
            F4(unsafe { _mm_cvtepi32_ps(_mm_cvtps_epi32(self.0)) })
        }
        #[inline(always)]
        pub fn abs(self) -> F4 {
            F4(unsafe { _mm_andnot_ps(_mm_set1_ps(-0.0), self.0) })
        }
        #[inline(always)]
        pub fn gt_select(self, o: F4, a: F4, b: F4) -> F4 {
            unsafe {
                let m = _mm_cmpgt_ps(self.0, o.0);
                F4(_mm_or_ps(_mm_and_ps(m, a.0), _mm_andnot_ps(m, b.0)))
            }
        }
        #[inline(always)]
        pub fn hsum(self) -> f32 {
            let mut a = [0f32; 4];
            self.store(&mut a);
            (a[0] + a[1]) + (a[2] + a[3])
        }
    }
}

#[cfg(not(any(
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
)))]
mod imp {
    #[derive(Clone, Copy)]
    pub struct F4(pub [f32; 4]);
    impl F4 {
        #[inline(always)]
        pub fn splat(v: f32) -> F4 {
            F4([v; 4])
        }
        #[inline(always)]
        pub fn load(s: &[f32]) -> F4 {
            F4([s[0], s[1], s[2], s[3]])
        }
        /// # Safety
        /// `p[..4]` must be readable.
        #[inline(always)]
        pub unsafe fn loadp(p: *const f32) -> F4 {
            F4([*p, *p.add(1), *p.add(2), *p.add(3)])
        }
        /// # Safety
        /// `p[..4]` must be writable.
        #[inline(always)]
        pub unsafe fn storep(self, p: *mut f32) {
            for i in 0..4 {
                *p.add(i) = self.0[i];
            }
        }
        /// # Safety
        /// `*p` must be readable.
        #[inline(always)]
        pub unsafe fn splatp(p: *const f32) -> F4 {
            F4([*p; 4])
        }
        #[inline(always)]
        pub fn store(self, s: &mut [f32]) {
            s[..4].copy_from_slice(&self.0)
        }
        #[inline(always)]
        fn map2(self, o: F4, f: impl Fn(f32, f32) -> f32) -> F4 {
            F4([
                f(self.0[0], o.0[0]),
                f(self.0[1], o.0[1]),
                f(self.0[2], o.0[2]),
                f(self.0[3], o.0[3]),
            ])
        }
        #[inline(always)]
        pub fn add(self, o: F4) -> F4 {
            self.map2(o, |a, b| a + b)
        }
        #[inline(always)]
        pub fn sub(self, o: F4) -> F4 {
            self.map2(o, |a, b| a - b)
        }
        #[inline(always)]
        pub fn mul(self, o: F4) -> F4 {
            self.map2(o, |a, b| a * b)
        }
        #[inline(always)]
        pub fn round(self) -> F4 {
            F4(self.0.map(|v| v.round_ties_even()))
        }
        #[inline(always)]
        pub fn abs(self) -> F4 {
            F4(self.0.map(f32::abs))
        }
        #[inline(always)]
        pub fn gt_select(self, o: F4, a: F4, b: F4) -> F4 {
            let mut r = [0f32; 4];
            for i in 0..4 {
                r[i] = if self.0[i] > o.0[i] { a.0[i] } else { b.0[i] };
            }
            F4(r)
        }
        #[inline(always)]
        pub fn hsum(self) -> f32 {
            (self.0[0] + self.0[1]) + (self.0[2] + self.0[3])
        }
    }
}

pub use imp::F4;

impl F4 {
    /// self + a * b; fused where the relaxed-SIMD build lets the engine pick.
    #[cfg(not(any(
        all(target_arch = "wasm32", target_feature = "relaxed-simd"),
        all(target_arch = "x86_64", target_feature = "fma")
    )))]
    #[inline(always)]
    pub fn mul_add(self, a: F4, b: F4) -> F4 {
        self.add(a.mul(b))
    }
    // natively, an FMA build stands in for the relaxed-SIMD browser build in quality checks
    #[cfg(all(target_arch = "x86_64", target_feature = "fma"))]
    #[inline(always)]
    pub fn mul_add(self, a: F4, b: F4) -> F4 {
        F4(unsafe { core::arch::x86_64::_mm_fmadd_ps(a.0, b.0, self.0) })
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "relaxed-simd"))]
    #[inline(always)]
    pub fn mul_add(self, a: F4, b: F4) -> F4 {
        F4(core::arch::wasm32::f32x4_relaxed_madd(a.0, b.0, self.0))
    }
}

/// cos(2*pi*r) for any r, max error about 3e-7.
#[inline(always)]
pub fn cos_cycles(r: F4) -> F4 {
    let u = r.sub(r.round()).abs(); // [0, 0.5]
    let q = F4::splat(0.25);
    let flip = u.gt_select(q, F4::splat(-1.0), F4::splat(1.0));
    let v = u.gt_select(q, F4::splat(0.5).sub(u), u); // [0, 0.25]
    let x = v.mul(F4::splat(std::f32::consts::TAU));
    let x2 = x.mul(x);
    // Taylor series of cos to x^12 on [0, pi/2]
    let mut p = F4::splat(1.0 / 479_001_600.0);
    p = F4::splat(-1.0 / 3_628_800.0).mul_add(p, x2);
    p = F4::splat(1.0 / 40_320.0).mul_add(p, x2);
    p = F4::splat(-1.0 / 720.0).mul_add(p, x2);
    p = F4::splat(1.0 / 24.0).mul_add(p, x2);
    p = F4::splat(-0.5).mul_add(p, x2);
    p = F4::splat(1.0).mul_add(p, x2);
    p.mul(flip)
}

pub fn cos_cycles_scalar(r: f32) -> f32 {
    let mut a = [0f32; 4];
    cos_cycles(F4::splat(r)).store(&mut a);
    a[0]
}
