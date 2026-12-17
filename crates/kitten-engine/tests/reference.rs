//! Per-block comparison against PyTorch dumps from scripts/dump_kitten_reference.py.
//! Set KITTEN_WEIGHTS (engine weight file) and KITTEN_REF_DIR (dump directory); skipped otherwise.

use kitten_engine::{Model, Weights};
use std::collections::HashMap;

fn check(case: &str, model: &Model, refdir: &str) {
    let buf = std::fs::read(format!("{refdir}/{case}.ref")).unwrap();
    let r = Weights::parse(&buf).unwrap();
    let tokens: Vec<usize> = r.get("tokens").data.iter().map(|&v| v as usize).collect();
    let style = &r.get("style").data;
    let mut got: HashMap<String, Vec<f32>> = HashMap::new();
    let out = model.synthesize(&tokens, style, 1.0, None, &mut |n, v| {
        got.insert(n.to_string(), v.to_vec());
    });
    let ref_pr: Vec<u32> = r.get("pr").data.iter().map(|&v| v as u32).collect();
    assert_eq!(out.durations, ref_pr, "{case}: durations");
    let mut names: Vec<_> = got.keys().cloned().collect();
    names.sort();
    let mut worst = 0f32;
    for n in names {
        let Some(want) = r.tensors.get(&n) else {
            continue;
        };
        let g = &got[&n];
        assert_eq!(g.len(), want.data.len(), "{case}/{n}: length");
        let scale = want
            .data
            .iter()
            .map(|v| v.abs())
            .fold(0f32, f32::max)
            .max(1e-6);
        let err = g
            .iter()
            .zip(&want.data)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max)
            / scale;
        println!("{case:8} {n:18} rel max err {err:.2e}");
        if !(n.starts_with("har") || n.starts_with("gen_") || n == "wav") {
            worst = worst.max(err);
        }
    }
    assert!(worst < 2e-3, "{case}: worst rel err {worst}");

    let src_err = got["har_source"]
        .iter()
        .zip(&r.get("har_source").data)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    assert!(src_err < 1e-2, "{case}: har_source {src_err}");

    // source spectrum: magnitudes everywhere, phase only where the bin carries energy
    let (har, want) = (&got["har"], &r.get("har").data);
    let frames = har.len() / 22;
    let mut mag_err = 0f32;
    let mut ph_err = 0f32;
    for k in 0..11 {
        for f in 0..frames {
            let (m, mw) = (har[k * frames + f], want[k * frames + f]);
            mag_err = mag_err.max((m - mw).abs());
            if mw > 1e-2 {
                let d = (har[(11 + k) * frames + f] - want[(11 + k) * frames + f]).abs();
                ph_err = ph_err.max(d.min(std::f32::consts::TAU - d));
            }
        }
    }
    println!("{case:8} har                mag abs err {mag_err:.2e}, phase err {ph_err:.2e} rad");
    assert!(mag_err < 2e-2 && ph_err < 0.1, "{case}: source spectrum");

    // generator on the reference's own decoder output and source spectrum
    let x = r.get("dec_decode3");
    let mut gen: HashMap<String, Vec<f32>> = HashMap::new();
    model.generator(
        x.data.clone(),
        x.shape[1],
        want,
        frames,
        &style[..128],
        &mut |n, v| {
            gen.insert(n.to_string(), v.to_vec());
        },
    );
    let mut names: Vec<_> = gen.keys().cloned().collect();
    names.sort();
    for n in names {
        let want = &r.get(&n).data;
        let scale = want.iter().map(|v| v.abs()).fold(0f32, f32::max).max(1e-6);
        let err = gen[&n]
            .iter()
            .zip(want)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max)
            / scale;
        println!("{case:8} gen-only {n:16} rel max err {err:.2e}");
        assert!(err < 2e-3, "{case}/{n}: generator");
    }
}

#[test]
fn matches_reference() {
    let (Ok(wpath), Ok(refdir)) = (
        std::env::var("KITTEN_WEIGHTS"),
        std::env::var("KITTEN_REF_DIR"),
    ) else {
        eprintln!("skipped: set KITTEN_WEIGHTS and KITTEN_REF_DIR");
        return;
    };
    let model = Model::new(Weights::parse(&std::fs::read(wpath).unwrap()).unwrap());
    for case in ["short", "random"] {
        check(case, &model, &refdir);
    }
}
