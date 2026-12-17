//! cargo run --release --example bench -- WEIGHTS REF_FILE [OUT.f32]
use kitten_engine::{Model, Rng, Weights};
use std::time::Instant;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let t0 = Instant::now();
    let model = Model::new(Weights::parse(&std::fs::read(&a[1]).unwrap()).unwrap());
    println!("load {:?}", t0.elapsed());
    let r = Weights::parse(&std::fs::read(&a[2]).unwrap()).unwrap();
    let tokens: Vec<usize> = r.get("tokens").data.iter().map(|&v| v as usize).collect();
    let style = &r.get("style").data;
    let mut stages: Vec<(String, Instant)> = vec![];
    let t1 = Instant::now();
    let mut rng = Rng::new(1);
    let out = model.synthesize(&tokens, style, 1.0, Some(&mut rng), &mut |n, _| {
        stages.push((n.to_string(), Instant::now()))
    });
    let el = t1.elapsed();
    let mut prev = t1;
    for (n, t) in &stages {
        println!("  {n:18} {:>8.1} ms", (*t - prev).as_secs_f64() * 1e3);
        prev = *t;
    }
    let secs = out.wav.len() as f64 / 24000.0;
    println!(
        "{} tokens, {:.2} s audio in {:?}: RTF {:.3}",
        tokens.len(),
        secs,
        el,
        el.as_secs_f64() / secs
    );
    if let Some(p) = a.get(3) {
        let b: Vec<u8> = out.wav.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(p, b).unwrap();
    }
}
