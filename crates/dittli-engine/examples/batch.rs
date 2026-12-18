//! cargo run --release --example batch -- WEIGHTS JOBS OUT_DIR
//! JOBS: one job per line, `id<TAB>token ids<TAB>256 style floats`, space-separated numbers.
//! Writes OUT_DIR/<id>.f32 (raw little-endian samples) with the source noise on (seed 1).
use dittli_engine::{Model, Rng, Weights};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let model = Model::new(Weights::parse(&std::fs::read(&a[1]).unwrap()).unwrap());
    let jobs = std::fs::read_to_string(&a[2]).unwrap();
    std::fs::create_dir_all(&a[3]).unwrap();
    let mut rng = Rng::new(1);
    for line in jobs.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        let tokens: Vec<usize> = f[1].split(' ').map(|v| v.parse().unwrap()).collect();
        let style: Vec<f32> = f[2].split(' ').map(|v| v.parse().unwrap()).collect();
        let out = model.synthesize(&tokens, &style, 1.0, Some(&mut rng), &mut |_, _| {});
        let mut b: Vec<u8> = out.wav.iter().flat_map(|v| v.to_le_bytes()).collect();
        // durations follow the samples so the reader can trim the trailing pad token
        b.extend(out.durations.iter().flat_map(|d| d.to_le_bytes()));
        b.extend((out.durations.len() as u32).to_le_bytes());
        std::fs::write(format!("{}/{}.f32", a[3], f[0]), b).unwrap();
    }
}
