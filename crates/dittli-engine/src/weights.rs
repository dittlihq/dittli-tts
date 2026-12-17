//! Safetensors reader (the subset the exporter writes: F32, F16, I8, U8, little endian).

use std::collections::HashMap;

pub struct Tensor {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

pub struct Weights {
    pub tensors: HashMap<String, Tensor>,
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if man == 0 {
            sign
        } else {
            let mut e = 127 - 15 + 1;
            let mut m = man;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | ((e as u32) << 23) | ((m & 0x3ff) << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (man << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (man << 13)
    };
    f32::from_bits(bits)
}

/// Minimal JSON scanner for the safetensors header: {"name":{"dtype":"F32","shape":[..],"data_offsets":[a,b]},..}
struct Scan<'a> {
    s: &'a [u8],
    i: usize,
}

impl<'a> Scan<'a> {
    fn ws(&mut self) {
        while self.i < self.s.len() && (self.s[self.i] as char).is_ascii_whitespace() {
            self.i += 1;
        }
    }
    fn eat(&mut self, c: u8) -> Result<(), String> {
        self.ws();
        if self.s.get(self.i) == Some(&c) {
            self.i += 1;
            Ok(())
        } else {
            Err(format!("header: expected '{}' at {}", c as char, self.i))
        }
    }
    fn peek(&mut self) -> u8 {
        self.ws();
        *self.s.get(self.i).unwrap_or(&0)
    }
    fn string(&mut self) -> Result<String, String> {
        self.eat(b'"')?;
        let mut out = Vec::new();
        while self.i < self.s.len() && self.s[self.i] != b'"' {
            if self.s[self.i] == b'\\' {
                self.i += 1;
            }
            out.push(self.s[self.i]);
            self.i += 1;
        }
        self.i += 1;
        String::from_utf8(out).map_err(|e| e.to_string())
    }
    fn number(&mut self) -> Result<usize, String> {
        self.ws();
        let st = self.i;
        while self.i < self.s.len() && self.s[self.i].is_ascii_digit() {
            self.i += 1;
        }
        std::str::from_utf8(&self.s[st..self.i])
            .unwrap()
            .parse()
            .map_err(|_| "header: number".to_string())
    }
    fn numbers(&mut self) -> Result<Vec<usize>, String> {
        self.eat(b'[')?;
        let mut v = Vec::new();
        if self.peek() == b']' {
            self.i += 1;
            return Ok(v);
        }
        loop {
            v.push(self.number()?);
            if self.peek() == b',' {
                self.i += 1;
            } else {
                self.eat(b']')?;
                return Ok(v);
            }
        }
    }
    fn skip_value(&mut self) -> Result<(), String> {
        match self.peek() {
            b'"' => self.string().map(|_| ()),
            b'{' => {
                self.i += 1;
                if self.peek() == b'}' {
                    self.i += 1;
                    return Ok(());
                }
                loop {
                    self.string()?;
                    self.eat(b':')?;
                    self.skip_value()?;
                    if self.peek() == b',' {
                        self.i += 1;
                    } else {
                        return self.eat(b'}');
                    }
                }
            }
            b'[' => self.numbers().map(|_| ()),
            _ => self.number().map(|_| ()),
        }
    }
}

fn to_f32(dtype: &str, raw: &[u8]) -> Result<Vec<f32>, String> {
    Ok(match dtype {
        "F32" => raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect(),
        "F16" => raw
            .chunks_exact(2)
            .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect(),
        "I8" => raw.iter().map(|&b| b as i8 as f32).collect(),
        "U8" => raw.iter().map(|&b| b as f32).collect(),
        d => return Err(format!("weights: dtype {d}")),
    })
}

/// Blockwise symmetric int4/int8 (see scripts/export_engine_weights.py) back to f32.
fn dequantize(spec: &str, q: &[u8], scales: &[f32]) -> Result<Tensor, String> {
    let bad = || format!("weights: quantization spec {spec}");
    let mut it = spec.split(':');
    let bits = match it.next() {
        Some("q4") => 4,
        Some("q8") => 8,
        _ => return Err(bad()),
    };
    let block: usize = it.next().and_then(|v| v.parse().ok()).ok_or_else(bad)?;
    let shape: Vec<usize> = it
        .next()
        .ok_or_else(bad)?
        .split('x')
        .map(|v| v.parse().map_err(|_| bad()))
        .collect::<Result<_, _>>()?;
    let n: usize = shape.iter().product();
    let stored = if bits == 4 { q.len() * 2 } else { q.len() };
    if block == 0 || stored < n || scales.len() * block < n {
        return Err(bad());
    }
    let mut data = Vec::with_capacity(n);
    for i in 0..n {
        let v = if bits == 4 {
            let b = q[i / 2];
            (if i % 2 == 0 { b & 15 } else { b >> 4 }) as i32 - 8
        } else {
            q[i] as i8 as i32
        };
        data.push(v as f32 * scales[i / block]);
    }
    Ok(Tensor { shape, data })
}

impl Weights {
    pub fn parse(buf: &[u8]) -> Result<Weights, String> {
        if buf.len() < 8 {
            return Err("weights: truncated".into());
        }
        let n = u64::from_le_bytes(buf[0..8].try_into().unwrap()) as usize;
        if buf.len() < 8 + n {
            return Err("weights: truncated header".into());
        }
        let header = &buf[8..8 + n];
        let data = &buf[8 + n..];
        let mut sc = Scan { s: header, i: 0 };
        let mut raw: HashMap<String, (String, Vec<usize>, &[u8])> = HashMap::new();
        let mut meta: HashMap<String, String> = HashMap::new();
        sc.eat(b'{')?;
        loop {
            let name = sc.string()?;
            sc.eat(b':')?;
            sc.eat(b'{')?;
            if name == "__metadata__" {
                if sc.peek() == b'}' {
                    sc.i += 1;
                } else {
                    loop {
                        let k = sc.string()?;
                        sc.eat(b':')?;
                        let v = sc.string()?;
                        meta.insert(k, v);
                        if sc.peek() == b',' {
                            sc.i += 1;
                        } else {
                            sc.eat(b'}')?;
                            break;
                        }
                    }
                }
            } else {
                let (mut dtype, mut shape, mut offs) = (String::new(), Vec::new(), Vec::new());
                loop {
                    let key = sc.string()?;
                    sc.eat(b':')?;
                    match key.as_str() {
                        "dtype" => dtype = sc.string()?,
                        "shape" => shape = sc.numbers()?,
                        "data_offsets" => offs = sc.numbers()?,
                        _ => sc.skip_value()?,
                    }
                    if sc.peek() == b',' {
                        sc.i += 1;
                    } else {
                        sc.eat(b'}')?;
                        break;
                    }
                }
                if offs.len() != 2 || offs[0] > offs[1] || offs[1] > data.len() {
                    return Err(format!("weights: offsets of {name}"));
                }
                raw.insert(name, (dtype, shape, &data[offs[0]..offs[1]]));
            }
            if sc.peek() == b',' {
                sc.i += 1;
            } else {
                sc.eat(b'}')?;
                break;
            }
        }
        let mut tensors = HashMap::new();
        for (name, spec) in &meta {
            if !(spec.starts_with("q4:") || spec.starts_with("q8:")) {
                continue;
            }
            let (Some(q), Some(s)) = (
                raw.remove(&format!("{name}.q")),
                raw.remove(&format!("{name}.s")),
            ) else {
                return Err(format!("weights: {name} lacks .q or .s"));
            };
            let scales = to_f32(&s.0, s.2)?;
            tensors.insert(name.clone(), dequantize(spec, q.2, &scales)?);
        }
        for (name, (dtype, shape, bytes)) in raw {
            let data = to_f32(&dtype, bytes)?;
            if data.len() != shape.iter().product::<usize>() {
                return Err(format!("weights: size of {name}"));
            }
            tensors.insert(name, Tensor { shape, data });
        }
        Ok(Weights { tensors })
    }

    pub fn get(&self, name: &str) -> &Tensor {
        self.tensors
            .get(name)
            .unwrap_or_else(|| panic!("missing weight {name}"))
    }

    pub fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }
}

#[cfg(test)]
mod tests {
    use super::dequantize;

    #[test]
    fn int4_nibbles_low_first_with_block_scales() {
        // values -8, 7, 0, 1 | -1, 2 in blocks of 4: scales 0.5 and 2
        let q: [u8; 3] = [15 << 4, 8 | (9 << 4), 7 | (10 << 4)];
        let t = dequantize("q4:4:2x3", &q, &[0.5, 2.0]).unwrap();
        assert_eq!(t.shape, vec![2, 3]);
        assert_eq!(t.data, vec![-4.0, 3.5, 0.0, 0.5, -2.0, 4.0]);
    }

    #[test]
    fn int8_and_bad_specs() {
        let t = dequantize("q8:2:3", &[0xff, 2, 0x80], &[1.0, 0.25]).unwrap();
        assert_eq!(t.data, vec![-1.0, 2.0, -32.0]);
        assert!(dequantize("q4:4:100", &[0; 2], &[1.0]).is_err());
        assert!(dequantize("q5:4:2", &[0; 2], &[1.0]).is_err());
    }
}
