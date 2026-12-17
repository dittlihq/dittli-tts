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

impl Weights {
    pub fn parse(buf: &[u8]) -> Result<Weights, String> {
        if buf.len() < 8 {
            return Err("weights: truncated".into());
        }
        let n = u64::from_le_bytes(buf[0..8].try_into().unwrap()) as usize;
        let header = &buf[8..8 + n];
        let data = &buf[8 + n..];
        let mut sc = Scan { s: header, i: 0 };
        let mut tensors = HashMap::new();
        sc.eat(b'{')?;
        loop {
            let name = sc.string()?;
            sc.eat(b':')?;
            if name == "__metadata__" {
                sc.skip_value()?;
            } else {
                sc.eat(b'{')?;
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
                let raw = &data[offs[0]..offs[1]];
                let values: Vec<f32> = match dtype.as_str() {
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
                };
                tensors.insert(
                    name,
                    Tensor {
                        shape,
                        data: values,
                    },
                );
            }
            if sc.peek() == b',' {
                sc.i += 1;
            } else {
                sc.eat(b'}')?;
                break;
            }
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
