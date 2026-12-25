//! Bit sources that play recorded streams back the way NumPy's generators would.

use rustynumpy_random::BitSource;
use rustynumpy_testkit::golden_records;
use rustynumpy_testkit::raw::{self, Value};

/// The recorded streams.
pub struct Streams {
    pub pcg: Vec<u64>,
    mt: Vec<u32>,
    script: Vec<u64>,
}

impl Streams {
    pub fn load() -> Self {
        let records = golden_records!("dist_streams");
        let find = |name: &str| records.iter().find(|r| r["src"] == name).expect("stream");
        Streams {
            pcg: raw::vec(&find("pcg")["raw"]),
            mt: raw::vec(&find("mt")["raw"]),
            script: raw::vec(&find("script")["raw"]),
        }
    }

    /// The source a record names, at the position where the record starts.
    pub fn source(&self, record: &Value) -> Source<'_> {
        let pos = record["at"].as_u64().expect("at") as usize;
        match record["src"].as_str().expect("src") {
            "pcg" => Source::Pcg { raw: &self.pcg, pos, half: None },
            "mt" => Source::Mt { raw: &self.mt, pos },
            "script" => Source::Script { words: &self.script, pos },
            other => panic!("unknown source {other}"),
        }
    }
}

pub enum Source<'a> {
    /// PCG64: one 64-bit draw serves two 32-bit ones, low half first.
    Pcg { raw: &'a [u64], pos: usize, half: Option<u32> },
    /// MT19937: two 32-bit draws make a `u64` or a double.
    Mt { raw: &'a [u32], pos: usize },
    /// The generator's `ScriptBitGenerator`: one word per call, starting over at the end.
    Script { words: &'a [u64], pos: usize },
}

impl Source<'_> {
    /// Raw values consumed since the start of the record, and whether half a value is left.
    pub fn used(&self, record: &Value) -> (u64, bool) {
        let (pos, half) = match self {
            Source::Pcg { pos, half, .. } => (*pos, half.is_some()),
            Source::Mt { pos, .. } | Source::Script { pos, .. } => (*pos, false),
        };
        (pos as u64 - record["at"].as_u64().unwrap(), half)
    }
}

fn double(word: u64) -> f64 {
    (word >> 11) as f64 * (1.0 / 9007199254740992.0)
}

impl BitSource for Source<'_> {
    fn next_u64(&mut self) -> u64 {
        match self {
            Source::Pcg { raw, pos, .. } => {
                *pos += 1;
                raw[*pos - 1]
            }
            Source::Mt { .. } => {
                let high = self.next_u32() as u64;
                high << 32 | self.next_u32() as u64
            }
            Source::Script { words, pos } => {
                *pos += 1;
                words[(*pos - 1) % words.len()]
            }
        }
    }
    fn next_u32(&mut self) -> u32 {
        match self {
            Source::Pcg { raw, pos, half } => half.take().unwrap_or_else(|| {
                *pos += 1;
                *half = Some((raw[*pos - 1] >> 32) as u32);
                raw[*pos - 1] as u32
            }),
            Source::Mt { raw, pos } => {
                *pos += 1;
                raw[*pos - 1]
            }
            Source::Script { .. } => self.next_u64() as u32,
        }
    }
    fn next_double(&mut self) -> f64 {
        match self {
            Source::Mt { .. } => {
                let a = self.next_u32() >> 5;
                let b = self.next_u32() >> 6;
                (a as f64 * 67108864.0 + b as f64) / 9007199254740992.0
            }
            _ => double(self.next_u64()),
        }
    }
    fn next_raw(&mut self) -> u64 {
        match self {
            Source::Mt { .. } => self.next_u32() as u64,
            _ => self.next_u64(),
        }
    }
}
