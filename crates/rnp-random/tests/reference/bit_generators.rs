//! Bit generators: seeding, streams, jumping, advancing and the C interface.

use crate::fixtures::{digest, list};
use rnp_random::seed_sequence::entropy_from_str;
use rnp_random::{
    BitGen, CBitGen, Generator, Mt19937, Pcg64, Pcg64Dxsm, Philox, SeedSequence, SeedableBitGen,
    Sfc64,
};

/// What the tests need to know about a bit generator.
trait Reference: SeedableBitGen + Clone {
    /// The contents of the attribute `state` in a fixed order.
    fn state_words(&self) -> Vec<u64>;

    fn jumped_by(&self, _jumps: u32) -> Self {
        unimplemented!()
    }

    /// `delta` is an integer of up to 256 bits.
    fn advance_by(&mut self, _delta: [u64; 4]) {
        unimplemented!()
    }
}

impl Reference for Mt19937 {
    fn state_words(&self) -> Vec<u64> {
        let key = self.key.iter().map(|&k| k.into());
        key.chain([self.pos as u64]).collect()
    }

    fn jumped_by(&self, jumps: u32) -> Mt19937 {
        self.jumped(jumps as isize)
    }
}

macro_rules! pcg64_reference {
    ($name:ident) => {
        impl Reference for $name {
            fn state_words(&self) -> Vec<u64> {
                let halves = |v: u128| [(v >> 64) as u64, v as u64];
                let buffer = [self.has_uint32 as u64, self.uinteger.into()];
                [halves(self.state), halves(self.inc), buffer].concat()
            }

            fn jumped_by(&self, jumps: u32) -> $name {
                self.jumped(jumps.into())
            }

            fn advance_by(&mut self, delta: [u64; 4]) {
                self.advance((delta[1] as u128) << 64 | delta[0] as u128);
            }
        }
    };
}

pcg64_reference!(Pcg64);
pcg64_reference!(Pcg64Dxsm);

impl Reference for Philox {
    fn state_words(&self) -> Vec<u64> {
        let mut words = [&self.counter[..], &self.key, &self.buffer].concat();
        words.extend([
            self.buffer_pos as u64,
            self.has_uint32 as u64,
            self.uinteger.into(),
        ]);
        words
    }

    fn jumped_by(&self, jumps: u32) -> Philox {
        self.jumped(jumps.into())
    }

    fn advance_by(&mut self, delta: [u64; 4]) {
        self.advance(delta);
    }
}

impl Reference for Sfc64 {
    fn state_words(&self) -> Vec<u64> {
        let mut words = self.state.to_vec();
        words.extend([self.has_uint32 as u64, self.uinteger.into()]);
        words
    }
}

/// Alternates between the functions to exercise their buffers.
fn mixed_draws<B: BitGen + ?Sized>(bitgen: &mut B) -> Vec<u64> {
    let mut words = Vec::new();
    for _ in 0..400 {
        words.push(bitgen.next_u32().into());
        words.push(bitgen.next_u64());
        words.push(bitgen.next_u32().into());
        words.push(bitgen.next_u32().into());
        words.push(bitgen.next_f64().to_bits());
    }
    words
}

fn stream<B: Reference>(fields: &[&str]) -> B {
    let [_, seed, op, arg, _] = *fields else {
        panic!("malformed line {fields:?}")
    };
    // Integers of any size, as in SeedSequence([a, b, ...]).
    let words: Vec<Vec<u32>> = seed
        .split(',')
        .map(|v| entropy_from_str(v).unwrap())
        .collect();
    let mut bitgen = B::from_seed_sequence(&SeedSequence::new(words.concat()));
    match op {
        "seed" => bitgen,
        "jumped" => {
            let arg = list::<u32>(arg);
            bitgen.next_u32();
            for _ in 0..arg[0] {
                bitgen.next_raw();
            }
            bitgen.jumped_by(arg[1])
        }
        "advance" => {
            let mut delta = [0; 4];
            for (i, word) in entropy_from_str(arg).unwrap().into_iter().enumerate() {
                delta[i / 2] |= (word as u64) << (i % 2 * 32);
            }
            bitgen.next_u32();
            bitgen.advance_by(delta);
            bitgen
        }
        _ => panic!("unknown operation {op}"),
    }
}

fn check_stream<B: Reference>(line: &str, mut bitgen: B) {
    // The generator behind the C interface must not differ from the original.
    let mut foreign = bitgen.clone();
    // SAFETY: `foreign` outlives `c` and is not used otherwise meanwhile.
    let mut c = unsafe { CBitGen::from_generator(&raw mut foreign) };

    let mut words = bitgen.state_words();
    let drawn = mixed_draws(&mut bitgen);
    assert_eq!(drawn, mixed_draws(&mut c), "{line}");
    assert_eq!(bitgen.state_words(), foreign.state_words(), "{line}");
    words.extend(drawn);
    words.extend(bitgen.state_words());
    assert_eq!(digest(words), line.rsplit(' ').next().unwrap(), "{line}");
}

#[test]
fn streams() {
    for line in include_str!("../data/streams.txt").lines() {
        let fields: Vec<&str> = line.split(' ').collect();
        let seed = fields[1];
        match (fields[0], fields[2]) {
            ("mt19937", "legacy") => {
                check_stream(line, Mt19937::with_legacy_seed(seed.parse().unwrap()));
            }
            ("mt19937", op @ ("legacy_array" | "legacy_range")) => {
                let key = match op {
                    "legacy_array" => list(seed),
                    _ => (0..seed.parse().unwrap()).collect(),
                };
                let mut bitgen = Mt19937::new(0);
                bitgen.legacy_seed_by_array(&key).unwrap();
                check_stream(line, bitgen);
            }
            ("mt19937", _) => check_stream(line, stream::<Mt19937>(&fields)),
            ("pcg64", _) => check_stream(line, stream::<Pcg64>(&fields)),
            ("pcg64dxsm", _) => check_stream(line, stream::<Pcg64Dxsm>(&fields)),
            ("philox", _) => check_stream(line, stream::<Philox>(&fields)),
            ("sfc64", _) => check_stream(line, stream::<Sfc64>(&fields)),
            _ => panic!("unknown line {line}"),
        }
    }
}

#[test]
fn seed_sequences() {
    let words = |text: &str| -> Vec<u32> {
        let ints = text.split(',').filter(|&v| v != "-");
        ints.flat_map(|v| entropy_from_str(v).unwrap()).collect()
    };
    for line in include_str!("../data/seed_sequences.txt").lines() {
        let fields: Vec<&str> = line.split(' ').collect();
        let pool_size = fields[2].parse().unwrap();
        let seq = SeedSequence::with_options(words(fields[0]), words(fields[1]), pool_size, 0);
        let seq = seq.unwrap();
        assert_eq!(seq.pool(), list::<u32>(fields[3]), "{line}");
        for (i, n) in [1, 8, 101].into_iter().enumerate() {
            let state = seq.generate_state_u32(n).into_iter().map(u64::from);
            assert_eq!(digest(state), fields[4 + i], "{line}");
            assert_eq!(digest(seq.generate_state_u64(n)), fields[7 + i], "{line}");
        }
    }
}

/// `numpy/random/tests/test_direct.py`: `Base.test_raw`, `test_uniform_double`
/// and `test_uniform_float`.
fn upstream_data<B: SeedableBitGen>(files: [&str; 2]) {
    for text in files {
        let mut numbers = text.lines().map(|line| {
            let (_, hex) = line.split_once(", 0x").unwrap();
            u64::from_str_radix(hex, 16).unwrap()
        });
        let seed = SeedSequence::new(numbers.next().unwrap());
        let data: Vec<u64> = numbers.collect();
        assert_eq!(data.len(), 1000);

        let mut bitgen = B::from_seed_sequence(&seed);
        let raw: Vec<u64> = data.iter().map(|_| bitgen.next_raw()).collect();
        assert_eq!(raw, data);

        let unit = 1.0 / (1u64 << 53) as f64;
        let (doubles, singles): (Vec<f64>, Vec<u32>) = if B::NAME == Mt19937::NAME {
            // Two outputs of 32 bits make a double.
            let pairs = data.as_chunks::<2>().0.iter();
            let double = |[a, b]: &[u64; 2]| ((a >> 5 << 26) + (b >> 6)) as f64 * unit;
            (
                pairs.map(double).collect(),
                data.iter().map(|&v| v as u32).collect(),
            )
        } else {
            // The lower half of an output is used first.
            let halves = data.iter().flat_map(|&v| [v as u32, (v >> 32) as u32]);
            let double = |&v: &u64| (v >> 11) as f64 * unit;
            (data.iter().map(double).collect(), halves.collect())
        };
        let mut rng = Generator::new(B::from_seed_sequence(&seed));
        assert_eq!(rng.random(doubles.len()), doubles);

        let singles: Vec<f32> = singles
            .iter()
            .map(|&v| (v >> 8) as f32 / (1 << 24) as f32)
            .collect();
        let mut rng = Generator::new(B::from_seed_sequence(&seed));
        assert_eq!(rng.random_f32(singles.len()), singles);
    }
}

macro_rules! upstream_data {
    ($($test:ident: $type:ty = $name:literal;)+) => {$(
        #[test]
        fn $test() {
            upstream_data::<$type>([
                include_str!(concat!("../data/", $name, "-testset-1.csv")),
                include_str!(concat!("../data/", $name, "-testset-2.csv")),
            ]);
        }
    )+};
}

upstream_data! {
    mt19937_upstream: Mt19937 = "mt19937";
    pcg64_upstream: Pcg64 = "pcg64";
    pcg64dxsm_upstream: Pcg64Dxsm = "pcg64dxsm";
    philox_upstream: Philox = "philox";
    sfc64_upstream: Sfc64 = "sfc64";
}
