//! `np.random`: where the random bits come from, and seeds.

use np::random::{
    BitGenerator, BitGeneratorState, Draw, Generator, LegacyState, MT19937, PCG64, PCG64DXSM,
    Philox, RandomState, SFC64, SeedSequence, default_rng,
};
use rustynumpy as np;

#[test]
fn bit_generators() {
    let t = test!(bit_generators);
    let mut mt19937 = MT19937::new(5).unwrap();
    let mut pcg64 = PCG64::new(5).unwrap();
    let mut dxsm = PCG64DXSM::new(5).unwrap();
    let mut philox = Philox::new(5).unwrap();
    let mut sfc64 = SFC64::new(5).unwrap();
    t.check(
        "(mt19937 := np.random.MT19937(5)).random_raw(3)",
        mt19937.random_raw(3),
    );
    t.check(
        "(pcg64 := np.random.PCG64(5)).random_raw(3)",
        pcg64.random_raw(3),
    );
    t.check(
        "(dxsm := np.random.PCG64DXSM(5)).random_raw(3)",
        dxsm.random_raw(3),
    );
    t.check(
        "(philox := np.random.Philox(5)).random_raw(3)",
        philox.random_raw(3),
    );
    t.check(
        "(sfc64 := np.random.SFC64(5)).random_raw((2, 2))",
        sfc64.random_raw((2, 2)),
    );
    t.check(
        "mt19937.random_raw()",
        mt19937.random_raw(()).map(|raw| raw as i64),
    );

    t.check(
        "mt19937.jumped().random_raw(3)",
        mt19937.jumped(()).random_raw(3),
    );
    t.check(
        "mt19937.jumped(3).random_raw(3)",
        mt19937.jumped(3).random_raw(3),
    );
    t.check(
        "pcg64.jumped().random_raw(3)",
        pcg64.jumped(()).random_raw(3),
    );
    t.check(
        "pcg64.jumped(7).random_raw(3)",
        pcg64.jumped(7).random_raw(3),
    );
    t.check("dxsm.jumped(2).random_raw(3)", dxsm.jumped(2).random_raw(3));
    t.check(
        "philox.jumped().random_raw(6)",
        philox.jumped(()).random_raw(6),
    );
    t.check(
        "philox.jumped(3).random_raw(6)",
        philox.jumped(3).random_raw(6),
    );
    pcg64.advance(1 << 100);
    t.check("pcg64.advance(2**100).random_raw(3)", pcg64.random_raw(3));
    pcg64.advance(-5);
    t.check("pcg64.advance(-5).random_raw(3)", pcg64.random_raw(3));
    dxsm.advance(12);
    t.check("dxsm.advance(12).random_raw(3)", dxsm.random_raw(3));
    philox.advance(1 << 70);
    t.check("philox.advance(2**70).random_raw(6)", philox.random_raw(6));

    t.check(
        "np.random.Philox(key=2**100 + 7).random_raw(5)",
        Philox::with_key((1 << 100) + 7).random_raw(5),
    );
    t.check(
        "np.random.Philox(7, counter=2**64 + 3).random_raw(5)",
        Philox::new(7)
            .unwrap()
            .with_counter([3, 1, 0, 0])
            .random_raw(5),
    );

    // One half of a number with 64 bits is left over in the state.
    let numbers = |bits: BitGenerator| {
        let mut rng = Generator::new(bits);
        let numbers = rng.integers(0..1000, Draw::new().size(3).dtype(np::uint32));
        (numbers, words(rng.bit_generator().state()))
    };
    let (result, state) = numbers(mt19937.into());
    t.check(
        "np.random.Generator(mt19937).integers(1000, size=3, dtype='u4')",
        result,
    );
    t.check(
        "[str(x) for x in (*mt19937.state['state']['key'], mt19937.state['state']['pos'])]",
        state,
    );
    let (result, state) = numbers(pcg64.into());
    t.check(
        "np.random.Generator(pcg64).integers(1000, size=3, dtype='u4')",
        result,
    );
    t.check(
        "[str(x) for x in (*pcg64.state['state'].values(), *list(pcg64.state.values())[2:])]",
        state,
    );
    let (result, state) = numbers(dxsm.into());
    t.check(
        "np.random.Generator(dxsm).integers(1000, size=3, dtype='u4')",
        result,
    );
    t.check(
        "[str(x) for x in (*dxsm.state['state'].values(), *list(dxsm.state.values())[2:])]",
        state,
    );
    let (result, state) = numbers(philox.into());
    t.check(
        "np.random.Generator(philox).integers(1000, size=3, dtype='u4')",
        result,
    );
    t.check(
        "[str(x) for x in (*philox.state['state']['counter'], *philox.state['state']['key'], \
         *philox.state['buffer'], *list(philox.state.values())[3:])]",
        state,
    );
    let (result, state) = numbers(sfc64.into());
    t.check(
        "np.random.Generator(sfc64).integers(1000, size=3, dtype='u4')",
        result,
    );
    t.check(
        "[str(x) for x in (*sfc64.state['state']['state'], *list(sfc64.state.values())[2:])]",
        state,
    );
}

/// All numbers of a state, in the order in which Python has them.
fn words(state: BitGeneratorState) -> Vec<String> {
    fn texts<T: ToString>(numbers: &[T]) -> Vec<String> {
        numbers.iter().map(T::to_string).collect()
    }
    let last = |has_uint32: bool, uinteger: u32| texts(&[u32::from(has_uint32), uinteger]);
    match state {
        BitGeneratorState::MT19937 { key, pos } => [texts(&key), texts(&[pos])].concat(),
        BitGeneratorState::PCG64 {
            state,
            inc,
            has_uint32,
            uinteger,
        }
        | BitGeneratorState::PCG64DXSM {
            state,
            inc,
            has_uint32,
            uinteger,
        } => [texts(&[state, inc]), last(has_uint32, uinteger)].concat(),
        BitGeneratorState::Philox {
            counter,
            key,
            buffer,
            buffer_pos,
            has_uint32,
            uinteger,
        } => [
            texts(&counter),
            texts(&key),
            texts(&buffer),
            texts(&[buffer_pos]),
            last(has_uint32, uinteger),
        ]
        .concat(),
        BitGeneratorState::SFC64 {
            state,
            has_uint32,
            uinteger,
        } => [texts(&state), last(has_uint32, uinteger)].concat(),
        _ => unreachable!(),
    }
}

#[test]
fn states() {
    let mut names = Vec::new();
    for mut bits in [
        BitGenerator::from(MT19937::new(1).unwrap()),
        PCG64::new(1).unwrap().into(),
        PCG64DXSM::new(1).unwrap().into(),
        Philox::new(1).unwrap().into(),
        SFC64::new(1).unwrap().into(),
    ] {
        names.push(bits.name());
        bits.random_raw(3).unwrap();
        let state = bits.state();
        let next = bits.random_raw(700).unwrap();
        bits.set_state(state.clone()).unwrap();
        assert_eq!(bits.state(), state);
        assert_eq!(bits.random_raw(700).unwrap(), next);
        let mut other = match bits.name() {
            "SFC64" => BitGenerator::from(PCG64::new(1).unwrap()),
            _ => SFC64::new(1).unwrap().into(),
        };
        let error = other.set_state(state).unwrap_err();
        assert!(error.message().starts_with("state must be for a "));
    }
    assert_eq!(names, ["MT19937", "PCG64", "PCG64DXSM", "Philox", "SFC64"]);

    let key = vec![0; 3];
    let mut mt19937 = MT19937::new(1).unwrap();
    let error = mt19937.set_state(BitGeneratorState::MT19937 { key, pos: 1 });
    assert_eq!(error.unwrap_err().message(), "state must be 624 longs");

    let mut old = RandomState::new(3).unwrap();
    old.standard_normal(()).unwrap();
    let state = old.get_state();
    assert!(state.has_gauss);
    let mut new = RandomState::new(4).unwrap();
    new.set_state(state).unwrap();
    assert_eq!(
        new.normal(0.0, 1.0, 5).unwrap(),
        old.normal(0.0, 1.0, 5).unwrap()
    );
    let state = Generator::new(SFC64::new(1).unwrap())
        .bit_generator()
        .state();
    let state = LegacyState {
        bit_generator: state,
        has_gauss: false,
        gauss: 0.0,
    };
    assert!(new.set_state(state).is_err());
}

#[test]
fn seeds() {
    let t = test!(seeds);
    let sequence = |entropy: &str| SeedSequence::new(entropy).unwrap();
    let root = SeedSequence::new(42).unwrap();
    t.check(
        "(root := np.random.SeedSequence(42)).generate_state(8)",
        root.generate_state(8, ()),
    );
    t.check(
        "root.generate_state(5, np.uint64)",
        root.generate_state(5, np::uint64),
    );
    t.check("root.pool", np::array(root.pool()));
    t.fails("root.generate_state(5, 'i4')", root.generate_state(5, "i4"));
    let state = |sequence: np::Result<SeedSequence>| sequence?.generate_state(8, ());
    t.check(
        "np.random.SeedSequence(0).generate_state(8)",
        state(SeedSequence::new(0)),
    );
    t.check(
        "np.random.SeedSequence([1, 2**33, 3]).generate_state(8)",
        state(SeedSequence::new([1, 1i64 << 33, 3])),
    );
    t.check(
        "np.random.SeedSequence(2**127 + 5).generate_state(8)",
        state(SeedSequence::new((1u128 << 127) + 5)),
    );
    t.check(
        "np.random.SeedSequence(['0x1234567890abcdef1234']).generate_state(8)",
        sequence("0x1234567890abcdef1234").generate_state(8, ()),
    );
    t.check(
        "np.random.SeedSequence(['123456789012345678901234567890']).generate_state(8)",
        sequence("123456789012345678901234567890").generate_state(8, ()),
    );
    t.check(
        "np.random.SeedSequence([]).generate_state(8)",
        state(SeedSequence::new(Vec::<u32>::new())),
    );
    t.check(
        "np.random.SeedSequence(42, spawn_key=(3, 2**40), pool_size=8).generate_state(8)",
        state(
            root.with_spawn_key([3, 1i64 << 40])
                .and_then(|s| s.with_pool_size(8)),
        ),
    );
    t.fails(
        "np.random.SeedSequence(42, pool_size=3)",
        root.with_pool_size(3),
    );
    t.fails("np.random.SeedSequence(-1)", SeedSequence::new(-1));
    t.fails_with(
        "np.random.SeedSequence([[1, 2], [3, 4]])",
        SeedSequence::new([[1, 2], [3, 4]]),
        "TypeError: SeedSequence does not accept nested sequences.",
    );
    t.fails("np.random.SeedSequence(1.5)", SeedSequence::new(1.5));

    let mut parent = root.clone();
    let first = parent.spawn(2).unwrap();
    let second = parent.spawn(2).unwrap();
    t.check(
        "(first := root.spawn(2))[1].generate_state(8)",
        first[1].generate_state(8, ()),
    );
    t.check(
        "(second := root.spawn(2))[0].generate_state(8)",
        second[0].generate_state(8, ()),
    );
    t.check(
        "first[1].spawn(1)[0].generate_state(8)",
        first[1].clone().spawn(1).unwrap()[0].generate_state(8, ()),
    );
    t.check("root.n_children_spawned", parent.n_children_spawned());
    t.check("list(second[0].spawn_key)", integers(second[0].spawn_key()));
    assert_eq!(
        root.with_n_children_spawned(2).unwrap().spawn(2).unwrap(),
        second
    );
    assert!(parent.spawn(-1).is_err());

    let mut rng = default_rng([5, 6]).unwrap();
    t.check(
        "(r := np.random.default_rng([5, 6])).random(3)",
        rng.random(3),
    );
    let mut children = rng.spawn(2).unwrap();
    t.check("(c := r.spawn(2))[0].random(3)", children[0].random(3));
    t.check("c[1].random(3)", children[1].random(3));
    let mut grandchild = children[1].spawn(1).unwrap().remove(0);
    t.check("c[1].spawn(1)[0].random(3)", grandchild.random(3));
    t.check("r.random(3)", rng.random(3));
    t.check(
        "np.random.default_rng(np.random.SeedSequence(9)).random(3)",
        default_rng(SeedSequence::new(9).unwrap())
            .unwrap()
            .random(3),
    );
    t.fails("np.random.default_rng(-5)", default_rng(-5));
    let mut keyed = Generator::new(Philox::with_key(1));
    assert_eq!(
        keyed.spawn(1).unwrap_err().message(),
        "The underlying SeedSequence does not implement spawning."
    );
    assert_ne!(
        default_rng(()).unwrap().random(3).unwrap(),
        default_rng(()).unwrap().random(3).unwrap()
    );
}

fn integers(numbers: &[u32]) -> Vec<usize> {
    numbers.iter().map(|&number| number as usize).collect()
}
