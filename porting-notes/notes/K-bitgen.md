# K-bitgen: notes of its authors

use rustynumpy_random::{BitSource, bitgen::*};   // BigInt and BigUint are re-exported from bitgen

GENERATORS: MT19937, PCG64, PCG64DXSM, Philox, SFC64. All are Clone + Debug + Send + Sync and implement BitSource + BitGenerator.
  T::new(seed: impl Into<Seed>) -> Result<T>
      Seed is built from any Rust integer, BigInt/BigUint, Vec/array/slice of them, SeedValue, SeedSequence, Arc<SeedSequence>, Arc<dyn ISeedSequence>, None or ().
      None and () mean OS entropy. A string is only valid inside a sequence.
  t.spawn(n: isize) -> Result<Vec<T>>
  t.jumped(jumps: impl Into<BigInt>) -> Result<T>      // not SFC64
  t.advance(delta: impl Into<BigInt>) -> Result<()>    // PCG64, PCG64DXSM, Philox; negative goes back; Philox counts blocks of 4, as NumPy does
  The inherent spawn/jumped/advance return the concrete type. Through `dyn BitGenerator` or a generic bound the trait versions apply (BigInt arguments, boxed results).
  MT19937::from_legacy_seed(impl Into<LegacySeed>) -> Result<MT19937>        // RandomState(seed)
  mt.legacy_seeding(impl Into<LegacySeed>) -> Result<()>                     // np.random.seed; clears seed_seq
  LegacySeed::{Os, Int(BigInt), Array(Vec<i64>)}; LegacySeed::from_array(&NdArray) applies NumPy's squeeze and casting rules.
      An ndarray with one element counts as the integer; a list of one integer does not: build LegacySeed::Array for lists.
  Philox::with_opts(&PhiloxOpts { seed: Seed, counter: Option<WideInt>, key: Option<WideInt> }), Philox::from_key_and_counter(key, counter)
      WideInt is built from any integer, or from [u64; N], Vec<u64>, &[u64] (least significant word first).

trait BitGenerator: BitSource + Any + Debug + Send + Sync   (object safe)
  name() -> &'static str
  seed_seq() -> Option<&Arc<dyn ISeedSequence>>        // None after a Philox key or legacy seeding
  set_seed_seq(Option<Arc<dyn ISeedSequence>>)         // for unpickling
  with_seed_seq(&self, Arc<dyn ISeedSequence>) -> Result<Box<dyn BitGenerator>>   // same type, new seed
  state() -> BitGeneratorState;  set_state(&BitGeneratorState) -> Result<()>
  clone_box(); spawn(isize); jumped(BigInt); advance(BigInt)   // AttributeError where NumPy lacks the method
  fill_raw(&mut [u64]);  random_raw(n) -> Vec<u64>     // use fill_raw to fill array memory
  benchmark(count, "uint64" | "double") -> Result<()>
  Box<dyn BitGenerator> is Clone and BitSource. `dyn BitGenerator` has downcast_ref::<T>() and downcast_mut::<T>().
bit_generator_by_name(name, seed) -> Result<Box<dyn BitGenerator>>

enum BitGeneratorState { MT19937(Mt19937State{key: Box<[u32;624]>, pos: usize}), PCG64(Pcg64State{state: u128, inc: u128, has_uint32: i32, uinteger: u32}),
  PCG64DXSM(Pcg64State), Philox(PhiloxState{counter: [u64;4], key: [u64;2], buffer: [u64;4], buffer_pos: usize, has_uint32, uinteger}),
  SFC64(Sfc64State{state: [u64;4], has_uint32, uinteger}) }   // non_exhaustive
  .bit_generator() -> &'static str is the "bit_generator" entry of the dict.
  Mt19937State::new(&[u32], pos: isize) -> Result<..> validates foreign data.

SEED SEQUENCES
  SeedSequence::new(impl Into<SeedValue>) -> Result, ::from_os(), ::with_opts(Option<SeedValue>, &SeedSequenceOpts{spawn_key: Vec<SeedValue>, pool_size: usize, n_children_spawned: u32}), ::from_state(&SeedSequenceState)
  .state() .entropy() .spawn_key() .pool() .pool_size() .n_children_spawned()
  .generate_state_u32(n), .generate_state_u64(n) -> Result<Vec<_>>;  .generate_state(n, &DType) -> Result<NdArray>
  .spawn(&self, n: isize) -> Result<Vec<SeedSequence>>     // the counter is atomic and shared by every generator holding the Arc
  Display and Debug give Python's repr. SeedSequence::clone() has its own counter; cloning a generator shares its sequence.
  trait ISeedSequence { generate_state_u32, generate_state_u64, spawn (default: TypeError) }; `dyn ISeedSequence` has downcast_ref::<SeedSequence>()
  struct SeedlessSeedSequence
  enum SeedValue { Int(BigInt), Str(String), Seq(Vec<SeedValue>) }: From integers, strings, vectors, arrays, slices; FromIterator; SeedValue::from_array(&NdArray)
  coerce_to_uint32_array(&SeedValue) -> Result<Vec<u32>>;  fill_os_random(&mut [u8]) -> Result<()>

Binding notes: raise 'seed must be integer' for floats (they have no conversion here). Convert the state dict, legacy state tuple and capsule/ctypes/cffi interfaces in the Python layer.

Known gaps (missing):
- Deliberate difference: MT19937 state positions outside 0..=624 give a ValueError with our own wording ('state position must be between 0 and 624, not N'). NumPy accepts them and reads out of bounds. A negative Philox buffer_pos cannot be expressed (usize).
- Deliberate difference: SeedSequence.spawn fails with OverflowError 'value too large to convert to uint32_t' when the child counter would pass 2**32 - 1. NumPy loops forever there.
- Not representable in the Rust types, so left to the Python layer: float seeds ('seed must be integer'), 'state must be a dict', the legacy MT19937 state tuple error, n_children_spawned outside u32, tuple versus list in the repr of entropy (sequences print as lists), and the lock, capsule, ctypes and cffi interfaces.
- SeedValue::from_array accepts only integer arrays (or empty ones). String, object and other non-numeric arrays, whose elements NumPy would convert one by one, give a TypeError with our own wording.
- random_raw(n) takes a count, not a shape, and returns Vec<u64>. Use fill_raw to fill an NdArray of any shape.
- Byte-swapped arrays as seeds depend on core's cast for swapped dtypes, which currently returns NotImplemented.
- The macOS, BSD, Windows and wasm entropy paths were not compiled: only the x86_64-linux target is installed.

Changed later:
BitGenerator::random_raw(n) now returns Result<Vec<u64>> instead of Vec<u64>. SeedValue::from_array also accepts str_ arrays. Seed converts from Arc<T> for every T: ISeedSequence, not only from Arc<SeedSequence>. BitGenerator::spawn (trait and inherent) fails with OverflowError for counts outside i32.

Known gaps (remaining):
- Integer arrays with swapped byte order as seeds (SeedValue::from_array, LegacySeed::from_array) still fail with NotImplemented, because core's cast does not support swapped dtypes at this commit. They should work once that cast is merged; I could not test it.
- SeedValue::from_array still refuses object, StringDType and timedelta64 arrays with a TypeError in our own wording. NumPy converts object and StringDType elements one by one, and accepts timedelta64 in ns or generic units. The Python layer can convert the elements first.
- The legacy seeding cast error prints dtypes through core's Debug, which is unfinished: it gives dtype('|S4'), dtype('|V4') and dtype('timedelta64') where NumPy gives dtype('S4'), dtype('V4') and dtype('<m8[ns]'). This belongs in core, so my tests check only the exception type for those dtypes.
- Deliberate differences, confirmed against real NumPy: MT19937 positions outside 0..=624 are a ValueError (NumPy reads out of bounds). SeedSequence.spawn past 2**32 - 1 children is an OverflowError (NumPy did not return within a 3 s CPU limit).
- Left to the Python layer, as the engineer reported: float seeds, 'state must be a dict', legacy state tuples, tuple versus list in the repr of entropy, shapes for random_raw, negative Philox buffer_pos, and the lock, capsule, ctypes and cffi interfaces.
- The entropy paths for Windows, macOS and FreeBSD now type-check (cargo +nightly check -Zbuild-std) but were never linked or run. For wasm32 rustynumpy-core itself does not compile; 32-bit targets are out of scope.
- The unchecked multiplication in core's c_strides, which the engineer reported, was not touched. This package checks sizes before it calls NdArray::zeros.
- The branch still contains the merge of F-text commit 7506e06, unmodified.
