//! Random iterators against a simple model: a list of the elements that belong to each position.
//!
//! NumPy cannot be asked here. It loses elements or reads uninitialised memory if a buffered
//! reduction starts or ends inside of a chunk, and does not know which axes a buffered
//! iterator has after `remove_multi_index`.

use std::collections::{BTreeMap, BTreeSet};

use rustynumpy_core::iter::{IterFlags, NdIter, NdIterOpts, OpFlags, reduction_axis};
use rustynumpy_core::{Casting, DType, NdArray, Order, Result, s};

/// Numbers from a seed (SplitMix64).
struct Rng(u64);

impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) % n as u64) as usize
    }
    fn chance(&mut self, percent: usize) -> bool {
        self.below(100) < percent
    }
    fn pick<T: Clone>(&mut self, items: &[T]) -> T {
        items[self.below(items.len())].clone()
    }
    /// Some order of `0..n`.
    fn order(&mut self, n: usize) -> Vec<usize> {
        let mut out: Vec<_> = (0..n).collect();
        (1..n).for_each(|i| out.swap(i, self.below(i + 1)));
        out
    }
}

/// Reads and writes an unsigned number or truth value of any byte order.
///
/// # Safety
/// The address of an element of this dtype.
unsafe fn load(p: *const u8, dtype: &DType) -> u64 {
    let mut bytes = [0; 8];
    let n = dtype.itemsize();
    unsafe { p.copy_to(bytes.as_mut_ptr(), n) };
    if !dtype.is_native() {
        bytes[..n].reverse();
    }
    u64::from_le_bytes(bytes)
}

/// # Safety
/// The address of an element of this dtype.
unsafe fn store(p: *mut u8, dtype: &DType, value: u64) {
    let mut bytes = value.to_le_bytes();
    let n = dtype.itemsize();
    if !dtype.is_native() {
        bytes[..n].reverse();
    }
    unsafe { p.copy_from(bytes.as_ptr(), n) };
}

/// What the elements of an operand have to be, by address.
struct Model {
    array: NdArray,
    values: BTreeMap<usize, u64>,
    /// Address of the element for each position of the iterator.
    places: Vec<usize>,
}

impl Model {
    fn element(&self, position: usize) -> u64 {
        self.values[&self.places[position]]
    }
    fn mask(&self) -> u64 {
        u64::MAX >> (64 - 8 * self.array.itemsize())
    }
    fn check(&self, seen: Option<&BTreeSet<usize>>, what: &str) {
        for (&p, &value) in &self.values {
            if seen.is_some_and(|seen| !seen.contains(&p)) {
                continue;
            }
            let p = std::ptr::with_exposed_provenance::<u8>(p);
            // SAFETY: the address of an element of the array, which is alive.
            assert_eq!(unsafe { load(p, self.array.dtype()) }, value, "{what}");
        }
    }
}

struct Setup {
    models: Vec<Model>,
    opts: NdIterOpts,
    /// Index in C order for each position.
    indices: Vec<isize>,
    size: usize,
}

/// An array with random numbers, any order of the axes, gaps, and axes that run backwards.
fn random_array(rng: &mut Rng, shape: &[usize], dtype: &DType) -> Result<NdArray> {
    let order = rng.order(shape.len());
    let gaps: Vec<_> = shape.iter().map(|_| rng.pick(&[1usize, 1, 1, 2, 3])).collect();
    let full: Vec<_> = order.iter().map(|&i| shape[i] * gaps[i]).collect();
    let base = NdArray::zeros(&full[..], dtype)?;
    for i in 0..base.size() {
        let limit = if dtype == &DType::BOOL { 2 } else { usize::MAX };
        // SAFETY: the array is contiguous.
        unsafe {
            store(base.data_ptr().add(i * dtype.itemsize()), dtype, rng.below(limit) as u64);
        }
    }
    base.data_ptr().expose_provenance();
    let mut back = vec![0isize; shape.len()];
    order.iter().enumerate().for_each(|(to, &from)| back[from] = to as isize);
    let mut a = base.transpose(&back[..])?;
    for (i, &gap) in gaps.iter().enumerate() {
        let step = gap as isize * rng.pick(&[1, 1, -1]);
        a = a.swapaxes(0, i as isize)?.i(s![..;step])?.swapaxes(0, i as isize)?;
    }
    Ok(a)
}

/// Operands and options for an iterator, or `None` if they do not fit.
fn setup(rng: &mut Rng, writeonly: bool) -> Result<Option<Setup>> {
    let ndim = rng.below(5);
    let most = if cfg!(miri) { 3 } else { 6 };
    let shape: Vec<usize> = (0..ndim).map(|_| 1 + rng.below(most)).collect();
    let nop = 2 + rng.below(3);
    let masked = rng.chance(20);
    let external = rng.chance(40);
    let buffered = external || rng.chance(75);

    let (mut arrays, mut op_axes, mut op_flags, mut op_dtypes) = (vec![], vec![], vec![], vec![]);
    for op in 0..nop + masked as usize {
        let is_mask = op == nop;
        let write = op > 0 && !is_mask && (op == 1 || rng.chance(50));
        let own = rng.order(ndim);
        let kept = rng.pick(&[100, 80, 50]);
        let mut axes = vec![-1; ndim];
        let mut lens = vec![];
        for axis in own {
            let keep = rng.chance(kept) || write && writeonly;
            if keep || rng.chance(20) {
                axes[axis] = lens.len() as i32;
                lens.push(if keep { shape[axis] } else { 1 });
            }
            if !keep && rng.chance(20) {
                axes[axis] = reduction_axis(axes[axis]);
            }
        }
        let dtype = match is_mask {
            true => DType::BOOL,
            false => rng.pick(&["u1", "u2", "<u4", ">u4", "u8", ">u8"]).parse()?,
        };
        arrays.push(random_array(rng, &lens, &dtype)?);
        op_axes.push(Some(axes));
        let mut flags = match (write, writeonly) {
            (false, _) => OpFlags::READONLY,
            (true, false) => OpFlags::READWRITE,
            (true, true) => OpFlags::WRITEONLY,
        };
        if is_mask {
            flags |= OpFlags::ARRAYMASK;
        } else if write && masked {
            flags |= OpFlags::WRITEMASKED;
        }
        if buffered && rng.chance(15) {
            flags |= OpFlags::CONTIG;
        }
        op_flags.push(flags);
        op_dtypes.push((buffered && !is_mask && rng.chance(50)).then_some(DType::U64));
    }
    // An axis that no operand has is as long as one.
    let mut opts = NdIterOpts {
        flags: IterFlags::REDUCE_OK | IterFlags::MULTI_INDEX | IterFlags::C_INDEX,
        op_flags,
        op_axes: Some(op_axes),
        order: rng.pick(&[Order::K, Order::K, Order::C, Order::F]),
        casting: Casting::Unsafe,
        ..Default::default()
    };
    // Where the elements are does not depend on buffers. The flag for the innermost axis would.
    let plain = NdIterOpts {
        op_flags: opts.op_flags.iter().map(|&f| f - OpFlags::CONTIG).collect(),
        ..opts.clone()
    };
    let Ok(it) = NdIter::with(&arrays[..], &plain) else { return Ok(None) };
    let mut models: Vec<_> = arrays
        .iter()
        .map(|a| Model { array: a.clone(), values: BTreeMap::new(), places: vec![] })
        .collect();
    let mut indices = vec![];
    while !it.finished() {
        for (m, p) in models.iter_mut().zip(it.data_ptrs()?) {
            m.places.push(p.addr());
            // SAFETY: the address of an element.
            m.values.insert(p.addr(), unsafe { load(p, m.array.dtype()) });
        }
        indices.push(it.index()?);
        it.iternext()?;
    }
    it.close()?;

    opts.op_dtypes = op_dtypes;
    opts.flags = IterFlags::REDUCE_OK | IterFlags::RANGED;
    if external {
        opts.flags |= IterFlags::EXTERNAL_LOOP;
    } else {
        opts.flags.set(IterFlags::C_INDEX, rng.chance(30));
        opts.flags.set(IterFlags::MULTI_INDEX, rng.chance(50));
    }
    if buffered {
        opts.flags |= IterFlags::BUFFERED;
        opts.flags.set(IterFlags::GROWINNER, rng.chance(20));
        opts.flags.set(IterFlags::DELAY_BUFALLOC, rng.chance(10));
        opts.buffersize = rng.pick(&[0, 1, 2, 3, 4, 5, 6, 8, 11, 16, 30, 64, 200]);
    }
    let size = indices.len();
    Ok(Some(Setup { models, opts, indices, size }))
}

/// Up to `limit` steps of `y = 3 * y + x`, or `y = x` for operands that are only written. True if
/// something was written.
fn walk(it: &NdIter, setup: &mut Setup, limit: usize, seen: &mut BTreeSet<usize>) -> Result<bool> {
    let flags = setup.opts.op_flags.clone();
    let mask = flags.iter().position(|f| f.contains(OpFlags::ARRAYMASK));
    let mut steps = 0;
    while !it.finished() && steps < limit {
        steps += 1;
        let (at, values) = (it.iterindex()? as usize, it.values()?);
        if it.has_index()? {
            assert_eq!(it.index()?, setup.indices[at]);
        }
        let places = |op: usize, i: usize| {
            let v = &values[op];
            let stride = v.strides().first().copied().unwrap_or(0);
            (v.data_ptr().wrapping_offset(i as isize * stride), v.dtype().clone())
        };
        for i in 0..values[0].size() {
            let position = at + i;
            let read = |op| {
                let (p, dtype) = places(op, i);
                // SAFETY: the values of this step, one after the other.
                unsafe { load(p, &dtype) }
            };
            for (op, f) in flags.iter().enumerate() {
                if f.contains(OpFlags::READONLY) {
                    assert_eq!(
                        read(op),
                        setup.models[op].element(position),
                        "operand {op} at {position}"
                    );
                }
            }
            let allowed = mask.is_none_or(|m| setup.models[m].element(position) != 0);
            let x = setup.models[0].element(position);
            for (op, f) in flags.iter().enumerate() {
                if f.contains(OpFlags::READONLY) {
                    continue;
                }
                let (p, dtype) = places(op, i);
                let model = &mut setup.models[op];
                let (place, bits) = (model.places[position], model.mask());
                if !allowed {
                    if p.addr() != place {
                        // SAFETY: as above. This must not get out of the buffer.
                        unsafe { store(p, &dtype, 77) };
                    }
                    continue;
                }
                let old = if f.contains(OpFlags::READWRITE) { read(op) } else { 0 };
                let new = old.wrapping_mul(3).wrapping_add(x);
                // SAFETY: as above.
                unsafe { store(p, &dtype, new) };
                let old = if f.contains(OpFlags::READWRITE) { model.values[&place] } else { 0 };
                model.values.insert(place, old.wrapping_mul(3).wrapping_add(x) & bits);
                seen.insert(place);
            }
        }
        it.iternext()?;
    }
    Ok(steps > 0)
}

/// One random iterator. False if the arguments do not fit.
fn case(seed: u64) -> Result<bool> {
    let rng = &mut Rng(seed);
    let writeonly = rng.chance(20);
    let Some(mut setup) = setup(rng, writeonly)? else { return Ok(false) };
    let arrays: Vec<_> = setup.models.iter().map(|m| m.array.clone()).collect();
    let mut it = NdIter::with(&arrays[..], &setup.opts)?;
    let (size, mut dirty) = (setup.size, false);
    let mut seen = BTreeSet::new();
    if it.has_delayed_bufalloc()? {
        it.reset()?;
    }
    for _ in 0..rng.below(8) {
        match rng.below(8) {
            // Chunks of operands that are only written are stored as a whole.
            0..=2 if !writeonly => {
                let limit = 1 + rng.below(12);
                dirty |= walk(&it, &mut setup, limit, &mut seen)?;
            }
            3 | 4 => {
                let (mut a, b) = (rng.below(size + 1), rng.below(size + 1));
                if rng.chance(40) && !it.finished() {
                    a = it.iterindex()? as usize;
                }
                let (start, end) = (a.min(b) as isize, a.max(b) as isize);
                let moves = it.finished() || it.iterindex()? != start;
                it.set_iterrange(start, end)?;
                dirty &= !moves;
            }
            5 if !it.has_external_loop()? => {
                let (start, end) = it.iterrange()?;
                if start < end {
                    let to = start + rng.below((end - start) as usize) as isize;
                    it.set_iterindex(to)?;
                }
            }
            6 if !dirty => {
                // The new iterator goes on, the old one stores what it has read.
                let copy = it.copy()?;
                it.close()?;
                it = copy;
            }
            // With an empty range NumPy visits an element after this if there are no buffers.
            7 if it.is_buffered()? || it.iterrange()?.0 < it.iterrange()?.1 => match rng.below(3) {
                0 => it.reset()?,
                1 => it.remove_multi_index()?,
                _ if !it.has_index()? && !it.has_multi_index()? && it.is_buffered()? => {
                    it.enable_external_loop()?;
                }
                _ => {}
            },
            _ => {}
        }
    }
    seen.clear();
    walk(&it, &mut setup, usize::MAX, &mut seen)?;
    assert!(it.finished());
    it.close()?;
    for (op, model) in setup.models.iter().enumerate() {
        // The chunks of operands that are only written can have elements that were not visited.
        model.check(writeonly.then_some(&seen), &format!("operand {op} at the end"));
    }
    Ok(true)
}

#[test]
fn random_steps() {
    let number = |name: &str| std::env::var(name).ok().map(|v| v.parse::<u64>().unwrap());
    if let Some(seed) = number("NDITER_SEED") {
        case(seed).unwrap();
        return;
    }
    let count = number("NDITER_COUNT").unwrap_or(if cfg!(miri) { 25 } else { 4000 });
    let first = number("NDITER_FIRST").unwrap_or(0);
    let mut done = 0;
    let mut failed = vec![];
    for seed in first..first + count {
        let result = std::panic::catch_unwind(|| case(seed));
        match result {
            Ok(Ok(fits)) => done += fits as u64,
            Ok(Err(e)) => failed.push((seed, e.message().to_string())),
            Err(e) => {
                let text = e.downcast_ref::<String>().cloned();
                failed.push((seed, text.unwrap_or_default()));
            }
        }
    }
    assert!(
        failed.is_empty(),
        "{} of {done} failed: {:#?}",
        failed.len(),
        &failed[..failed.len().min(10)]
    );
    assert!(done > count / 3, "only {done} iterators");
}
