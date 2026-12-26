//! What NumPy only offers in C, and what its Python functions cannot test: chunks of buffered
//! iterators, access to memory, and the life of the operands.

mod nditer {
    pub mod model;
}

use rustynumpy_core::create::{arange, array, full};
use rustynumpy_core::iter::*;
use rustynumpy_core::{Casting, DType, NdArray, Order, Result};
use rustynumpy_testkit::{Arg, Case, Outcome, golden, unknown};

/// `y = 3 * y + x` for all elements up to the end of the range.
fn reduce(it: &NdIter) -> Result<()> {
    it.run(|ptrs, strides, n| {
        for i in 0..n as isize {
            // SAFETY: the iterator gives `n` elements of dtype `u64` that may be accessed.
            unsafe {
                let x = ptrs[0].offset(i * strides[0]).cast::<u64>().read_unaligned();
                let y = ptrs[1].offset(i * strides[1]).cast::<u64>();
                y.write_unaligned(y.read_unaligned().wrapping_mul(3).wrapping_add(x));
            }
        }
        Ok(())
    })
}

/// The ways to get to a part of the elements.
#[derive(Clone, Copy, Debug)]
enum Start {
    Range,
    /// Go to the start, a copy of the iterator goes on.
    Copy,
    /// Do some steps, then set the range.
    Again,
    MergeAxes,
}

fn reduction(case: &Case) -> Result<Outcome> {
    let (x, y) = (case.arg(0).array(), case.arg(1).array());
    let axes = |arg: Arg| arg.isizes().into_iter().map(|i| i as i32).collect::<Vec<_>>();
    let op_axes: Vec<_> = case.arg(2).items().into_iter().map(|a| Some(axes(a))).collect();
    let (order, start, end) = (case.arg(3).order(), case.arg(4).isize(), case.arg(5).isize());
    let mut result: Option<NdArray> = None;
    for buffersize in [1, 2, 3, 4, 5, 7, 12, 16, 50, 8192, 0] {
        for how in [Start::Range, Start::Copy, Start::Again, Start::MergeAxes] {
            for external in [false, true] {
                if start == end {
                    return Ok(y.into());
                }
                let out = y.copy()?;
                let mut flags = IterFlags::REDUCE_OK | IterFlags::RANGED | IterFlags::BUFFERED;
                if external && matches!(how, Start::Copy) {
                    continue;
                }
                if external {
                    flags |= IterFlags::EXTERNAL_LOOP;
                }
                if matches!(how, Start::MergeAxes) {
                    flags = flags.difference(IterFlags::EXTERNAL_LOOP) | IterFlags::MULTI_INDEX;
                }
                let opts = NdIterOpts {
                    flags,
                    op_flags: vec![OpFlags::READONLY, OpFlags::READWRITE],
                    op_dtypes: vec![Some(DType::U64); 2],
                    op_axes: Some(op_axes.clone()),
                    casting: Casting::SameKind,
                    order,
                    buffersize,
                    ..Default::default()
                };
                let mut it = NdIter::with([&x, &out], &opts)?;
                match how {
                    Start::Range => it.set_iterrange(start, end)?,
                    Start::Copy => {
                        it.set_iterrange(0, end)?;
                        it.set_iterindex(start)?;
                        it = it.copy()?;
                    }
                    Start::Again => {
                        // Nothing is changed, but the buffers are written back.
                        for _ in 0..3 {
                            it.iternext()?;
                        }
                        it.set_iterrange(start, end)?;
                    }
                    Start::MergeAxes => {
                        it.set_iterindex(x.size() as isize - 1)?;
                        it.remove_multi_index()?;
                        if external {
                            it.enable_external_loop()?;
                        }
                        it.set_iterrange(start, end)?;
                    }
                }
                reduce(&it)?;
                assert!(it.finished());
                it.close()?;
                match &result {
                    None => result = Some(out),
                    Some(r) => assert_eq!(
                        r.astype(DType::U64)?.to_vec::<u64>()?,
                        out.astype(DType::U64)?.to_vec::<u64>()?,
                        "buffersize={buffersize} {how:?} external={external}"
                    ),
                }
            }
        }
    }
    Ok(result.unwrap().into())
}

fn too_large(case: &Case) -> Result<Outcome> {
    let shapes: Vec<_> = case.arg(0).items().into_iter().map(Arg::shape).collect();
    let arrays: Vec<_> =
        shapes.iter().map(|s| NdArray::zeros(&s[..], DType::I8)).collect::<Result<_>>()?;
    let opts = NdIterOpts {
        flags: IterFlags::MULTI_INDEX | IterFlags::RANGED,
        op_flags: vec![OpFlags::READONLY; arrays.len()],
        casting: Casting::No,
        ..Default::default()
    };
    let it = NdIter::unchecked(&arrays[..], &opts)?;
    let (axis, mode) = (case.arg(1).isize(), case.arg(2).usize());
    if axis >= 0 {
        it.remove_axis(axis)?;
    }
    match mode {
        0 | 1 => it.check_iternext()?,
        2 => it.remove_multi_index()?,
        3 => it.set_multi_index(&vec![0; it.ndim()?])?,
        4 | 5 => it.set_iterrange(0, 1)?,
        _ => {}
    }
    Ok(().into())
}

/// Reductions that start and end inside of a chunk.
#[test]
#[cfg_attr(miri, ignore)]
fn chunks() {
    golden!("nditer_chunks").run(|case| match case.op() {
        "reduction" => reduction(case),
        "too_large" => too_large(case),
        other => unknown(other),
    });
}

/// Buffered reductions give what the iterator without buffers does, for tools that check memory.
#[test]
fn small_chunks() -> Result<()> {
    let x = arange(0i64, 12, 1)?.astype(DType::U32)?.reshape([2, 3, 2])?.transpose(None)?;
    for axes in [vec![-1, 0, 1], vec![1, -1, 0], vec![-1, -1, 0], vec![-1, 0, -1]] {
        let shape: Vec<usize> = (0..axes.iter().max().unwrap() + 1)
            .map(|i| x.shape()[axes.iter().position(|&a| a == i).unwrap()])
            .collect();
        for (start, end) in [(0, 12), (3, 11)] {
            let mut results = vec![];
            for buffersize in [0, 1, 3, 4, 5, 100] {
                let y = NdArray::zeros(&shape[..], DType::U64)?;
                let mut opts = NdIterOpts {
                    flags: IterFlags::REDUCE_OK | IterFlags::RANGED,
                    op_flags: vec![OpFlags::READONLY, OpFlags::READWRITE],
                    op_axes: Some(vec![None, Some(axes.clone())]),
                    ..Default::default()
                };
                let wide = x.astype(DType::U64)?;
                let it = if buffersize == 0 {
                    NdIter::with([&wide, &y], &opts)?
                } else {
                    opts.flags |= IterFlags::BUFFERED | IterFlags::EXTERNAL_LOOP;
                    opts.op_dtypes = vec![Some(DType::U64); 2];
                    opts.buffersize = buffersize;
                    NdIter::with([&x, &y], &opts)?
                };
                it.set_iterrange(start, end)?;
                reduce(&it)?;
                it.close()?;
                results.push(y.to_vec::<u64>()?);
            }
            assert!(results.iter().all(|r| *r == results[0]), "{axes:?} {start} {results:?}");
        }
    }
    Ok(())
}

fn with(flags: IterFlags, op_flags: &[OpFlags]) -> NdIterOpts {
    NdIterOpts { flags, op_flags: op_flags.to_vec(), ..Default::default() }
}

#[test]
fn many_operands() -> Result<()> {
    let count = if cfg!(miri) { 300 } else { (1 << 16) + 1 };
    let a = arange(0i64, 10, 1)?;
    let it = NdIter::new(vec![a.view(); count])?;
    assert_eq!(it.nop()?, count);
    for i in 0..10 {
        let at = it.data_ptrs()?;
        assert!(at.iter().all(|&p| p == a.data_ptr().wrapping_add(8 * i)));
        assert_eq!(it.iternext()?, i < 9);
    }
    let its = nested_iters(vec![a; count], &[&[0][..], &[]], &NdIterOpts::default())?;
    let first = its[1].values()?;
    assert!(first.len() == count && first.iter().all(|v| v.item::<i64>().unwrap() == 0));
    Ok(())
}

#[test]
fn description() -> Result<()> {
    let a = arange(0i64, 24, 1)?.astype(DType::I16)?.reshape([2, 3, 4])?;
    let b = NdArray::zeros((3, 1), DType::F64)?;
    let flags = IterFlags::MULTI_INDEX | IterFlags::C_INDEX;
    let it = NdIter::with([&a, &b], &with(flags, &[OpFlags::READONLY, OpFlags::READONLY]))?;
    assert_eq!((it.is_buffered()?, it.is_grow_inner()?, it.buffer_size()?), (false, false, 0));
    assert_eq!(
        (it.has_index()?, it.has_multi_index()?, it.has_external_loop()?),
        (true, true, false)
    );
    assert_eq!((it.read_flags()?, it.write_flags()?), (vec![true, true], vec![false, false]));
    assert_eq!(it.initial_data_ptrs()?, [a.data_ptr(), b.data_ptr()]);
    assert_eq!(it.axis_strides(0)?, [24, 0]);
    assert_eq!(it.axis_strides(1)?, [8, 8]);
    assert_eq!(it.axis_strides(2)?, [2, 0]);
    assert!(it.axis_strides(3).is_err());
    it.set_multi_index(&[1, 2, 3])?;
    assert_eq!(it.data_ptrs()?[0], a.data_ptr().wrapping_add(46));
    assert_eq!(it.initial_data_ptrs()?[0], a.data_ptr());
    it.remove_multi_index()?;
    assert_eq!(it.axis_strides(0)?, [2, 0]);

    // The strides for a new array in the order of the iteration.
    let flags = IterFlags::MULTI_INDEX | IterFlags::DONT_NEGATE_STRIDES;
    let t = a.transpose(None)?;
    let it = NdIter::with(&t, &with(flags, &[OpFlags::READONLY]))?;
    assert_eq!(it.create_compatible_strides(8)?[..], [8, 32, 96]);
    let backwards = t.i(rustynumpy_core::s![.., .., ..;-1])?;
    let it = NdIter::with(&backwards, &with(IterFlags::MULTI_INDEX, &[OpFlags::READONLY]))?;
    assert!(it.create_compatible_strides(8).is_err());
    Ok(())
}

#[test]
fn buffers() -> Result<()> {
    let a = arange(0i64, 10, 1)?.astype(DType::I16)?;
    let mut opts = with(IterFlags::BUFFERED | IterFlags::EXTERNAL_LOOP, &[OpFlags::READONLY]);
    opts.buffersize = 4;
    opts.op_dtypes = vec![Some(DType::F64)];
    let it = NdIter::with(&a, &opts)?;
    assert!(it.is_buffered()? && it.requires_buffering()? && !it.is_grow_inner()?);
    assert_eq!((it.buffer_size()?, it.inner_loop_size()?), (4, 4));
    assert_eq!(it.inner_strides()?, [8]);
    let mut sizes = vec![];
    it.run(|ptrs, strides, n| {
        assert_eq!(strides, [8]);
        // SAFETY: the buffer has `n` elements.
        let values = unsafe { std::slice::from_raw_parts(ptrs[0].cast::<f64>(), n) };
        assert_eq!(values[0], sizes.iter().sum::<usize>() as f64);
        sizes.push(n);
        assert!(it.values().is_err(), "the iterator is in use");
        Ok(())
    })?;
    assert_eq!(sizes, [4, 4, 2]);

    // Without conversions the array is used itself.
    opts.op_dtypes = vec![];
    opts.flags |= IterFlags::GROWINNER;
    let it = NdIter::with(&a, &opts)?;
    assert!(!it.requires_buffering()? && it.is_grow_inner()?);
    assert_eq!((it.inner_loop_size()?, it.data_ptrs()?[0]), (10, a.data_ptr()));
    Ok(())
}

#[test]
fn first_visits() -> Result<()> {
    let a = arange(0i64, 6, 1)?.reshape([2, 3])?;
    let sums = NdArray::zeros(3, DType::I64)?;
    let opts = NdIterOpts {
        flags: IterFlags::REDUCE_OK,
        op_flags: vec![OpFlags::READONLY, OpFlags::READWRITE],
        op_axes: Some(vec![None, Some(vec![NEW_AXIS, 0])]),
        ..Default::default()
    };
    let it = NdIter::with([&a, &sums], &opts)?;
    let mut visits = vec![];
    loop {
        visits.push(it.is_first_visit(1)?);
        if !it.iternext()? {
            break;
        }
    }
    assert_eq!(visits, [true, true, true, false, false, false]);
    Ok(())
}

#[test]
fn other_base_pointers() -> Result<()> {
    let a = arange(0i64, 12, 1)?.reshape([3, 4])?;
    let row = a.i(0)?;
    let it = NdIter::with(&row, &with(IterFlags::EXTERNAL_LOOP, &[OpFlags::READONLY]))?;
    for i in 0..3 {
        // SAFETY: the rows have the same strides, and `a` is alive.
        unsafe { it.reset_base_pointers(&[a.i(i)?.data_ptr()])? };
        assert_eq!(it.value(0)?.to_vec::<i64>()?, a.i(i)?.to_vec::<i64>()?);
    }
    Ok(())
}

#[test]
fn values_of_some_operands() -> Result<()> {
    let ops = [full(2, 1i64)?, full(2, 2i64)?, full(2, 3i64)?];
    let it = NdIter::with(&ops[..], &with(IterFlags::empty(), &[OpFlags::READWRITE; 3]))?;
    let items = |v: Vec<NdArray>| v.iter().map(|a| a.item::<i64>().unwrap()).collect::<Vec<_>>();
    assert_eq!(items(it.values_slice(1..3)?), [2, 3]);
    assert_eq!(items(it.values_slice(..)?), [1, 2, 3]);
    assert_eq!(it.value(-1)?.item::<i64>()?, 3);
    assert!(it.value(3).is_err() && it.value(-4).is_err());
    it.set_values_slice(1..3, [20i64, 30])?;
    it.iternext()?;
    it.set_value(-1, 7i64)?;
    assert_eq!(ops[1].to_vec::<i64>()?, [20, 2]);
    assert_eq!(ops[2].to_vec::<i64>()?, [30, 7]);
    assert!(it.set_values_slice(0..2, [1i64]).is_err());
    Ok(())
}

/// Operands and results outlive each other in any order.
#[test]
fn lifetimes() -> Result<()> {
    let opts = NdIterOpts {
        op_dtypes: vec![Some(DType::F64)],
        casting: Casting::Unsafe,
        ..with(IterFlags::BUFFERED, &[OpFlags::READWRITE])
    };
    let a = array([1i32, 2, 3])?;
    let it = NdIter::with(&a, &opts)?;
    it.value(0)?.assign(&array(10.0)?)?;
    let kept = it.value(0)?;
    // Written back when the last handle goes away.
    let other = it.clone_handle();
    drop(it);
    assert_eq!(a.to_vec::<i32>()?, [1, 2, 3]);
    drop(other);
    assert_eq!(a.to_vec::<i32>()?, [10, 2, 3]);
    assert_eq!(kept.dtype(), &DType::F64);
    kept.item::<f64>()?;

    // A temporary copy.
    let opts = with(IterFlags::empty(), &[OpFlags::READWRITE | OpFlags::UPDATEIFCOPY]);
    let opts = NdIterOpts { op_dtypes: vec![Some(DType::I64)], casting: Casting::Unsafe, ..opts };
    let it = NdIter::with(&a, &opts)?;
    assert_eq!(it.has_writeback()?, [true]);
    let copy = it.operands()?.remove(0);
    copy.assign(&array(5i64)?)?;
    assert_eq!(a.to_vec::<i32>()?, [10, 2, 3]);
    it.close()?;
    it.close()?;
    assert_eq!(a.to_vec::<i32>()?, [5, 5, 5]);
    assert_eq!(it.operands().unwrap_err().message(), "Iterator is invalid");
    copy.assign(&array(6i64)?)?;
    assert_eq!(a.to_vec::<i32>()?, [5, 5, 5]);
    Ok(())
}

/// Buffers that were never filled must not be seen.
#[test]
fn empty_ranges() -> Result<()> {
    let a = array([1i32, 2, 3])?;
    let flags = IterFlags::BUFFERED | IterFlags::RANGED;
    for flags in [flags, flags | IterFlags::DELAY_BUFALLOC] {
        for access in [OpFlags::READONLY, OpFlags::READWRITE] {
            let opts = NdIterOpts {
                op_dtypes: vec![Some(DType::F64)],
                casting: Casting::Unsafe,
                ..with(flags, &[access])
            };
            let it = NdIter::with(&a, &opts)?;
            for start in [0, 1, 3] {
                it.set_iterrange(start, start)?;
                assert!(it.finished());
                // NumPy goes on with what is in the buffer.
                it.reset()?;
                assert!(it.finished() && it.values().is_err());
                assert!(it.copy()?.values().is_err());
            }
            it.enable_external_loop()?;
            assert_eq!(it.value(0)?.shape(), [0]);
            it.set_iterrange(1, 3)?;
            assert_eq!(it.value(0)?.to_vec::<f64>()?, [2.0, 3.0]);
            it.close()?;
        }
    }
    assert_eq!(a.to_vec::<i32>()?, [1, 2, 3]);
    Ok(())
}

/// Without its axis of length 0 an operand has elements to visit, but none in memory. NumPy reads
/// and writes outside of the array.
#[test]
fn axis_without_elements_removed() -> Result<()> {
    let a = NdArray::zeros([0, 3], DType::I32)?;
    let flags = IterFlags::MULTI_INDEX | IterFlags::ZEROSIZE_OK;
    let it = NdIter::with(&a, &with(flags, &[OpFlags::READWRITE]))?;
    it.remove_axis(0)?;
    it.remove_multi_index()?;
    let mut seen = Vec::new();
    while !it.finished() {
        seen.push(it.value(0)?.to_vec::<i32>()?);
        it.value(0)?.fill(7)?;
        it.iternext()?;
    }
    assert_eq!(seen, [[0], [7], [7]]);
    it.close()
}

/// NumPy takes the indices of the old axes for the merged ones, and goes on behind the first row.
#[test]
fn range_of_merged_axes() -> Result<()> {
    let a = arange(0i64, 48, 1)?.reshape([2, 3, 8])?.i(rustynumpy_core::s![.., .., ..;2])?;
    let expected = a.to_vec::<i64>()?;
    for flags in [IterFlags::empty(), IterFlags::BUFFERED] {
        for order in [Order::C, Order::F] {
            let flags = flags | IterFlags::RANGED | IterFlags::MULTI_INDEX;
            let opts = NdIterOpts { order, ..with(flags, &[OpFlags::READONLY]) };
            // All rows but one have a place of their own.
            let it = NdIter::with(&a.i(rustynumpy_core::s![..;-1])?, &opts)?;
            let values = |it: &NdIter| {
                let items = it.clone_handle().map(|v| v?[0].item::<i64>());
                items.collect::<Result<Vec<_>>>()
            };
            let all = values(&it)?;
            assert_eq!(all.len(), expected.len());
            it.set_iterrange(5, 20)?;
            it.remove_multi_index()?;
            assert_eq!(values(&it)?, all[5..20]);
        }
    }
    Ok(())
}

/// The mask belongs to the steps of the outer loop, along which the results lie.
#[test]
fn masked_reduction() -> Result<()> {
    let x = arange(1i64, 13, 1)?.reshape([4, 3])?;
    let sums = NdArray::zeros(4, DType::I32)?;
    let mask = array([true, false, false, true])?;
    let axes = Some(vec![0, NEW_AXIS]);
    let opts = NdIterOpts {
        op_axes: Some(vec![None, axes.clone(), axes]),
        op_dtypes: vec![None, Some(DType::I64), None],
        casting: Casting::SameKind,
        ..with(
            IterFlags::BUFFERED | IterFlags::REDUCE_OK | IterFlags::EXTERNAL_LOOP,
            &[
                OpFlags::READONLY,
                OpFlags::READWRITE | OpFlags::WRITEMASKED,
                OpFlags::READONLY | OpFlags::ARRAYMASK,
            ],
        )
    };
    let it = NdIter::with([&x, &sums, &mask], &opts)?;
    it.run(|ptrs, strides, n| {
        for i in 0..n as isize {
            // SAFETY: the iterator gives `n` elements of dtype `i64`.
            unsafe {
                let y = ptrs[1].offset(i * strides[1]).cast::<i64>();
                *y += *ptrs[0].offset(i * strides[0]).cast::<i64>();
            }
        }
        Ok(())
    })?;
    it.close()?;
    assert_eq!(sums.to_vec::<i32>()?, [6, 0, 0, 33]);
    Ok(())
}

/// An external loop that is enabled inside of a chunk starts a new one.
#[test]
fn external_loop_inside_of_a_chunk() -> Result<()> {
    let a = arange(0i64, 8, 1)?;
    let mut opts = with(IterFlags::BUFFERED | IterFlags::RANGED, &[OpFlags::READONLY]);
    opts.op_dtypes = vec![Some(DType::F64)];
    let it = NdIter::with(&a, &opts)?;
    it.set_iterindex(5)?;
    it.set_iterrange(5, 8)?;
    it.enable_external_loop()?;
    assert_eq!(it.value(0)?.to_vec::<f64>()?, [5.0, 6.0, 7.0]);
    assert!(!it.iternext()?);
    Ok(())
}

#[test]
fn panic_of_a_loop() -> Result<()> {
    let a = arange(0i64, 3, 1)?;
    let it = NdIter::new(&a)?;
    let run = std::panic::AssertUnwindSafe(|| it.run(|_, _, _| panic!("as expected")));
    assert!(std::panic::catch_unwind(run).is_err());
    assert!(it.finished() && it.values().is_err());
    it.reset()?;
    assert_eq!(it.count(), 3);
    Ok(())
}

/// Temporary copies of an iterator that could not be made are not written back.
#[test]
fn failed_construction() -> Result<()> {
    let a = arange(1i64, 4, 1)?;
    let b = a.astype(DType::F64)?;
    let mut opts =
        with(IterFlags::empty(), &[OpFlags::WRITEONLY | OpFlags::UPDATEIFCOPY, OpFlags::READONLY]);
    opts.op_dtypes = vec![Some(DType::F64), Some(DType::I32)];
    opts.casting = Casting::Unsafe;
    let Err(e) = NdIter::with([&a, &b], &opts) else { panic!("the second one needs a copy") };
    assert!(e.message().contains("required copying or buffering"), "{}", e.message());
    assert_eq!(a.to_vec::<i64>()?, [1, 2, 3]);
    Ok(())
}
