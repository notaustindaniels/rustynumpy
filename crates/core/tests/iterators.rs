//! `flatiter`, `broadcast`, `Arrayterator` and neighbourhood iterators against NumPy.

mod iterators {
    pub mod replay;
}

use iterators::replay::*;
use rustynumpy_core::create::arange;
use rustynumpy_core::iter::{Arrayterator, Broadcast, NeighborhoodIter, Padding};
use rustynumpy_core::{DType, NdArray, Result, s};
use rustynumpy_testkit::{Case, Outcome, golden, unknown};

#[test]
#[cfg_attr(miri, ignore)]
fn iterators() {
    let topic = std::env::var("ITERATORS_TOPIC").unwrap_or("iterators".into());
    golden!(&topic).layout().run(replay);
}

#[test]
#[ignore = "late: needs F-object"]
fn iterators_of_objects() {
    golden!("iterators_object").layout().run(replay);
}

#[test]
#[ignore = "late: needs W-vstring"]
fn iterators_of_strings() {
    golden!("iterators_vstring").layout().run(replay);
}

fn replay(case: &Case) -> Result<Outcome> {
    match case.op() {
        "flat_get" => flat_get(case),
        "flat_set" => flat_set(case),
        "flat_assign" => flat_assign(case),
        "flat_walk" => flat_walk(case),
        "flat_array" => flat_array(case),
        "broadcast" => broadcast(case),
        "two_iterators" => two_iterators(case),
        "arrayterator" => arrayterator(case),
        "neighborhood" => neighborhood(case),
        "stacked" => stacked(case),
        other => unknown(other),
    }
}

/// All the ways through memory, for tools that check them.
#[test]
fn memory() -> Result<()> {
    let shape = if cfg!(miri) { [2, 2, 2] } else { [2, 3, 4] };
    let numbers = arange(0i64, shape.iter().product::<usize>() as i64, 1)?.reshape(shape)?;
    let dtypes = [DType::OBJECT, DType::bytes(3), DType::I8, DType::F64, DType::C128];
    for dtype in dtypes.into_iter().take(if cfg!(miri) { 2 } else { 5 }) {
        let a = match dtype == DType::OBJECT {
            true => NdArray::zeros(&shape[..], dtype)?,
            false => numbers.astype(dtype)?,
        };
        for a in [a.view(), a.transpose(None)?, a.i(s![.., ..;-2, 1..])?, a.i(s![..0, .., ..])?] {
            let (it, n) = (a.flat()?, a.size());
            assert_eq!(it.clone_handle().count(), n);
            let positions = NdArray::zeros((2, 2), DType::INTP)?;
            let mask = NdArray::zeros(n, DType::BOOL)?;
            if n > 0 {
                positions.set(&[1, 0], n - 1)?;
                mask.i(s![..;3])?.set_flat(true)?;
                it.set(-1, it.get(0)?)?;
                it.set(&positions, it.get(&positions)?)?;
            }
            it.set(&mask, it.get(&mask)?)?;
            it.set(s![..;-1], &a)?;
            it.set(s![1..;5], it.get(s![..2])?)?;
            a.set_flat(&a.transpose(None)?)?;
            a.set_flat(it.to_array()?)?;
            assert_eq!(it.copy()?.shape(), [n]);

            let row = a.i(s![.., ..1, ..])?;
            let b = Broadcast::new([&a, &row])?;
            let mut count = 0;
            while let Some(values) = b.next_values() {
                assert_eq!(values?.len(), 2);
                count += 1;
            }
            assert_eq!(count, n);
            for block in Arrayterator::new(&a, Some(5)).blocks() {
                assert!(block?.copy()?.size() <= 5);
            }
            if n == 0 {
                continue;
            }
            a.flat()?.goto(n as isize - 1)?;
            for padding in
                [Padding::Mirror, Padding::Circular, Padding::Constant(a.i(s![0, 0, 0])?)]
            {
                let it = a.flat()?;
                let around = NeighborhoodIter::new(&it, &[(-1, 0), (0, 0), (-3, 2)], &padding)?;
                let outer =
                    NeighborhoodIter::stacked(&around, &[(0, 0), (-1, 1), (0, 0)], &padding)?;
                while it.next_value().is_some() {
                    if it.index() % 7 == 1 {
                        assert_eq!(around.to_array()?.shape(), [2, 1, 6]);
                        outer.to_array()?;
                    }
                }
            }
        }
    }
    Ok(())
}

/// Bounds that no array can have.
#[test]
fn far_neighbors() -> Result<()> {
    let a = arange(1i64, 4, 1)?;
    let it = a.flat()?;
    let (low, high) = (isize::MIN, isize::MAX);
    let new = |bounds, padding| NeighborhoodIter::new(&it, &[bounds], padding);
    // The array in all directions.
    assert_eq!(new((low, low), &Padding::Zero)?.to_array()?.to_vec::<i64>()?, [0]);
    assert_eq!(new((low, low), &Padding::Mirror)?.to_array()?.to_vec::<i64>()?, [2]);
    assert_eq!(new((-6, -6), &Padding::Circular)?.to_array()?.to_vec::<i64>()?, [1]);
    assert_eq!(new((high, high), &Padding::One)?.to_array()?.to_vec::<i64>()?, [1]);
    assert!(new((low, high), &Padding::Zero).is_err());
    // Positions before the first one that a number can stand for.
    let around = new((low, low), &Padding::Zero)?;
    for (padding, before) in [(Padding::One, 1), (Padding::Mirror, 0), (Padding::Circular, 3)] {
        let outer = NeighborhoodIter::stacked(&around, &[(-1, 0)], &padding)?;
        assert_eq!(outer.to_array()?.to_vec::<i64>()?, [before, 0]);
    }
    Ok(())
}

/// Steps that no array can have.
#[test]
fn large_steps() -> Result<()> {
    let step = 1isize << (isize::BITS / 2);
    let it = Arrayterator::new(&arange(0i64, 6, 1)?, Some(4));
    let it = it.slice(s![..;step])?.slice(s![..;step])?;
    assert_eq!(it.shape(), [1]);
    let blocks = it.blocks().collect::<Result<Vec<_>>>()?;
    assert!(blocks.len() == 1 && blocks[0].to_vec::<i64>()? == [0]);
    Ok(())
}
