//! Gaps, reversed, misaligned and swapped elements make no difference. These tests need no
//! files, so that Miri can check the memory accesses. The expected values are those of NumPy.

use rustynumpy_core::array::NdArray;
use rustynumpy_core::datetime::calendar::NAT;
use rustynumpy_core::datetime::convert::TimeSource;
use rustynumpy_core::datetime::funcs::{
    BusdayOffsetOpts, BusdayOpts, DatetimeAsStringOpts, arange, busday_count, busday_offset_with,
    datetime_as_string_with, is_busday, is_busday_with,
};
use rustynumpy_core::dtype::{ByteOrder, DType};
use rustynumpy_core::error::ErrorKind;
use rustynumpy_core::index::Index;
use rustynumpy_core::ufunc::{AccumulateOpts, ReduceOpts, UFunc, UFuncOpts};
use rustynumpy_core::{Operand, Result, ufuncs, umath};

/// Distance of the elements in elements, bytes to an aligned address, byte order.
const LAYOUTS: [(isize, usize, ByteOrder); 6] = [
    (1, 0, ByteOrder::Native),
    (-2, 0, ByteOrder::Native),
    (1, 3, ByteOrder::Native),
    (1, 0, ByteOrder::Swapped),
    (3, 1, ByteOrder::Swapped),
    (-1, 4, ByteOrder::Native),
];

type Layout = (isize, usize, ByteOrder);

/// Zeros with `n` elements in this layout.
fn room(dtype: &DType, n: usize, (step, offset, order): Layout) -> NdArray {
    let dtype = dtype.with_byteorder(order);
    let memory = NdArray::zeros([n * step.unsigned_abs() + 1], &dtype).unwrap();
    let size = dtype.itemsize();
    let first = if step < 0 { (n - 1) * step.unsigned_abs() * size } else { 0 };
    let strides = [step * size as isize].into_iter().collect();
    memory.view_layout((first + offset) as isize, [n].into_iter().collect(), strides).unwrap()
}

fn arranged(a: &NdArray, layout: Layout) -> NdArray {
    let out = room(a.dtype(), a.size(), layout);
    out.assign(a).unwrap();
    out
}

fn times(dtype: &str, ticks: &[i64], layout: Layout) -> NdArray {
    arranged(&NdArray::from_vec(ticks.to_vec()).astype(dtype).unwrap(), layout)
}

fn ticks(a: Result<NdArray>) -> Vec<i64> {
    a.unwrap().astype(DType::I64).unwrap().ravel().unwrap().to_vec().unwrap()
}

fn texts(a: Result<NdArray>) -> String {
    a.unwrap().to_string().replace("\n", "").replace("'", "")
}

const HOURS: [i64; 5] = [-30, 0, 5, NAT, 100_000];
const SPANS: [i64; 5] = [-7, 3, 0, 9, NAT];

#[test]
fn conversions() {
    for layout in LAYOUTS {
        let h = times("M8[h]", &HOURS, layout);
        assert_eq!(ticks(h.astype("M8[D]")), [-2, 0, 0, NAT, 4166]);
        assert_eq!(ticks(h.astype(">M8[D]")), [-2, 0, 0, NAT, 4166]);
        let expected = "[1969-12-30T18 1970-01-01T00 1970-01-01T05 NaT 1981-05-29T16]";
        assert_eq!(texts(h.astype("U14")), expected);
        for dtype in ["S", "U", "U13", ">U20"] {
            let text = arranged(&h.astype(dtype).unwrap(), layout);
            assert_eq!(ticks(text.astype("M8[h]")), HOURS);
            assert_eq!(ticks(text.astype(">M8[m]")), [-1800, 0, 300, NAT, 6_000_000]);
            assert_eq!(
                text.astype("M8").unwrap().dtype(),
                &DType::from_text("M8[h]", false).unwrap()
            );
        }
        let d = times("m8[h]", &SPANS, layout);
        assert_eq!(texts(d.astype("U")), "[-7 hours 3 hours 0 hours 9 hours NaT]");
        assert_eq!(ticks(d.astype("m8[m]")), [-420, 180, 0, 540, NAT]);
        let numbers = arranged(&NdArray::from_vec(vec![1.5, f64::NAN, -2.5]), layout);
        assert_eq!(ticks(numbers.astype("m8[s]")), [1, NAT, -2]);
        let digits = arranged(&NdArray::from_vec(vec![12i64, -3]).astype("U5").unwrap(), layout);
        assert_eq!(ticks(digits.astype("m8[s]")), [12, -3]);
        assert!(texts(h.astype("U13")).starts_with("[1969"));
        assert!(h.astype("S4").is_err());
    }
}

#[test]
fn arithmetic() {
    for layout in LAYOUTS {
        let (h, d) = (times("M8[h]", &HOURS, layout), times("m8[h]", &SPANS, layout));
        assert_eq!(ticks(umath::add(&h, &d)), [-37, 3, 5, NAT, NAT]);
        let minutes = h.astype("M8[m]").unwrap();
        assert_eq!(ticks(umath::add(&minutes, &d)), [-2220, 180, 300, NAT, NAT]);
        let span = |v: i64| NdArray::from_vec(vec![v]).astype("m8[h]").unwrap();
        assert_eq!(ticks(umath::floor_divide(&d, span(2))), [-4, 1, 0, 4, 0]);
        let reversed = arranged(&d.i(rustynumpy_core::s![..;-1]).unwrap(), layout);
        assert_eq!(ticks(umath::floor_divide(&d, &reversed)), [0, 0, 0, 3, 0]);
        let (q, r) = umath::divmod(&d, span(-4)).unwrap();
        assert_eq!(ticks(Ok(q)), [1, -1, 0, -3, 0]);
        assert_eq!(ticks(Ok(r)), [-3, -1, 0, -3, NAT]);
        assert_eq!(ticks(umath::floor_divide(&d, -3i64)), [2, -1, 0, -3, NAT]);
        assert_eq!(ticks(umath::multiply(&d, 2i64)), [-14, 6, 0, 18, NAT]);
        assert_eq!(ticks(umath::multiply(&d, 0.5)), [-3, 1, 0, 4, NAT]);
        let first = times("m8[h]", &SPANS[..4], layout);
        let reduce = |f: &rustynumpy_core::ufunc::UFunc| {
            ticks(f.reduce_with(&first, &ReduceOpts::default()))
        };
        assert_eq!(reduce(&ufuncs::ADD), [5]);
        assert_eq!(reduce(&ufuncs::MAXIMUM), [9]);
        let sums = ufuncs::ADD.accumulate_with(&d, &AccumulateOpts::default());
        assert_eq!(ticks(sums), [-7, -4, -4, 5, NAT]);
        let limits = [0i64, 5].map(|v| NdArray::from_vec(vec![v]).astype("M8[h]").unwrap());
        let clip = |out: &NdArray| {
            let inputs = [&h, &limits[0], &limits[1]].map(Operand::from);
            let opts =
                UFuncOpts { out: [Some(out.clone())].into_iter().collect(), ..Default::default() };
            ufuncs::CLIP.call_with(&inputs, &opts).unwrap();
        };
        let out = room(h.dtype(), 5, layout);
        clip(&out);
        assert_eq!(ticks(Ok(out)), [0, 0, 5, NAT, 5]);
        clip(&h);
        assert_eq!(ticks(Ok(h)), [0, 0, 5, NAT, 5]);
    }
}

#[test]
fn functions() {
    let days = [15000, 15001, 15002, 15003, NAT];
    for layout in LAYOUTS {
        let d = times("M8[D]", &days, layout);
        assert_eq!(
            is_busday(&d).unwrap().to_vec::<bool>().unwrap(),
            [true, true, true, false, false]
        );
        let offsets = arranged(&NdArray::from_vec(vec![1i64, -2, 0, 5, 3]), layout);
        let forward =
            |out| BusdayOffsetOpts { roll: "forward".parse().unwrap(), out, ..Default::default() };
        let expected = [15001, 14999, 15002, 15012, NAT];
        assert_eq!(ticks(busday_offset_with(&d, &offsets, &forward(None))), expected);
        let out = room(&DType::from_text("M8[s]", false).unwrap(), 5, layout);
        busday_offset_with(&d, &offsets, &forward(Some(out.clone()))).unwrap();
        assert_eq!(ticks(out.astype("M8[D]")), expected);
        let begin = times("M8[D]", &days[..4], layout);
        let end = times("M8[D]", &[15000, 15007, 15014, 15021], layout);
        assert_eq!(ticks(busday_count(&begin, &end)), [0, 4, 8, 12]);
        let opts = BusdayOpts {
            holidays: Some(times("M8[D]", &[15002, 15000], layout)),
            ..Default::default()
        };
        let open = is_busday_with(&d, &opts).unwrap();
        assert_eq!(open.to_vec::<bool>().unwrap(), [false, true, false, false, false]);

        let h = times("M8[h]", &HOURS, layout);
        let mut opts = DatetimeAsStringOpts { timezone: "UTC".into(), ..Default::default() };
        let expected = "[1969-12-30T18Z 1970-01-01T00Z 1970-01-01T05Z NaT 1981-05-29T16Z]";
        assert_eq!(texts(datetime_as_string_with(&h, &opts)), expected);
        opts = DatetimeAsStringOpts { unit: Some("auto".into()), ..Default::default() };
        let expected = "[1969-12-30T18:00 1970-01-01 1970-01-01T05:00 NaT 1981-05-29T16:00]";
        assert_eq!(texts(datetime_as_string_with(&h, &opts)), expected);
    }
    let start = TimeSource::Str("2011-03-01".chars().map(u32::from).collect());
    let number = |v: i64| TimeSource::Int(v.into());
    let dtype = DType::from_text("M8[D]", false).unwrap();
    let days = arange(Some(&start), Some(&number(7)), Some(&number(3)), Some(&dtype));
    assert_eq!(ticks(days), [15034, 15037, 15040]);
}

/// Calls on times with one unit take a short cut from the second one on. Swapped operands do
/// not, and have to give the same.
#[test]
fn repeated_calls() {
    let native = LAYOUTS[0];
    let swapped = LAYOUTS[3];
    let operands = |layout: Layout| -> Vec<Operand> {
        vec![
            times("M8[h]", &HOURS, layout).into(),
            times("m8[h]", &SPANS, layout).into(),
            times("m8[m]", &SPANS, layout).into(),
            arranged(&NdArray::from_vec(vec![2i64, -3, 0, 1, 5]), layout).into(),
            arranged(&NdArray::from_vec(vec![0.5, -3., 0., 1e300, 5.]), layout).into(),
            3i64.into(),
            0.25.into(),
        ]
    };
    let functions = [
        &ufuncs::ADD,
        &ufuncs::SUBTRACT,
        &ufuncs::MULTIPLY,
        &ufuncs::DIVIDE,
        &ufuncs::FLOOR_DIVIDE,
        &ufuncs::REMAINDER,
        &ufuncs::LESS,
        &ufuncs::EQUAL,
        &ufuncs::MAXIMUM,
        &ufuncs::FMIN,
    ];
    let show = |ufunc: &UFunc, operands: &[Operand]| match ufunc
        .call_status(operands, &UFuncOpts::default())
    {
        Ok((out, flags)) => format!("{:?} {} {flags:?}", out[0].dtype(), out[0]),
        Err(e) => format!("{:?}", e.kind()),
    };
    // Miri is slow, and all functions take the same way.
    let functions = if cfg!(miri) { &functions[..1] } else { &functions[..] };
    let mut compared = 0;
    for ufunc in functions {
        for (a, x) in operands(native).iter().zip(operands(swapped)) {
            for (b, y) in operands(native).iter().zip(operands(swapped)) {
                let pair = [a.clone(), b.clone()];
                let long = show(ufunc, &[x.clone(), y]);
                compared += long.starts_with("dtype") as usize;
                for _ in 0..2 {
                    assert_eq!(show(ufunc, &pair), long, "{}", ufunc.name());
                }
            }
        }
    }
    assert!(compared > 10 * functions.len(), "{compared}");

    // Outputs that do not fit are left to the long way, too.
    let (d, h) = (times("m8[h]", &SPANS, native), times("M8[h]", &HOURS, native));
    let sum = ticks(umath::add(&h, &d));
    for (unit, factor) in [("M8[h]", 1), ("M8[m]", 60)] {
        for layout in LAYOUTS {
            let out = room(&DType::from_text(unit, false).unwrap(), 5, layout);
            ufuncs::ADD.call_into([(&h).into(), (&d).into()], &out).unwrap();
            let expected = sum.iter().map(|&v| if v == NAT { NAT } else { v * factor });
            assert_eq!(ticks(Ok(out)), expected.collect::<Vec<_>>());
        }
    }
    let out = room(&DType::from_text("m8[h]", false).unwrap(), 5, native);
    let error = ufuncs::ADD.call_into([(&h).into(), (&d).into()], &out).unwrap_err();
    assert!(error.to_string().contains("Cannot cast ufunc 'add' output"), "{error}");
}

/// Only the loops of ufuncs take any unit in place of none. NumPy converts values for a list of
/// positions to a time of their own unit first, but not those for a mask or for whole rows.
#[test]
fn positions_in_times_without_unit() {
    let list = |v: &[i64]| Index::Array(NdArray::from_vec(v.to_vec()));
    let assign = |to: &str, index: Index, from: &str| -> Result<Vec<i64>> {
        let target = times(to, &[NAT; 3], LAYOUTS[0]);
        target.set_index(&[index], times(from, &[1, 2], LAYOUTS[0]))?;
        Ok(ticks(Ok(target)))
    };
    let no_unit = |result: Result<Vec<i64>>| {
        let error = result.unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Value);
        let expected = "Cannot convert from specific units to generic units";
        assert!(error.to_string().contains(expected), "{error}");
    };
    for (to, from) in [("m8", "m8[D]"), ("m8", "M8[D]"), ("M8", "M8[D]"), ("M8", "m8[D]")] {
        no_unit(assign(to, list(&[2, 0]), from));
        // Wrong positions come first.
        assert_eq!(assign(to, list(&[0, 7]), from).unwrap_err().kind(), ErrorKind::Index);
        let mask = Index::Array(NdArray::from_vec(vec![true, false, true]));
        match to[..1] == from[..1] {
            true => no_unit(assign(to, mask, from)),
            false => assert_eq!(assign(to, mask, from).unwrap(), [1, NAT, 2]),
        }
    }
    assert_eq!(assign("m8", list(&[2, 0]), "m8").unwrap(), [2, NAT, 1]);
    assert_eq!(assign("m8[s]", list(&[2, 0]), "m8").unwrap(), [2, NAT, 1]);
    assert_eq!(assign("m8[s]", list(&[2, 0]), "m8[D]").unwrap(), [172800, NAT, 86400]);
}

/// A single value for a list of positions is converted before, also if it cannot get the dtype.
#[test]
fn one_value_for_positions_in_times() {
    for (to, from, expected) in [
        ("m8", "m8[D]", None),
        ("M8", "m8[D]", None),
        (">m8", "m8[D]", None),
        // NumPy forgets to swap the bytes.
        (">m8", "m8", Some([1, NAT, 1])),
        ("m8[s]", "m8[D]", Some([86400, NAT, 86400])),
    ] {
        let target = times(to, &[NAT; 3], LAYOUTS[0]);
        let value = times(from, &[1], LAYOUTS[0]).reshape(()).unwrap();
        let index = [Index::Array(NdArray::from_vec(vec![2i64, 0]))];
        let result = target.set_index(&index, value);
        assert_eq!(result.is_ok(), expected.is_some(), "{to} {from}");
        assert_eq!(ticks(Ok(target)), expected.unwrap_or([NAT; 3]), "{to} {from}");
    }
}
