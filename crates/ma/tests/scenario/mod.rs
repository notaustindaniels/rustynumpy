//! The interpreter for the scenarios of `tools/golden/ma_scenario.py`: steps on named masked
//! arrays, and the state of all of them after every step.

#![allow(dead_code, reason = "every test file uses a part of it")]

mod text;

use std::collections::BTreeMap;

use rustynumpy_core::array::{AstypeOpts, ReshapeOpts};
use rustynumpy_core::create::{self, IntoArray, Nested};
use rustynumpy_core::dtype::{DType, StructBuilder};
use rustynumpy_core::index::funcs::DiagonalOpts;
use rustynumpy_core::object::{ObjectRef, runtime};
use rustynumpy_core::printing::item_repr;
use rustynumpy_core::pyint::PyInt;
use rustynumpy_core::{Axis, Index, NdArray, Order, Result, Scalar};
use rustynumpy_ma::array::{
    self, CopyOpts, FixInvalidOpts, MVoidOpts, MaArrayOpts, MaCountOpts, MaList, MaViewOpts,
    MaskedArrayOpts, MaskedObjectOpts, MaskedValuesOpts, asanyarray_with, asarray_with,
    common_fill_value, filled, filled_default, flatten_structured_array, fromflex, getdata, is_ma,
    is_masked_array, isarray, set_fill_value,
};
use rustynumpy_ma::masks::{harden_mask, soften_mask};
use rustynumpy_ma::{MASKED, MVoid, MaArg, Mask, MaskArg, MaskedArray, MaskedValue};
use rustynumpy_testkit::{Arg, Value, adapt};

pub type Registers = BTreeMap<String, MaskedArray>;

fn copied(a: NdArray) -> NdArray {
    a.copy_order(Order::K).unwrap()
}

/// The entry of a dict with one key, which stands for something that a golden file cannot hold.
pub fn special(v: &Value) -> Option<(String, &Value)> {
    let Value::Dict(items) = v else { return None };
    let [(Value::Str(key), value)] = &items[..] else { return None };
    Some((key.iter().filter_map(|&c| char::from_u32(c)).collect(), value))
}

pub fn text(v: &Value) -> String {
    match v {
        Value::Str(s) => s.iter().filter_map(|&c| char::from_u32(c)).collect(),
        v => panic!("expected a string, got a {}", v.type_name()),
    }
}

pub fn register<'a>(regs: &'a Registers, name: &Value) -> &'a MaskedArray {
    regs.get(&text(name)).expect("a register that exists")
}

/// A value without masked arrays in it.
pub fn nested(v: &Value) -> Nested {
    match v {
        Value::Array(a) => copied(a.clone()).into_nested(),
        Value::NpScalar(a) => Nested::Scalars(a.clone()),
        Value::Int(v) => PyInt::from(v.clone()).into_nested(),
        Value::Str(s) => Nested::Values(NdArray::from_scalar(&Scalar::Str(s.clone()))),
        Value::Bytes(s) => Nested::Values(NdArray::from_scalar(&Scalar::Bytes(s.clone()))),
        Value::None => ObjectRef::NONE.into_nested(),
        Value::List(v) => Nested::List(v.iter().map(nested).collect()),
        Value::Tuple(v) => Nested::Tuple(v.iter().map(nested).collect()),
        v => match adapt::value_to_array(v) {
            Some(a) => Nested::Values(a),
            None => panic!("a {} as an argument", v.type_name()),
        },
    }
}

fn has_special(v: &Value) -> bool {
    match v {
        Value::List(v) | Value::Tuple(v) => v.iter().any(has_special),
        v => special(v).is_some(),
    }
}

/// An argument for data.
pub fn value(regs: &Registers, v: &Value) -> MaArg {
    let items = |v: &Value| match v {
        Value::List(v) | Value::Tuple(v) => v.iter().map(|v| value(regs, v)).collect(),
        _ => panic!("expected a list"),
    };
    match special(v) {
        Some((kind, v)) => match kind.as_str() {
            "ref" => register(regs, v).into(),
            "data" => register(regs, v).data().into(),
            "mask" => register(regs, v).mask().as_array().expect("a mask").into(),
            "masked" => MASKED.into(),
            "nomask" => (&Scalar::Bool(false)).into(),
            "list" => MaArg::List(items(v)),
            "tuple" => MaArg::Tuple(items(v)),
            kind => panic!("unknown argument {kind}"),
        },
        None => match v {
            Value::List(_) if has_special(v) => MaArg::List(items(v)),
            Value::Tuple(_) if has_special(v) => MaArg::Tuple(items(v)),
            v => MaArg::Nested(nested(v)),
        },
    }
}

/// An argument for a mask.
pub fn mask(regs: &Registers, v: &Value) -> MaskArg {
    match special(v) {
        Some((kind, _)) if kind == "nomask" => MaskArg::NoMask,
        Some((kind, v)) if kind == "mask" => register(regs, v).mask().into(),
        Some(_) => value(regs, v).into(),
        None => match v {
            Value::None => MaskArg::All(false),
            v if has_special(v) => value(regs, v).into(),
            v => nested(v).into(),
        },
    }
}

pub fn array_value(a: &NdArray) -> Value {
    Value::Array(copied(a.clone()))
}

fn state(kind: &str, a: &MaskedArray) -> Value {
    Value::from((
        kind,
        array_value(a.data()),
        a.mask().as_array().map(array_value),
        a.raw_fill_value().map(array_value),
        (a.hard_mask(), a.shared_mask()),
    ))
}

/// A masked array with its attributes, as a step returns it.
pub fn masked_value(a: &MaskedArray) -> Value {
    state("array", a)
}

pub fn mask_value(m: &Mask) -> Value {
    m.as_array().map_or_else(|| "nomask".into(), array_value)
}

fn record_value(r: &MVoid) -> Value {
    state("record", r.as_array())
}

/// Python's numbers and texts are recorded as such, everything else as its `repr`.
fn object_value(a: &NdArray) -> Value {
    let Ok(Scalar::Object(v)) = a.to_scalar() else { panic!("{a:?} holds an object") };
    let dtype = match runtime().type_name(&v).as_str() {
        "complex" => DType::C128,
        "float" => DType::F64,
        "str" => DType::str_(0),
        "bytes" => DType::bytes(0),
        _ => return Value::NpScalar(a.clone()),
    };
    match a.astype(dtype).and_then(|a| a.to_scalar()).unwrap() {
        Scalar::C128(v) => Value::Complex(v),
        Scalar::F64(v) => Value::Float(v),
        Scalar::Str(v) => Value::Str(v),
        Scalar::Bytes(v) => Value::Bytes(v),
        v => unreachable!("{v:?}"),
    }
}

pub fn result_value(v: &MaskedValue) -> Value {
    match v {
        MaskedValue::Masked => "masked".into(),
        MaskedValue::Value(a) if a.dtype().has_fields() => array_value(a),
        MaskedValue::Value(a) if a.ndim() == 0 && a.dtype().kind() == 'O' => object_value(a),
        MaskedValue::Value(a) => Value::NpScalar(a.clone()),
        MaskedValue::Array(a) => state("array", a),
        MaskedValue::Record(r) => record_value(r),
        v => panic!("{v:?}"),
    }
}

fn list_value(v: &MaList) -> Result<Value> {
    let list = |v: &[MaList]| -> Result<Value> {
        Ok(Value::List(v.iter().map(list_value).collect::<Result<_>>()?))
    };
    Ok(match v {
        MaList::None => Value::None,
        MaList::List(v) => list(v)?,
        MaList::Tuple(v) => Value::Dict(vec![("tuple".into(), list(v)?)]),
        MaList::Array(a) => Value::Dict(vec![("array".into(), array_value(a))]),
        // Null bytes at the end count here, unlike in arrays of bytes.
        MaList::Item(Scalar::Bytes(v)) if !v.is_empty() => {
            let a = NdArray::from(v.clone()).view_dtype(DType::void(v.len()))?.i(0)?;
            Value::str(&item_repr(&a)?)
        }
        MaList::Item(v) => match item_repr(&NdArray::from_scalar(v))? {
            text if text == "None" => Value::None,
            text => Value::str(&text),
        },
    })
}

/// What a step gave.
#[allow(clippy::large_enum_variant, reason = "few of them exist")]
pub enum Outcome {
    Nothing,
    Array(MaskedArray),
    Value(Value),
}
impl From<MaskedArray> for Outcome {
    fn from(a: MaskedArray) -> Outcome {
        Outcome::Array(a)
    }
}
impl From<NdArray> for Outcome {
    fn from(a: NdArray) -> Outcome {
        Outcome::Value(array_value(&a))
    }
}
impl From<()> for Outcome {
    fn from((): ()) -> Outcome {
        Outcome::Nothing
    }
}
impl From<MaskedValue> for Outcome {
    fn from(v: MaskedValue) -> Outcome {
        match v {
            MaskedValue::Array(a) => Outcome::Array(a),
            v => Outcome::Value(result_value(&v)),
        }
    }
}

/// Values without dimensions are scalars in NumPy.
pub fn scalar(a: NdArray) -> Outcome {
    if a.ndim() == 0 && !a.dtype().has_fields() {
        return Outcome::Value(result_value(&MaskedValue::Value(a)));
    }
    a.into()
}

/// The entries of an index. The layout of arrays decides about the text of some errors.
fn entries(index: &Arg) -> Vec<Index> {
    let entry = |i| match i {
        Index::Array(a) => Index::Array(copied(a)),
        i => i,
    };
    index.clone().index().into_iter().map(entry).collect()
}

pub struct Args<'a> {
    pub regs: &'a Registers,
    pub items: Vec<Arg<'a>>,
    pub named: Vec<(String, Arg<'a>)>,
}

impl<'a> Args<'a> {
    pub fn get(&self, i: usize, name: &str) -> Option<Arg<'a>> {
        let named = || self.named.iter().find(|(k, _)| k == name).map(|(_, v)| v.clone());
        self.items.get(i).cloned().or_else(named)
    }
    pub fn arg(&self, i: usize) -> Arg<'a> {
        self.items[i].clone()
    }
    pub fn value(&self, i: usize) -> MaArg {
        value(self.regs, &self.arg(i).value())
    }
    pub fn opt_value(&self, i: usize, name: &str) -> Option<MaArg> {
        let v = self.get(i, name).filter(|v| !v.is_none())?;
        Some(value(self.regs, &v.value()))
    }
    pub fn order(&self, i: usize, default: Order) -> Order {
        self.get(i, "order").and_then(|v| v.opt_order()).unwrap_or(default)
    }
    pub fn flag(&self, name: &str, default: bool) -> bool {
        self.get(usize::MAX, name).map_or(default, |v| v.bool())
    }
    pub fn dtype(&self, i: usize) -> Option<DType> {
        self.get(i, "dtype").and_then(|v| v.opt_dtype())
    }
    pub fn axis(&self, i: usize) -> Axis {
        self.get(i, "axis").map_or(Axis::None, |v| v.axis())
    }

    fn copy_opts(&self) -> CopyOpts {
        CopyOpts { copy: self.flag("copy", true), ..Default::default() }
    }

    /// An index, and the register if it is a masked array.
    fn index(&self, i: usize) -> (Vec<Index>, Option<&'a MaskedArray>) {
        let arg = self.arg(i);
        match special(&arg.value()) {
            Some((_, name)) => (Vec::new(), Some(register(self.regs, name))),
            None => (entries(&arg), None),
        }
    }
}

/// The arguments of the constructor, in the order of `np.ma.MaskedArray`.
fn constructor(args: &Args, hard_mask: Option<bool>) -> MaskedArrayOpts {
    MaskedArrayOpts {
        mask: args.get(1, "mask").map_or(MaskArg::NoMask, |m| mask(args.regs, &m.value())),
        dtype: args.dtype(2),
        copy: args.flag("copy", false),
        ndmin: args.get(9, "ndmin").map_or(0, |v| v.isize()),
        fill_value: args.opt_value(9, "fill_value"),
        keep_mask: args.flag("keep_mask", true),
        hard_mask: match args.get(9, "hard_mask") {
            Some(v) if v.is_none() => None,
            Some(v) => Some(v.bool()),
            None => hard_mask,
        },
        shrink: args.flag("shrink", true),
        order: args.order(9, Order::K),
        ..Default::default()
    }
}

fn make(op: &str, args: &Args) -> Result<Option<Outcome>> {
    let data = || args.value(0);
    Ok(Some(match op {
        "new" => MaskedArray::new_with(data(), &constructor(args, None))?.into(),
        "ma_array" => {
            let o = constructor(args, MaArrayOpts::default().hard_mask);
            let opts = MaArrayOpts {
                dtype: o.dtype,
                copy: o.copy,
                order: o.order,
                mask: o.mask,
                fill_value: o.fill_value,
                keep_mask: o.keep_mask,
                hard_mask: o.hard_mask,
                shrink: o.shrink,
                ndmin: o.ndmin,
                ..Default::default()
            };
            array::array_with(data(), &opts)?.into()
        }
        "asarray" => asarray_with(data(), args.dtype(1).as_ref(), args.order(2, Order::C))?.into(),
        "asanyarray" => {
            asanyarray_with(data(), args.dtype(1).as_ref(), args.order(2, Order::K))?.into()
        }
        "ma_copy" if data().is_masked_constant() => MaskedValue::from(MASKED).into(),
        "ma_copy" => array::copy(data())?.into(),
        "getdata" => getdata(data())?.into(),
        "fromflex" => fromflex(&data().to_ndarray()?)?.into(),
        "flatten_structured_array" => match flatten_structured_array(data())? {
            MaskedValue::Value(a) => a.into(),
            v => v.into(),
        },
        "isMaskedArray" => {
            let result = is_masked_array(data());
            assert_eq!((is_ma(data()), isarray(data())), (result, result));
            Outcome::Value(result.into())
        }
        "mvoid" => Outcome::Value(record_value(&mvoid(args)?)),
        "mvoid_str" => {
            let record = mvoid(args)?;
            let _lock = text::option_lock();
            Outcome::Value(Value::str(&record.to_str()?))
        }
        "masked_where" => {
            let condition = mask(args.regs, &args.arg(0).value());
            array::masked_where_with(condition, args.value(1), &args.copy_opts())?.into()
        }
        "masked_greater" => {
            array::masked_greater_with(data(), args.value(1), &args.copy_opts())?.into()
        }
        "masked_greater_equal" => {
            array::masked_greater_equal_with(data(), args.value(1), &args.copy_opts())?.into()
        }
        "masked_less" => array::masked_less_with(data(), args.value(1), &args.copy_opts())?.into(),
        "masked_less_equal" => {
            array::masked_less_equal_with(data(), args.value(1), &args.copy_opts())?.into()
        }
        "masked_equal" => {
            array::masked_equal_with(data(), args.value(1), &args.copy_opts())?.into()
        }
        "masked_not_equal" => {
            array::masked_not_equal_with(data(), args.value(1), &args.copy_opts())?.into()
        }
        "masked_inside" => {
            let (v1, v2) = (args.value(1), args.value(2));
            array::masked_inside_with(data(), v1, v2, &args.copy_opts())?.into()
        }
        "masked_outside" => {
            let (v1, v2) = (args.value(1), args.value(2));
            array::masked_outside_with(data(), v1, v2, &args.copy_opts())?.into()
        }
        "masked_object" => {
            let (copy, shrink) = (args.flag("copy", true), args.flag("shrink", true));
            let opts = MaskedObjectOpts { copy, shrink, ..Default::default() };
            array::masked_object_with(data(), args.value(1), &opts)?.into()
        }
        "masked_values" => {
            let mut opts = MaskedValuesOpts {
                copy: args.flag("copy", true),
                shrink: args.flag("shrink", true),
                ..Default::default()
            };
            if let Some(rtol) = args.get(9, "rtol") {
                opts.rtol = rtol.operand();
            }
            if let Some(atol) = args.get(9, "atol") {
                opts.atol = atol.operand();
            }
            array::masked_values_with(data(), args.value(1), &opts)?.into()
        }
        "masked_invalid" => array::masked_invalid_with(data(), &args.copy_opts())?.into(),
        "fix_invalid" => {
            let opts = FixInvalidOpts {
                mask: args.get(9, "mask").map_or(MaskArg::NoMask, |m| mask(args.regs, &m.value())),
                copy: args.flag("copy", true),
                fill_value: args.opt_value(9, "fill_value"),
                ..Default::default()
            };
            array::fix_invalid_with(data(), &opts)?.into()
        }
        "ma_filled" => match args.items.len() {
            1 => filled_default(data())?.into(),
            _ => filled(data(), args.value(1))?.into(),
        },
        "common_fill_value" => match common_fill_value(data(), args.value(1))? {
            Some(v) => scalar(v),
            None => ().into(),
        },
        _ => return Ok(None),
    }))
}

fn mvoid(args: &Args) -> Result<MVoid> {
    let opts = MVoidOpts {
        mask: args.get(1, "mask").map_or(MaskArg::NoMask, |m| match m.value() {
            // This one is not the same as `False` here.
            Value::None => MaArg::from(ObjectRef::NONE).into(),
            m => mask(args.regs, &m),
        }),
        dtype: args.dtype(9),
        fill_value: args.opt_value(9, "fill_value"),
        hard_mask: args.flag("hardmask", false),
        copy: args.flag("copy", false),
        ..Default::default()
    };
    MVoid::new_with(args.value(0), &opts)
}

fn read(op: &str, x: &MaskedArray, args: &Args) -> Result<Option<Outcome>> {
    let int = |i: usize, default: isize| args.items.get(i).map_or(default, |v| v.clone().isize());
    Ok(Some(match op {
        "get" => match args.index(0) {
            (_, Some(index)) => x.i(index)?.into(),
            (index, None) => x.index(&index)?.into(),
        },
        "write_data" => {
            x.data().set_index(&args.arg(0).index(), nested(&args.arg(1).value()))?.into()
        }
        "write_mask" => match x.mask() {
            Mask::NoMask => panic!("no mask to write to"),
            Mask::Array(m) => {
                m.set_index(&args.arg(0).index(), nested(&args.arg(1).value()))?.into()
            }
        },
        "full_mask" => x.full_mask()?.into(),
        "recordmask" => match x.recordmask()? {
            // `np.all` gives a scalar for an array without elements.
            Mask::Array(m) if m.ndim() == 0 && x.ndim() > 0 => scalar(m),
            m => Outcome::Value(mask_value(&m)),
        },
        "fill_value" => scalar(x.fill_value()?),
        "set_fill_value" => match args.opt_value(0, "") {
            Some(v) => x.set_fill_value(v)?.into(),
            None => x.reset_fill_value()?.into(),
        },
        "ma_set_fill_value" => set_fill_value(x, args.value(0))?.into(),
        "filled" => match args.opt_value(0, "") {
            Some(v) => x.filled(v)?.into(),
            None => x.filled_default()?.into(),
        },
        "compressed" => x.compressed()?.into(),
        "count" => {
            let keepdims = args.flag("keepdims", false);
            let count =
                x.count_with(args.axis(0), &MaCountOpts { keepdims, ..Default::default() })?;
            // Python's `int` where NumPy does not need to add anything up.
            let is_int = x.mask().is_nomask() && (x.ndim() == 0 || args.axis(0).is_none());
            if is_int && !(keepdims && x.ndim() > 0) {
                Outcome::Value(count.item::<i64>()?.into())
            } else if x.mask().is_nomask() {
                count.into()
            } else {
                scalar(count)
            }
        }
        "view" => {
            let dtype = args.dtype(9);
            let fill_value = args.opt_value(9, "fill_value");
            x.view_with(&MaViewOpts { dtype, fill_value, ..Default::default() })?.into()
        }
        "copy" => x.copy_order(args.order(0, Order::C))?.into(),
        "astype" => {
            let opts = AstypeOpts {
                copy: args.flag("copy", true),
                order: args.order(9, Order::K),
                casting: args
                    .get(9, "casting")
                    .map_or(AstypeOpts::default().casting, |v| v.casting()),
                ..Default::default()
            };
            x.astype_with(args.arg(0).dtype(), &opts)?.into()
        }
        "reshape" => {
            let copy = args.get(9, "copy").map(|v| v.bool());
            let opts = ReshapeOpts { order: args.order(9, Order::C), copy, ..Default::default() };
            x.reshape_with(args.arg(0).isizes(), &opts)?.into()
        }
        "ravel" => x.ravel_order(args.order(0, Order::C))?.into(),
        "flatten" => x.flatten_order(args.order(0, Order::C))?.into(),
        "T" => x.t()?.into(),
        "mT" => x.m_t()?.into(),
        "transpose" => x.transpose(args.axis(0))?.into(),
        "swapaxes" => x.swapaxes(int(0, 0), int(1, 0))?.into(),
        "squeeze" => x.squeeze(args.axis(0))?.into(),
        "repeat" => x.repeat(nested(&args.arg(0).value()), args.axis(1))?.into(),
        "diagonal" => {
            let (offset, axis1, axis2) = (int(0, 0), int(1, 0), int(2, 1));
            x.diagonal_with(&DiagonalOpts { offset, axis1, axis2, ..Default::default() })?.into()
        }
        "record_get" => {
            let index = args.arg(1).index().remove(0);
            record(x, &args.arg(0))?.get(index)?.into()
        }
        "record_set" => {
            let index = args.arg(1).index().remove(0);
            record(x, &args.arg(0))?.set(index, args.value(2))?.into()
        }
        "record_filled" => match args.opt_value(1, "") {
            Some(v) => record(x, &args.arg(0))?.filled(v)?.into(),
            None => record(x, &args.arg(0))?.filled_default()?.into(),
        },
        "record_tolist" => Outcome::Value(list_value(&record(x, &args.arg(0))?.tolist()?)?),
        "record_iter" => {
            let items = record(x, &args.arg(0))?.iter()?;
            Outcome::Value(Value::List(
                items.map(|v| Ok(element_value(&v?))).collect::<Result<_>>()?,
            ))
        }
        "record_len" => Outcome::Value((record(x, &args.arg(0))?.len()? as i64).into()),
        "str" | "repr" | "format" | "format_get" | "record_str" | "record_repr" => {
            Outcome::Value(Value::str(&text::text(op, x, args)?))
        }
        "tolist" => Outcome::Value(list_value(&match args.opt_value(0, "") {
            Some(v) => x.tolist_filled(v)?,
            None => x.tolist()?,
        })?),
        "tobytes" => Outcome::Value(Value::Bytes(match args.opt_value(0, "") {
            Some(v) => x.tobytes_filled(v, args.order(1, Order::C))?,
            None => x.tobytes(args.order(1, Order::C))?,
        })),
        "tofile" => x.tofile()?.into(),
        "toflex" => x.toflex()?.into(),
        "torecords" => x.torecords()?.into(),
        "flat_get" => x.flat()?.get(entries(&args.arg(0)))?.into(),
        "flat_set" => x.flat()?.set(entries(&args.arg(0)), args.value(1))?.into(),
        "flat_iter" => {
            let items = x.flat()?.map(|v| Ok(result_value(&v?)));
            Outcome::Value(Value::List(items.collect::<Result<_>>()?))
        }
        _ => return Ok(None),
    }))
}

/// A field that iterating over a record gives, which can have dimensions.
fn element_value(v: &MaskedValue) -> Value {
    match v {
        MaskedValue::Value(a) if a.ndim() > 0 => array_value(a),
        v => result_value(v),
    }
}

fn record(x: &MaskedArray, index: &Arg) -> Result<MVoid> {
    match x.index(&index.clone().index())? {
        MaskedValue::Record(r) => Ok(r),
        v => panic!("{v:?} is no record"),
    }
}

fn change(op: &str, x: &mut MaskedArray, args: &Args) -> Result<()> {
    let mask_arg = || mask(args.regs, &args.arg(0).value());
    match op {
        "set" => match args.index(0) {
            (_, Some(index)) => x.set_i(index, args.value(1)),
            (index, None) => x.set_index(&index, args.value(1)),
        },
        "set_flat" => x.set_flat(args.value(0)),
        "set_mask" => x.set_mask(mask_arg()),
        "set_recordmask" => x.set_recordmask(mask_arg()),
        "harden" => {
            x.harden_mask();
            Ok(())
        }
        "soften" => {
            x.soften_mask();
            Ok(())
        }
        "ma_harden" => {
            harden_mask(x);
            Ok(())
        }
        "ma_soften" => {
            soften_mask(x);
            Ok(())
        }
        "mask_where" => x.mask_where(mask_arg()),
        "unshare" => x.unshare_mask().map(drop),
        "shrink" => x.shrink_mask().map(drop),
        "set_dtype" => x.set_dtype(args.arg(0).dtype()),
        "set_shape" => x.set_shape(args.arg(0).isizes()),
        "resize" => x.resize(args.arg(0).isizes()),
        op => panic!("unknown step {op}"),
    }
}

/// Does an argument name a register that does not exist, because its step failed?
fn missing(regs: &Registers, v: &Value) -> bool {
    match special(v) {
        Some((kind, v)) => match kind.as_str() {
            "ref" | "data" => !regs.contains_key(&text(v)),
            "mask" => regs.get(&text(v)).is_none_or(|a| a.mask().is_nomask()),
            _ => missing(regs, v),
        },
        None => match v {
            Value::List(v) | Value::Tuple(v) => v.iter().any(|v| missing(regs, v)),
            _ => false,
        },
    }
}

/// Steps of a test of its own: the name of the step, the registers, the target and the arguments.
/// `None` for steps that it does not know.
pub type Extra = fn(&str, &mut Registers, &Arg, &Args) -> Option<Result<Outcome>>;

/// Apply one step.
fn step(regs: &mut Registers, step: Vec<Arg>, extra: Extra) -> Result<Outcome> {
    let [op, dest, target, args, kwargs]: [Arg; 5] = step.try_into().ok().expect("5 parts");
    let snapshot = regs.clone();
    let op = op.str();
    let args = Args { regs: &snapshot, items: args.items(), named: kwargs.entries() };
    let no_register = || Ok(Outcome::Value("no register".into()));
    let mut values = args.items.iter().chain(args.named.iter().map(|(_, v)| v));
    if values.any(|v| missing(&snapshot, &v.clone().value())) {
        return no_register();
    }
    let mut out = make(&op, &args)?;
    if out.is_none() {
        out = extra(&op, regs, &target, &args).transpose()?;
    }
    if out.is_none() {
        let Some(x) = regs.get_mut(&target.str()) else { return no_register() };
        out = read(&op, x, &args)?;
        if out.is_none() {
            change(&op, x, &args)?;
        }
    }
    let out = out.unwrap_or(Outcome::Nothing);
    if let (Outcome::Array(a), false) = (&out, dest.is_none()) {
        regs.insert(dest.str(), a.clone());
    }
    Ok(out)
}

/// Run all steps: what each gave, and the registers after it.
pub fn run(steps: Vec<Arg>) -> Value {
    run_with(steps, |_, _, _, _| None)
}

/// [`run`] for a test with more kinds of steps.
pub fn run_with(steps: Vec<Arg>, extra: Extra) -> Value {
    let mut regs = Registers::new();
    let mut out = Vec::new();
    for s in steps {
        let result = match step(&mut regs, s.items(), extra) {
            Ok(Outcome::Nothing) => Value::None,
            Ok(Outcome::Array(a)) => state("array", &a),
            Ok(Outcome::Value(v)) => v,
            Err(e) => Value::from(("error", adapt::error_name(&e), e.message().into_owned())),
        };
        let states = regs.iter().map(|(name, a)| (Value::str(name), state("array", a))).collect();
        out.push(Value::Tuple(vec![result, Value::Dict(states)]));
    }
    Value::List(out)
}

/// The arrays that `tools/golden/gen_masks.py` uses by name.
pub fn named_arrays() -> Registers {
    let mut ab = StructBuilder::new(false);
    ab.push("a", None, DType::I32).unwrap();
    ab.push("b", None, DType::F64).unwrap();
    let ab = ab.finish().unwrap();
    let opts = create::ArrayOpts { dtype: Some(ab), ..Default::default() };
    let records = create::array_with([(1, 2.5), (0, 0.0)], &opts).unwrap();
    let make = |data: MaArg, mask: MaskArg| MaskedArray::with_mask(data, mask).unwrap();
    let records = make(records.into(), [(true, false), (false, false)].into());
    [
        ("x", make([1.5, 2.0, 3.0].into(), [true, false, false].into())),
        ("none", make([0i64, 5].into(), MaskArg::NoMask)),
        ("false", make([0i64, 5].into(), [false, false].into())),
        ("ab", records),
        ("b", make([true, false, false].into(), [false, true, false].into())),
        ("one", make(3i64.into(), true.into())),
    ]
    .map(|(name, a)| (name.to_owned(), a))
    .into()
}
