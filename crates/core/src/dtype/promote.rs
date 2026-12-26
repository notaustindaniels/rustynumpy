//! Promotion and cast safety of dtypes (`common_dtype.c`, `convert_datatype.c`,
//! `abstractdtypes.c`, the promotion slots of `dtypemeta.c`).
//!
//! Promotion has two steps. The *class* of the result follows from the classes of
//! the inputs ([`promote_classes`]). If that class has parameters, all inputs are
//! converted to it and their lengths, units or fields are combined (`instance`).

mod instance;
mod query;

pub use instance::{cast_dtype_to_class, common_instance};
pub use query::{
    ResultArg, can_cast, can_cast_dtypes, can_cast_to_class, can_cast_weak, concatenation_dtype,
    min_scalar_type, promote_to_class, promote_types, result_type, weak_cast_error, weak_dtype_for,
};

use std::fmt::Write;

use smallvec::SmallVec;

use super::TypeNum::*;
use super::{DTypeClass, LEGACY_TYPES, TypeNum, UserClass};
use crate::error::Result;
use crate::{bail, err};

/// Is the cast between two builtin classes safe (`np.can_cast(a, b)`), leaving
/// lengths and units aside?
pub const fn can_cast_types(from: TypeNum, to: TypeNum) -> bool {
    SAFE_CASTS[from as usize] >> to as u32 & 1 != 0
}

/// Bit `to` of row `from` tells whether the cast is safe.
static SAFE_CASTS: [u32; User as usize + 1] = {
    let mut table = [0; User as usize + 1];
    let mut i = 0;
    while i < table.len() * table.len() {
        let (from, to) = (i / table.len(), i % table.len());
        if is_safe_cast(numbered(from), numbered(to)) {
            table[from] |= 1 << to;
        }
        i += 1;
    }
    table
};

/// The type whose place in the enumeration is `index`.
const fn numbered(index: usize) -> TypeNum {
    match index {
        0..LEGACY => LEGACY_TYPES[index],
        LEGACY => VString,
        _ => User,
    }
}
const LEGACY: usize = LEGACY_TYPES.len();

const fn is_safe_cast(from: TypeNum, to: TypeNum) -> bool {
    let (f, t) = (from.canonical(), to.canonical());
    if f as u8 == t as u8 {
        return true;
    }
    match f {
        String => matches!(t, Object | Unicode | Void),
        Unicode => matches!(t, Object | Void),
        Void | VString => matches!(t, Object),
        DateTime | TimeDelta => matches!(t, Object | Void | VString),
        Object | User => false,
        _ => match t {
            Object | String | Unicode | Void | VString => true,
            Bool | DateTime | User => false,
            TimeDelta => f.is_bool() || f.is_signed() || (f.is_unsigned() && f.itemsize() < 8),
            _ => f.is_bool() || numeric_fits(f, t),
        },
    }
}

const fn numeric_fits(f: TypeNum, t: TypeNum) -> bool {
    let (fs, ts) = (f.itemsize(), t.real_part().itemsize());
    if f.is_unsigned() {
        if t.is_unsigned() {
            fs <= ts
        } else if t.is_signed() {
            fs < ts
        } else {
            fs < ts || (fs == ts && fs >= 8)
        }
    } else if f.is_signed() {
        if t.is_signed() {
            fs <= ts
        } else if t.is_unsigned() {
            false
        } else {
            fs < ts || (fs == ts && fs >= 8)
        }
    } else if f.is_float() {
        (t.is_float() || t.is_complex()) && fs <= ts
    } else {
        t.is_complex() && f.real_part().itemsize() <= ts
    }
}

/// Smallest builtin class both inputs can be cast to safely
/// ([`promote_types`], leaving lengths and units aside), or `None` if NumPy
/// raises a `DTypePromotionError`.
pub fn promote_type_nums(a: TypeNum, b: TypeNum) -> Option<TypeNum> {
    if a == b {
        return (a != User).then_some(a);
    }
    // `a` is the one that comes last in this list; it decides.
    let rank = |t| match t {
        Object => 7,
        User => 6,
        VString => 5,
        DateTime => 4,
        TimeDelta => 3,
        Void => 2,
        Unicode | String => 1,
        _ => 0,
    };
    let (a, b) = if rank(a) >= rank(b) { (a, b) } else { (b, a) };
    match a {
        Object => return Some(Object),
        User | Void => return None,
        VString => return (b == Unicode).then_some(VString),
        DateTime => return (b == TimeDelta).then_some(DateTime),
        TimeDelta => {
            let fits = b.is_bool() || b.is_integer() && can_cast_types(b, TimeDelta);
            return fits.then_some(TimeDelta);
        }
        Unicode => return Some(Unicode),
        String => return Some(if b == Unicode { Unicode } else { String }),
        _ => {}
    }
    // Higher type number wins between equivalent types (long/longlong, ...).
    if a.canonical() == b.canonical() {
        return Some(a.max(b));
    }
    if can_cast_types(a, b) {
        return Some(b);
    }
    if can_cast_types(b, a) {
        return Some(a);
    }
    // Candidates from small to large; the first that holds both wins.
    const ORDER: [TypeNum; 13] = [
        Short,
        Int,
        Long,
        LongLong,
        Half,
        Float,
        Double,
        LongDouble,
        CFloat,
        CDouble,
        CLongDouble,
        UShort,
        UInt,
    ];
    ORDER.into_iter().find(|&t| can_cast_types(a, t) && can_cast_types(b, t))
}

/// What `class` knows about being combined with `other`: the class of the result, or
/// `None` to let `other` answer (the `common_dtype` slot).
fn ask(class: DTypeClass, other: DTypeClass) -> Result<Option<DTypeClass>> {
    if class == other {
        return Ok(Some(class));
    }
    let num = match class {
        DTypeClass::Concrete(num) => num,
        DTypeClass::User(user) => return ask_user(user, other),
        _ => return ask_weak(class, other),
    };
    let other_num = other.type_num();
    let known = match num {
        Object => true,
        VString => other_num == Some(Unicode),
        String | Unicode => {
            other_num.is_some_and(|other| other.is_number() || (num == Unicode && other == String))
        }
        DateTime => other_num == Some(TimeDelta),
        _ => false,
    };
    if known {
        return Ok(Some(class));
    }
    if matches!(num, VString | String | Unicode) {
        return Ok(None);
    }
    Ok(match other {
        DTypeClass::PyInt => {
            let fits = num.is_integer() || num.is_float() || num.is_complex() || num == TimeDelta;
            fits.then_some(class)
        }
        DTypeClass::PyFloat => (num.is_float() || num.is_complex()).then_some(class),
        DTypeClass::PyComplex => match num {
            Half | Float => Some(CFloat.into()),
            Double => Some(CDouble.into()),
            LongDouble => Some(CLongDouble.into()),
            _ => num.is_complex().then_some(class),
        },
        // The larger type number answers, and strings are left to the string classes.
        DTypeClass::Concrete(other)
            if other < num && !matches!(other, String | Unicode | DateTime) =>
        {
            promote_type_nums(num, other).map(DTypeClass::from)
        }
        _ => None,
    })
}

/// [`ask`] for the class of a Python number.
fn ask_weak(class: DTypeClass, other: DTypeClass) -> Result<Option<DTypeClass>> {
    // Old style dtypes were not written with Python numbers in mind: try what the number
    // could be. An error only counts if nothing else can be tried.
    let user = |candidates: &[TypeNum]| {
        let DTypeClass::User(user) = other else { return Ok(None) };
        if !user.get().is_legacy() {
            return Ok(None);
        }
        let mut last = Ok(None);
        for &num in candidates {
            last = ask_user(user, num.into());
            if let Ok(Some(_)) = last {
                return last;
            }
        }
        // NumPy clears the last error for integers.
        if class == DTypeClass::PyInt { Ok(None) } else { last }
    };
    let small = other.type_num().is_some_and(|num| num.is_bool() || num.is_integer());
    match class {
        DTypeClass::PyInt if other == Bool => Ok(Some(Long.into())),
        DTypeClass::PyInt => user(&[UByte, Byte, Long]),
        DTypeClass::PyFloat if small => Ok(Some(Double.into())),
        DTypeClass::PyFloat if other == DTypeClass::PyInt => Ok(Some(class)),
        DTypeClass::PyFloat => user(&[Half, Double]),
        _ if small => Ok(Some(CDouble.into())),
        _ if other.is_weak() => Ok(Some(class)),
        _ => user(&[CFloat, CDouble]),
    }
}

/// [`ask`] for a class defined outside of this crate.
fn ask_user(user: UserClass, other: DTypeClass) -> Result<Option<DTypeClass>> {
    let class = DTypeClass::User(user);
    // Python numbers ask the class themselves, and old style classes know nothing of new ones.
    if other.is_weak() || (user.get().is_legacy() && !other.is_legacy()) {
        return Ok(None);
    }
    let common = user.get().promote(&class.default_dtype(), &other.default_dtype())?;
    Ok(common.map(|dtype| dtype.class()))
}

/// Common class of two classes (`PyArray_CommonDType`).
pub fn common_class(a: DTypeClass, b: DTypeClass) -> Result<DTypeClass> {
    if let Some(class) = ask(a, b)? {
        return Ok(class);
    }
    ask(b, a)?.ok_or_else(|| {
        err!(
            DTypePromotion,
            "The DTypes {a} and {b} do not have a common DType. For example they cannot be stored \
             in a single array unless the dtype is `object`."
        )
    })
}

/// Class that can hold the values of all `classes`, those of Python numbers included
/// (`PyArray_PromoteDTypeSequence`). The order only matters for error messages.
///
/// The result is the class of a Python number only if all inputs are.
pub fn promote_classes(classes: &[DTypeClass]) -> Result<DTypeClass> {
    match classes {
        [] => bail!(Type, "at least one type needed to promote"),
        [class] => return Ok(*class),
        _ => {}
    }
    // `None` marks classes that cannot influence the result anymore.
    let mut rest: SmallVec<[Option<DTypeClass>; 16]> = classes.iter().copied().map(Some).collect();
    let mut result = move_main_class_first(&mut rest)?;
    let main = rest[0].expect("the first class is never dropped");
    let done = if result.is_some() { 2 } else { 1 };
    for class in rest.into_iter().skip(done).flatten() {
        // NumPy asks `main` even about itself. Parametric classes and those of Python numbers
        // do not know that answer, so that some lists which name them repeatedly are refused.
        let is_unknown = class == main && (main.is_parametric() || main.is_weak());
        let known = if is_unknown { None } else { ask(main, class)? };
        let Some(promoted) = known else {
            let mut all = std::string::String::new();
            for (i, class) in classes.iter().enumerate() {
                let _ = write!(all, "{}{class}", if i == 0 { "" } else { ", " });
            }
            bail!(
                DTypePromotion,
                "The DType {class} could not be promoted by {main}. This means that no common \
                 DType exists for the given inputs. For example they cannot be stored in a single \
                 array unless the dtype is `object`. The full list of DTypes is: ({all})"
            );
        };
        result = Some(match result {
            Some(result) => common_class(result, promoted)?,
            None => promoted,
        });
    }
    Ok(result.expect("at least two classes were given"))
}

/// Reorder so that the class that knows most about the others comes first
/// (`reduce_dtypes_to_most_knowledgeable`). Returns the common class of the first two, if
/// the first one knows it.
///
/// Every round compares pairs from both ends inwards and goes on with the front half, so the
/// answer for more than two classes does not depend on a single order of evaluation.
fn move_main_class_first(classes: &mut [Option<DTypeClass>]) -> Result<Option<DTypeClass>> {
    let mut length = classes.len();
    loop {
        let half = length / 2;
        let mut common = None;
        for low in 0..half {
            let high = length - 1 - low;
            let (Some(a), Some(b)) = (classes[low], classes[high]) else {
                unreachable!("only the back half contains dropped classes")
            };
            common = ask(a, b)?;
            if common.is_none() {
                classes.swap(low, high);
            } else if common == Some(a) {
                classes[high] = None;
            }
        }
        if length == 2 {
            return Ok(common);
        }
        length -= half;
    }
}

/// Promotion rule of dtypes registered with the old C API, for implementations of
/// [`UserDType::promote`](super::UserDType::promote): one of the two classes if the other
/// casts to it safely, else the smallest number type both cast to
/// (`legacy_userdtype_common_dtype_function`).
///
/// `can_cast(a, b)` tells whether the cast between two classes is registered as safe. NumPy
/// does not count that to `Void`, even though it calls it safe elsewhere.
pub fn promote_legacy_user(
    own: UserClass,
    other: DTypeClass,
    can_cast: impl Fn(DTypeClass, DTypeClass) -> bool,
) -> Option<DTypeClass> {
    let class = DTypeClass::User(own);
    let (kind, number) = match other {
        DTypeClass::Concrete(num) if num.is_legacy() => (num.kind(), num.num()),
        DTypeClass::User(user) if user.get().is_legacy() => (user.get().kind(), user.number()),
        _ => return None,
    };
    // Only the class that was registered later answers.
    if own.number() < number {
        return None;
    }
    if can_cast(class, other) {
        return Some(other);
    }
    if can_cast(other, class) {
        return Some(class);
    }
    let rank = |kind| "buifc".find(kind);
    let first = rank(own.get().kind())?.max(rank(kind)?);
    // Numbers by kind, and by size within the kind.
    const KINDS: [&[TypeNum]; 6] = [
        &[Bool],
        &[UByte, UShort, UInt, ULong, ULongLong],
        &[Byte, Short, Int, Long, LongLong],
        &[Half, Float, Double, LongDouble],
        &[CFloat, CDouble, CLongDouble],
        &[Object],
    ];
    KINDS[first..]
        .iter()
        .copied()
        .flatten()
        .map(|&num| DTypeClass::from(num))
        .find(|&num| can_cast(class, num) && can_cast(other, num))
}
