//! What distinguishes one `StringDType` from another: the missing value and
//! `coerce` (`stringdtype/dtype.c`).

use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::flags::Casting;
use crate::object::{self, Compare, HostObject};
use rnp_text::vstring::nulls::NullPolicy;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// How a `StringDType` represents missing data (`na_object`).
#[derive(Clone, Default)]
pub enum Missing {
    /// No `na_object`. An element can still be missing, by a cast that keeps
    /// what it finds for example, and is an empty string then.
    #[default]
    None,
    /// An object that differs from itself: propagates through operations and
    /// sorts last.
    NanLike(Nan),
    /// A string: missing elements behave like it.
    Str {
        value: Arc<str>,
        object: Option<HostObject>,
    },
    /// Any other sentinel (`None`, say): most operations on it raise.
    Other(HostObject),
}

/// The object of [`Missing::NanLike`].
#[derive(Clone)]
pub enum Nan {
    /// `float('nan')` or `numpy.nan`. All of these are the same missing value.
    /// Without an object it stands for the NaN of whatever is the host.
    Float(Option<HostObject>),
    /// `pandas.NA` and the like, which only equal what the host says they equal.
    Object(HostObject),
}

impl Missing {
    /// A NaN for programs without a host.
    pub fn nan() -> Missing {
        Missing::NanLike(Nan::Float(None))
    }

    /// A string that has no object in the host yet.
    pub fn string(value: &str) -> Missing {
        Missing::Str {
            value: value.into(),
            object: None,
        }
    }

    /// Classifies an `na_object` that is neither a string nor a floating point
    /// NaN: it is like NaN if comparing it with itself by `!=` gives something
    /// true, or something without a truth value as `pandas.NA` does.
    pub fn from_object(object: HostObject) -> Result<Missing> {
        let vtable = object::vtable()?;
        // SAFETY: the reference is alive, and the comparison returns a new one.
        let unequal_to_itself = unsafe {
            let result = (vtable.compare)(Compare::Ne, object.as_ptr(), object.as_ptr())?;
            let is_true = (vtable.is_true)(result);
            (vtable.decref)(result);
            is_true.unwrap_or(true)
        };
        Ok(if unequal_to_itself {
            Missing::NanLike(Nan::Object(object))
        } else {
            Missing::Other(object)
        })
    }

    /// The host's object, if it has made one.
    pub fn object(&self) -> Option<&HostObject> {
        match self {
            Missing::None => None,
            Missing::NanLike(Nan::Float(object)) | Missing::Str { object, .. } => object.as_ref(),
            Missing::NanLike(Nan::Object(object)) | Missing::Other(object) => Some(object),
        }
    }

    /// Whether two sentinels stand for the same thing (`na_eq_cmp`).
    pub fn same(&self, other: &Missing) -> bool {
        match (self, other) {
            (Missing::None, Missing::None) => true,
            (Missing::None, _) | (_, Missing::None) => false,
            (Missing::NanLike(Nan::Float(_)), Missing::NanLike(Nan::Float(_))) => true,
            (Missing::Str { value: a, .. }, Missing::Str { value: b, .. }) => a == b,
            _ => matches!((self.object(), other.object()), (Some(a), Some(b)) if a == b),
        }
    }
}

struct Parameters {
    missing: Missing,
    coerce: bool,
    /// `repr(na_object)`, for messages.
    repr: Arc<str>,
    /// `str(na_object)`, what missing values turn into where they cannot stay
    /// missing.
    name: Arc<str>,
}

/// The parameters carried by a `StringDType` instance.
pub struct VStringInfo {
    parameters: Arc<Parameters>,
    pub(crate) arena: Arc<super::arena::Arena>,
    /// Whether an array has been created with the dtype; see [`claim`].
    array_owned: AtomicBool,
}

impl Clone for VStringInfo {
    fn clone(&self) -> VStringInfo {
        VStringInfo::from_parameters(self.parameters.clone())
    }
}

impl VStringInfo {
    /// `missing_repr` is the `repr` of the missing value. Its `str` is taken to
    /// be the same unless it is a string; otherwise see
    /// [`with_missing_name`](Self::with_missing_name).
    pub fn new(missing: Missing, coerce: bool, missing_repr: &str) -> VStringInfo {
        let repr: Arc<str> = missing_repr.into();
        let name = match &missing {
            Missing::Str { value, .. } => value.clone(),
            _ => repr.clone(),
        };
        VStringInfo::from_parameters(Arc::new(Parameters {
            missing,
            coerce,
            repr,
            name,
        }))
    }

    /// Parameters whose missing value has no object in a host.
    pub fn without_host(missing: Missing, coerce: bool) -> VStringInfo {
        let repr = match &missing {
            Missing::Str { value, .. } => rnp_format::pyrepr::repr_str(value),
            Missing::NanLike(_) => "nan".to_string(),
            Missing::None | Missing::Other(_) => String::new(),
        };
        VStringInfo::new(missing, coerce, &repr)
    }

    /// Sets `str(na_object)`, which casts to dtypes without missing values write
    /// for a missing value.
    pub fn with_missing_name(self, name: &str) -> VStringInfo {
        let Parameters {
            missing,
            coerce,
            repr,
            ..
        } = &*self.parameters;
        VStringInfo::from_parameters(Arc::new(Parameters {
            missing: missing.clone(),
            coerce: *coerce,
            repr: repr.clone(),
            name: name.into(),
        }))
    }

    fn from_parameters(parameters: Arc<Parameters>) -> VStringInfo {
        VStringInfo {
            parameters,
            arena: Arc::default(),
            array_owned: AtomicBool::new(false),
        }
    }

    /// A comparator can receive a copy of an element outside its array.
    /// Remember the source of its offsets, also for private sort buffers.
    pub(crate) fn for_comparison(&self) -> Self {
        Self {
            parameters: self.parameters.clone(),
            arena: self.arena.clone(),
            array_owned: AtomicBool::new(true),
        }
    }

    /// `dtype.na_object`
    #[inline]
    pub fn missing(&self) -> &Missing {
        &self.parameters.missing
    }

    /// `hasattr(dtype, 'na_object')`
    #[inline]
    pub fn has_missing(&self) -> bool {
        !matches!(self.parameters.missing, Missing::None)
    }

    /// Whether non-strings are converted with `str()` on assignment.
    #[inline]
    pub fn coerce(&self) -> bool {
        self.parameters.coerce
    }

    /// `str(na_object)`
    pub fn missing_name(&self) -> &str {
        &self.parameters.name
    }

    /// `repr(na_object)`
    pub fn missing_repr(&self) -> &str {
        &self.parameters.repr
    }

    /// The string missing elements count as where they count as strings: the
    /// `na_object` if it is one, otherwise the empty string (`default_string`).
    pub fn default_string(&self) -> &str {
        match &self.parameters.missing {
            Missing::Str { value, .. } => value,
            _ => "",
        }
    }

    /// The text of a missing element in dtypes that have no missing values.
    pub fn missing_text(&self) -> &str {
        match &self.parameters.missing {
            Missing::None => "",
            Missing::Str { value, .. } => value,
            Missing::NanLike(_) | Missing::Other(_) => &self.parameters.name,
        }
    }

    /// How the ufuncs treat missing elements.
    #[inline]
    pub fn null_policy(&self) -> NullPolicy<'_> {
        match &self.parameters.missing {
            Missing::None => NullPolicy::UNSET,
            Missing::NanLike(_) => NullPolicy::NAN_LIKE,
            Missing::Str { value, .. } => NullPolicy::string(value.as_bytes()),
            Missing::Other(_) => NullPolicy::OTHER,
        }
    }

    /// What goes between the parentheses of the repr.
    pub fn parameters_repr(&self) -> String {
        match (self.has_missing(), self.coerce()) {
            (true, true) => format!("na_object={}", self.missing_repr()),
            (true, false) => format!("na_object={}, coerce=False", self.missing_repr()),
            (false, true) => String::new(),
            (false, false) => "coerce=False".to_string(),
        }
    }

    /// Whether two instances compare equal as dtypes (`_eq_comparison`).
    pub fn same_parameters(&self, other: &VStringInfo) -> bool {
        Arc::ptr_eq(&self.parameters, &other.parameters)
            || self.coerce() == other.coerce() && self.missing().same(other.missing())
    }

    /// The parameters of a result computed from strings of both kinds: missing
    /// values are the `na_object` of either, and only coerces if both do
    /// (`stringdtype_common_na_coerce`). Fails if there are two different
    /// `na_object`s.
    pub fn common(&self, other: &VStringInfo) -> Result<VStringInfo> {
        if Arc::ptr_eq(&self.parameters, &other.parameters) {
            return Ok(self.clone());
        }
        if self.has_missing() && other.has_missing() && !self.missing().same(other.missing()) {
            return Err(Error::type_(format!(
                "Cannot find a compatible null string value for null strings '{}' and '{}'",
                self.missing_repr(),
                other.missing_repr()
            )));
        }
        let with_missing = if self.has_missing() { self } else { other };
        let coerce = self.coerce() && other.coerce();
        if with_missing.coerce() == coerce {
            return Ok(with_missing.clone());
        }
        let Parameters {
            missing,
            repr,
            name,
            ..
        } = &*with_missing.parameters;
        Ok(VStringInfo::from_parameters(Arc::new(Parameters {
            missing: missing.clone(),
            coerce,
            repr: repr.clone(),
            name: name.clone(),
        })))
    }
}

impl Default for VStringInfo {
    /// `StringDType()`
    fn default() -> VStringInfo {
        VStringInfo::new(Missing::None, true, "")
    }
}

/// `np.promote_types` for two `StringDType`s (`common_instance`).
pub fn common_instance(a: &DType, b: &DType) -> Result<DType> {
    match (a.vstring_info(), b.vstring_info()) {
        (Some(x), Some(y)) => x.common(y).map(DType::vstring).map_err(|_| {
            Error::type_(format!(
                "Cannot find common instance for incompatible dtypes '{a}' and '{b}'"
            ))
        }),
        _ => Err(Error::type_("both dtypes must be StringDTypes")),
    }
}

/// How safe a cast is when at least one side is a `StringDType` and neither is
/// `object`.
pub fn cast_safety(from: &DType, to: &DType) -> Casting {
    match (from.vstring_info(), to.vstring_info()) {
        // Without a missing value in the target, missing elements become text.
        (Some(from), Some(to)) if from.has_missing() && !to.has_missing() => Casting::Unsafe,
        (Some(_), Some(_)) => Casting::No,
        (Some(_), None) => match to.kind() {
            b'U' | b'S' | b'V' | b'b' => Casting::SameKind,
            _ => Casting::Unsafe,
        },
        _ => match from.kind() {
            b'U' | b'S' | b'V' => Casting::SameKind,
            _ => Casting::Safe,
        },
    }
}

/// The dtype instance for an array that is about to be created with `dtype`
/// (`stringdtype_finalize_descr`).
///
/// Every array NumPy creates has a `StringDType` instance of its own: the first
/// one takes the instance it is given, the others get an equal one. This is
/// visible as `a.dtype is b.dtype`, and decides whether `np.array(a,
/// dtype=b.dtype)` has to copy.
pub fn claim(dtype: DType) -> Result<DType> {
    let Some(info) = dtype.vstring_info() else {
        return Ok(dtype);
    };
    if !info.array_owned.swap(true, Ordering::Relaxed) {
        return Ok(dtype);
    }
    // NumPy looks at the object again, which may have changed its mind.
    let parameters = match info.missing() {
        Missing::NanLike(Nan::Object(object)) | Missing::Other(object) => Arc::new(Parameters {
            missing: Missing::from_object(object.clone())?,
            coerce: info.coerce(),
            repr: info.parameters.repr.clone(),
            name: info.parameters.name.clone(),
        }),
        _ => info.parameters.clone(),
    };
    Ok(DType::vstring(VStringInfo {
        parameters,
        arena: Arc::default(),
        array_owned: AtomicBool::new(true),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dtype::{self, DTypeClass, TypeNum, promote_types};

    fn dtype(missing: Missing, coerce: bool) -> DType {
        DType::vstring(VStringInfo::without_host(missing, coerce))
    }

    #[test]
    fn display() {
        assert_eq!(
            DType::builtin(TypeNum::VString).to_string(),
            "StringDType()"
        );
        assert_eq!(
            dtype(Missing::None, false).to_string(),
            "StringDType(coerce=False)"
        );
        assert_eq!(
            dtype(Missing::nan(), true).to_string(),
            "StringDType(na_object=nan)"
        );
        assert_eq!(
            dtype(Missing::string("it's"), false).to_string(),
            "StringDType(na_object=\"it's\", coerce=False)"
        );
        assert_eq!(
            DTypeClass::Num(TypeNum::VString).default_dtype(),
            dtype(Missing::None, true)
        );
        assert_eq!(DType::builtin(TypeNum::VString).flags().0, 107);
    }

    #[test]
    fn promotion() {
        let promote =
            |a: &DType, b: &DType| promote_types(a, b).map_err(|e| e.message().to_string());
        let (plain, strict) = (dtype(Missing::None, true), dtype(Missing::None, false));
        let (nan, text) = (
            dtype(Missing::nan(), true),
            dtype(Missing::string("x"), true),
        );
        // The missing value of either, and strict if one is.
        assert_eq!(promote(&plain, &nan).unwrap(), nan);
        assert_eq!(promote(&nan, &plain).unwrap(), nan);
        assert_eq!(
            promote(&nan, &strict).unwrap(),
            dtype(Missing::nan(), false)
        );
        assert_eq!(
            promote(&strict, &text).unwrap(),
            dtype(Missing::string("x"), false)
        );
        assert_eq!(
            promote(&nan, &text).unwrap_err(),
            "Cannot find common instance for incompatible dtypes 'StringDType(na_object=nan)' and \
             'StringDType(na_object='x')'"
        );
        assert_eq!(
            nan.vstring_info()
                .unwrap()
                .common(text.vstring_info().unwrap())
                .err()
                .unwrap()
                .message(),
            "Cannot find a compatible null string value for null strings 'nan' and ''x''"
        );
        assert_eq!(promote(&DType::unicode(3), &nan).unwrap(), nan);
        assert_eq!(promote(&nan, &DType::object()).unwrap(), DType::object());
        let no_common = |a: &str, b: &str| {
            format!(
                "The DTypes <class 'numpy.dtypes.{a}'> and <class 'numpy.dtypes.{b}'> do not have a \
                 common DType. For example they cannot be stored in a single array unless the dtype is \
                 `object`."
            )
        };
        assert_eq!(
            promote(&nan, &DType::bytes(3)).unwrap_err(),
            no_common("StringDType", "BytesDType")
        );
        assert_eq!(
            promote(&DType::intp(), &nan).unwrap_err(),
            no_common("Int64DType", "StringDType")
        );
    }

    #[test]
    fn safety_of_casts() {
        let (plain, nan) = (dtype(Missing::None, true), dtype(Missing::nan(), false));
        let safety = |a: &DType, b: &DType| dtype::cast_safety(a, b).unwrap();
        assert_eq!(safety(&plain, &nan), Casting::No);
        assert_eq!(safety(&nan, &plain), Casting::Unsafe);
        assert_eq!(safety(&plain, &dtype(Missing::None, false)), Casting::No);
        for (other, to, from) in [
            (DType::unicode(0), Casting::SameKind, Casting::SameKind),
            (DType::bytes(3), Casting::SameKind, Casting::SameKind),
            (DType::void(3), Casting::SameKind, Casting::SameKind),
            (DType::boolean(), Casting::SameKind, Casting::Safe),
            (DType::intp(), Casting::Unsafe, Casting::Safe),
            (DType::of::<f32>(), Casting::Unsafe, Casting::Safe),
            (
                DType::builtin(TypeNum::Datetime),
                Casting::Unsafe,
                Casting::Safe,
            ),
            (DType::object(), Casting::Safe, Casting::Unsafe),
        ] {
            assert_eq!(safety(&plain, &other), to, "to {other}");
            assert_eq!(safety(&other, &plain), from, "from {other}");
        }
    }

    #[test]
    fn arrays_claim_their_dtype() {
        let given = dtype(Missing::string("x"), true);
        let first = claim(given.clone()).unwrap();
        let second = claim(given.clone()).unwrap();
        assert!(first.ptr_eq(&given) && !second.ptr_eq(&given));
        assert_eq!(first, second);
        assert!(!claim(second.clone()).unwrap().ptr_eq(&second));
    }
}
