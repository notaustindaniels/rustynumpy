//! Classes of dtypes that are defined outside of the engine (`usertypes.c`).
//!
//! For the engine such a class is a [`UserClass`](user::UserClass). Python needs a class for the
//! `dtype` objects and conversions between elements and objects in addition, which are in its
//! [`Hooks`].

use super::{
    DESCR_TYPE, DT_LEGACY, DT_NUMERIC, DT_PARAMETRIC, DTypeMetaObject, PyDescr, ready_class,
};
use crate::prelude::*;
use crate::support::StaticType;
use rustynumpy_core::dtype::DTypeClass;
use rustynumpy_core::dtype::user::{self, UserType};
use std::ffi::c_char;

/// What Python has to know about a class. The class returns this as its
/// [`host`](user::UserClass::host).
pub struct Hooks {
    /// The class of the `dtype` objects, which [`create_class`] fills in.
    pub class: &'static StaticType<DTypeMetaObject>,
    /// `dtype.type`. Arrays are made of its instances by default.
    pub scalar_type: Option<&'static StaticType>,
    pub getitem: GetItem,
    pub setitem: SetItem,
    /// Whether `setitem` takes objects of exactly this type. Values of all other types except
    /// `scalar_type` become elements of the dtype that they would have on their own, which are
    /// then cast.
    pub knows: fn(*mut ffi::PyTypeObject) -> bool,
}

/// Makes an object of an element, which need not be aligned.
///
/// # Safety
/// The element must be readable and belong to the dtype.
pub type GetItem = for<'py> unsafe fn(Python<'py>, &DType, *const u8) -> PyResult<Obj<'py>>;

/// Stores the value of an object as an element, which need not be aligned.
///
/// # Safety
/// The element must be writable and belong to the dtype.
pub type SetItem = unsafe fn(&DType, &Obj<'_>, *mut u8) -> PyResult<()>;

impl Hooks {
    #[inline]
    pub fn of(class: UserType) -> &'static Hooks {
        class
            .class()
            .host()
            .and_then(|host| host.downcast_ref())
            .expect("all classes in this process have their hooks")
    }

    pub fn scalar_type_ptr(&self) -> *mut ffi::PyTypeObject {
        self.scalar_type
            .map_or(std::ptr::null_mut(), StaticType::as_ptr)
    }
}

/// The exact types of Python's own scalars, which legacy classes convert themselves
/// (`python_builtins_are_known_scalar_types`).
pub fn is_python_scalar(ty: *mut ffi::PyTypeObject) -> bool {
    // SAFETY: only takes addresses of the interpreter's types.
    unsafe {
        [
            &raw mut ffi::PyFloat_Type,
            &raw mut ffi::PyLong_Type,
            &raw mut ffi::PyBool_Type,
            &raw mut ffi::PyComplex_Type,
            &raw mut ffi::PyUnicode_Type,
            &raw mut ffi::PyBytes_Type,
        ]
        .contains(&ty)
    }
}

/// The type with exactly this scalar type.
pub fn from_scalar_type(ty: *mut ffi::PyTypeObject) -> Option<TypeNum> {
    user::all()
        .find(|&class| {
            let own = Hooks::of(class).scalar_type;
            own.is_some_and(|own| own.as_ptr() == ty)
        })
        .map(TypeNum::User)
}

/// Creates the class of a registered type, and the `dtype` object for its default instance.
///
/// # Safety
/// Has to be called once for every type, with a name that lives forever. What `fill` sets must
/// agree with the layout of dtypes.
pub unsafe fn create_class<'py>(
    py: Python<'py>,
    num: TypeNum,
    name: *const c_char,
    fill: impl FnOnce(&mut ffi::PyTypeObject),
) -> PyResult<Descr<'py>> {
    let TypeNum::User(own) = num else {
        panic!("the builtin types have their classes already");
    };
    let (class, hooks) = (own.class(), Hooks::of(own));
    let flags = [
        (class.is_legacy(), DT_LEGACY),
        (class.is_parametric(), DT_PARAMETRIC),
        (class.is_numeric(), DT_NUMERIC),
    ];
    let flags = flags.iter().filter(|(is_set, _)| *is_set);
    let flags = flags.fold(0, |all, (_, flag)| all | flag);
    let named = Some(DTypeClass::Num(num));
    // SAFETY: guaranteed by the caller.
    unsafe {
        ready_class(
            py,
            hooks.class,
            named,
            name,
            DESCR_TYPE.as_ptr(),
            flags,
            fill,
        )?;
        let descr = PyDescr::builtin(py, num);
        let meta = hooks.class.as_struct_ptr();
        (*meta).type_num = num.number();
        (*meta).scalar_type = hooks.scalar_type_ptr();
        // The object lives as long as the class.
        (*meta).singleton = descr.clone().into_ptr().cast();
        Ok(descr)
    }
}
