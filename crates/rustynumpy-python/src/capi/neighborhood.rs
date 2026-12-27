//! The C neighborhood iterator. The header's inline Next/Reset functions
//! update coordinates directly, then call translate. The center can itself
//! be another neighborhood with a different boundary rule.

use super::*;
use crate::iter::flatiter::{self, Fields, MAX_DIMS};
use crate::support::{Instance, StaticType};
use rustynumpy_core::index::FlatIter;
use rustynumpy_core::transfer::cast_element;

#[repr(C)]
struct Header {
    fields: Fields,
    nd: isize,
    dimensions: [isize; MAX_DIMS],
    center: Py<PyAny>,
    constant: *mut u8,
    mode: c_int,
}

#[repr(C)]
struct State {
    header: Header,
    _array: Pinned,
    _fill: Option<Allocated>,
}

static TYPE: StaticType = StaticType::new();

pub(super) fn install(py: Python<'_>, a: &mut [Ptr]) -> PyResult<()> {
    // SAFETY: only new below creates this type, including its private tail.
    unsafe {
        TYPE.ready(
            py,
            qualified!(".neigh_internal_iter"),
            size_of::<Instance<Header>>(),
            |t| {
                t.tp_flags = ffi::Py_TPFLAGS_DEFAULT | ffi::Py_TPFLAGS_DISALLOW_INSTANTIATION;
                t.tp_alloc = Some(flatiter::alloc::<State>);
                t.tp_dealloc = Some(slot!(dealloc Instance::<State>::dealloc));
            },
        )?;
    }
    slots!(a, 213 => new);
    Ok(())
}

unsafe extern "C" fn translate(obj: Object, coords: *const isize) -> *mut u8 {
    // SAFETY: the neighborhood owns its center and the C caller supplies
    // one coordinate per dimension. Do not call Python in this callback.
    unsafe {
        let n = Instance::<Header>::value_of(obj);
        let parent = n.center.as_ptr();
        let base = Instance::<Fields>::value_of(parent);
        let mut mapped = [0isize; MAX_DIMS];
        for (axis, dst) in mapped.iter_mut().enumerate().take(n.nd as usize) {
            let index = i128::from(*coords.add(axis) as i64) + base.coordinates[axis].get() as i128;
            let lo = base.limits[axis][0] as i128;
            let length = base.limits_sizes[axis] as i128;
            let relative = index - lo;
            if length <= 0 {
                return n.constant;
            }
            let item = match n.mode {
                3 => relative.rem_euclid(length),
                4 => {
                    let offset = relative.rem_euclid(2 * length);
                    offset.min(2 * length - 1 - offset)
                }
                _ if !(0..length).contains(&relative) => return n.constant,
                _ => relative,
            };
            *dst = (lo + item) as isize;
        }
        (base.translate)(parent, mapped.as_ptr())
    }
}

fn padding(
    py: Python<'_>,
    dtype: &DType,
    mode: c_int,
    fill: Object,
) -> PyResult<Option<Allocated>> {
    if matches!(mode, 3 | 4) {
        return Ok(None);
    }
    let value = Allocated::with_strides(&[], &[], dtype.clone(), true).or_raise()?;
    match mode {
        0 | 1 => {
            let scalar = mode.into_pyobject(py)?.into_any();
            // SAFETY: this is an initialized, private element.
            unsafe { array::element::setitem(dtype, &scalar, value.data)? };
        }
        2 => {
            let a = array(py, fill)?;
            if a.ndim() != 0 && (dtype.num() != TypeNum::Object || a.size() == 0) {
                return Err(PyValueError::new_err(
                    "setting an array element with a sequence.",
                ));
            }
            // SAFETY: a has at least one element, destination is zeroed.
            unsafe { cast_element(a.dtype(), a.data(), dtype, value.data) }.or_raise()?;
        }
        _ => return Err(PyValueError::new_err("Unsupported padding mode")),
    }
    Ok(Some(value))
}

unsafe extern "C" fn new(
    center: Object,
    bounds: *const [isize; 2],
    mode: c_int,
    fill: Object,
) -> Object {
    boundary(null_mut(), |py| {
        let parent = object(py, center)?;
        if !flatiter::TYPE.is_type_of(&parent) && !TYPE.is_type_of(&parent) {
            return Err(PyTypeError::new_err("expected an array iterator"));
        }
        // SAFETY: both accepted types start with the public flatiter fields.
        let ptr = unsafe { Instance::<Fields>::value_of(center) }.ao;
        let a = array(py, ptr.cast())?;
        let dtype = a.dtype().clone();
        let ndim = a.ndim();
        if ndim > MAX_DIMS || (ndim != 0 && bounds.is_null()) {
            return Err(PyValueError::new_err("invalid neighborhood dimensions"));
        }
        let iter = FlatIter::new(&a.raw()).or_raise()?;
        let mut fields = flatiter::fields_for(&a, &iter)?;
        fields.size = 1;
        fields.translate = translate;
        let mut dimensions = [0; MAX_DIMS];
        dimensions[..ndim].copy_from_slice(a.dims());
        let too_large = || PyValueError::new_err("invalid neighborhood bounds");
        // SAFETY: one lower and upper bound per axis.
        for (axis, &[lo, hi]) in unsafe { slice(bounds, ndim) }.iter().enumerate() {
            let width = |x: isize, y: isize| {
                y.checked_sub(x)
                    .and_then(|s| s.checked_add(1))
                    .filter(|&s| s > 0)
                    .ok_or_else(too_large)
            };
            fields.size = fields
                .size
                .checked_mul(width(lo, hi)?)
                .ok_or_else(too_large)?;
            fields.bounds[axis] = [lo, hi];
            fields.coordinates[axis].set(lo);
            let [left, right] = [lo.min(0), hi.max(dimensions[axis] - 1)];
            fields.limits[axis] = [left, right];
            fields.limits_sizes[axis] = width(left, right)?;
        }
        let fill = padding(py, &dtype, mode, fill)?;
        if a.dims() != &dimensions[..ndim] || !a.dtype().ptr_eq(&dtype) {
            return Err(PyValueError::new_err(
                "array changed while preparing padding",
            ));
        }
        let state = State {
            header: Header {
                fields,
                nd: ndim as isize,
                dimensions,
                center: parent.unbind(),
                constant: fill.as_ref().map_or(null_mut(), |x| x.data),
                mode,
            },
            _array: Pinned::new(&a),
            _fill: fill,
        };
        // SAFETY: the center owns its buffer, and this new object and the
        // original center have the shared prefix used by NumPy's macros.
        unsafe {
            let result = Instance::create(&TYPE.bind(py), state)?;
            let prefix = center
                .cast::<u8>()
                .add(Instance::<Fields>::OFFSET)
                .cast::<Fields>();
            (*prefix).contiguous = 0;
            let n = Instance::<Header>::value(&result);
            let coords = n.fields.coordinates.as_ptr().cast();
            n.fields.dataptr.set(translate(result.as_ptr(), coords));
            Ok(result.into_ptr())
        }
    })
}
