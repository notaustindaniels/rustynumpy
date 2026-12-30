//! ArrayMethod specifications and ufunc promotion (dtype_api.h). Registration
//! copies every signature and function pointer. The caller's slot arrays may
//! be on the stack. Binding, including get_loop's NpyAuxData, is per call.

use super::*;
use crate::support::{Instance, StaticType, foreign};
use crate::ufunc::{PyUfunc, UfuncMethods};
use rustynumpy_core::ufunc::{
    self as engine, ArrayMethod, BoundLoop, ClassPattern, LoopCtx, LoopFlags, LoopFn, LoopRequest,
    Resolution, Ufunc,
};
use std::sync::Arc;

pub(super) fn install(py: Python<'_>, u: &mut [Ptr]) -> PyResult<()> {
    // SAFETY: an opaque PyArrayMethodObject containing an owned name.
    unsafe {
        TYPE.ready(
            py,
            qualified!("._ArrayMethod"),
            size_of::<Instance<String>>(),
            |t| {
                t.tp_flags = ffi::Py_TPFLAGS_DEFAULT | ffi::Py_TPFLAGS_DISALLOW_INSTANTIATION;
                t.tp_dealloc = Some(slot!(dealloc Instance::<String>::dealloc));
            },
        )?;
    }
    slots!(u, 43 => add, 44 => promote, 45 => wrap, 47 => add_many);
    Ok(())
}

static TYPE: StaticType = StaticType::new();

#[repr(C)]
pub(super) struct Spec {
    pub name: *const c_char,
    pub nin: c_int,
    pub nout: c_int,
    casting: c_int,
    flags: u32,
    pub dtypes: *const Object,
    slots: *const ffi::PyType_Slot,
}

#[repr(C)]
struct LoopSlot {
    name: *const c_char,
    spec: *const Spec,
}

#[repr(C)]
pub(crate) struct Context {
    caller: Object,
    method: Object,
    descriptors: *const Object,
    reserved: Ptr,
    flags: u64,
    parameters: Ptr,
}

#[repr(C)]
pub(crate) struct Aux {
    free: Option<unsafe extern "C" fn(*mut Aux)>,
    clone: Option<unsafe extern "C" fn(*const Aux) -> *mut Aux>,
    reserved: [Ptr; 2],
}

impl Aux {
    pub(crate) fn new(free: unsafe extern "C" fn(*mut Self)) -> Self {
        Self {
            free: Some(free),
            clone: None,
            reserved: [null_mut(); 2],
        }
    }
}

type Resolver =
    unsafe extern "C" fn(Object, *const Object, *const Object, *mut Object, *mut isize) -> c_int;
pub(crate) type Loop = unsafe extern "C" fn(
    *mut Context,
    *const *mut u8,
    *const isize,
    *const isize,
    *mut Aux,
) -> c_int;
type GetLoop = unsafe extern "C" fn(
    *mut Context,
    c_int,
    c_int,
    *const isize,
    *mut Option<Loop>,
    *mut *mut Aux,
    *mut u32,
) -> c_int;
type Initial = unsafe extern "C" fn(*mut Context, u8, *mut u8) -> c_int;
type Promoter = unsafe extern "C" fn(Object, *const Object, *const Object, *mut Object) -> c_int;
type Given = unsafe extern "C" fn(c_int, c_int, *const Object, *const Object, *mut Object) -> c_int;
type Translated = unsafe extern "C" fn(
    c_int,
    c_int,
    *const Object,
    *const Object,
    *const Object,
    *mut Object,
) -> c_int;

#[derive(Default)]
struct Slots {
    resolve: Option<Resolver>,
    get_loop: Option<GetLoop>,
    initial: Option<Initial>,
    strided: Option<Loop>,
    contiguous: Option<Loop>,
    unaligned: Option<Loop>,
    unaligned_contiguous: Option<Loop>,
    indexed: Option<Loop>,
}

struct Native {
    caller: Option<Py<PyAny>>,
    method: Py<PyAny>,
    slots: Slots,
    flags: u32,
}

struct Descriptors {
    _keep: Vec<Option<Py<PyDescr>>>,
    ptrs: Box<[Object]>,
}

// SAFETY: an immutable vector of borrowed pointers, only examined by the
// registered C callback under the GIL rules in its flags.
unsafe impl Send for Descriptors {}
unsafe impl Sync for Descriptors {}

impl Descriptors {
    fn new<'a>(py: Python<'_>, dtypes: impl Iterator<Item = Option<&'a DType>>) -> Self {
        let keep: Vec<_> = dtypes
            .map(|d| d.map(|d| PyDescr::from_dtype(py, d).unbind()))
            .collect();
        let ptrs = keep
            .iter()
            .map(|d| d.as_ref().map_or(null_mut(), Py::as_ptr))
            .collect();
        Self { _keep: keep, ptrs }
    }

    fn as_ptr(&self) -> *const Object {
        self.ptrs.as_ptr()
    }
}

fn class_ptrs(classes: &[DTypeClass]) -> Vec<Object> {
    classes
        .iter()
        .map(|&class| descr::class_storage(class).as_ptr().cast())
        .collect()
}

fn classes(py: Python<'_>, types: &[Object]) -> PyResult<Vec<DTypeClass>> {
    types.iter().map(|&d| metadata::class(py, d)).collect()
}

pub(super) fn failed(py: Python<'_>, what: &'static str) -> PyErr {
    PyErr::take(py).unwrap_or_else(|| PyTypeError::new_err(what))
}

fn outputs(
    py: Python<'_>,
    out: &[Object],
    classes: &[DTypeClass],
    optional: bool,
) -> PyResult<Vec<Option<DType>>> {
    // Consume all the references even if one descriptor turns out to be invalid.
    let owned: Vec<_> = out
        .iter()
        .map(|&o| {
            // SAFETY: a successful resolution hands us owned references or NULL.
            unsafe { Bound::from_owned_ptr_or_opt(py, o) }
        })
        .collect();
    owned
        .into_iter()
        .zip(classes)
        .map(|(value, &class)| {
            let Some(value) = value else {
                return if optional {
                    Ok(None)
                } else {
                    Err(null_error())
                };
            };
            let d = descr(py, value.as_ptr())?;
            if DTypeClass::Num(d.dtype().num()) != class {
                return Err(PyTypeError::new_err(
                    "resolver returned a descriptor of the wrong DType",
                ));
            }
            Ok(Some(d.dtype().clone()))
        })
        .collect()
}

fn as_native(method: &ArrayMethod) -> Option<&Native> {
    method.data.as_ref()?.downcast_ref()
}

fn native(method: &ArrayMethod) -> &Native {
    as_native(method).expect("native array method")
}

impl Context {
    pub(crate) fn new(caller: Object, method: Object, descriptors: *const Object) -> Self {
        Self {
            caller,
            method,
            descriptors,
            reserved: null_mut(),
            flags: 0,
            parameters: null_mut(),
        }
    }
}

impl Native {
    fn context(&self, descriptors: &Descriptors) -> Context {
        Context::new(
            self.caller.as_ref().map_or(null_mut(), Py::as_ptr),
            self.method.as_ptr(),
            descriptors.as_ptr(),
        )
    }
}

/// C callbacks and capsules for a native method must see the same opaque
/// PyArrayMethodObject. Built-ins use an equivalent handle owned by the ufunc.
pub(crate) fn method_object(py: Python<'_>, method: &ArrayMethod) -> PyResult<Py<PyAny>> {
    if let Some(native) = as_native(method) {
        return Ok(native.method.clone_ref(py));
    }
    // SAFETY: this type is initialized together with the C API.
    Ok(unsafe { Instance::create(&TYPE.bind(py), method.name.to_string())? }.unbind())
}

pub(super) fn resolve_with_offset(
    method: &ArrayMethod,
    given: &[Option<DType>],
) -> Result<(Resolution, Option<isize>), Error> {
    let native = native(method);
    let Some(resolve) = native.slots.resolve else {
        let mut result = engine::default_resolve(method, given)?;
        for d in &mut result.dtypes {
            if d.num().is_user() {
                *d = modern::canonical(d)?;
            }
        }
        let offset = (method.nin == 1
            && method.nout == 1
            && method.casting == Casting::No
            && method.classes[0] == method.classes[1])
            .then_some(0);
        return Ok((result, offset));
    };
    Python::attach(|py| -> PyResult<_> {
        let inputs = given;
        let given = Descriptors::new(py, inputs.iter().map(Option::as_ref));
        let classes = class_ptrs(&method.classes);
        let mut out = vec![null_mut(); method.nargs()];
        let mut offset = isize::MIN;
        // SAFETY: all vectors contain exactly nin+nout entries. The resolver
        // owns cleanup on error, and transfers each descriptor on success.
        let rc = unsafe {
            resolve(
                native.method.as_ptr(),
                classes.as_ptr(),
                given.as_ptr(),
                out.as_mut_ptr(),
                &mut offset,
            )
        };
        if rc < 0 {
            return Err(failed(py, "cannot resolve descriptors for this loop"));
        }
        let mut result = outputs(py, &out, &method.classes, false)?;
        // A cast resolver returning a new reference to the same native
        // descriptor is requesting no intermediate cast. Preserve the
        // corresponding engine handle even for external descriptor types.
        for (i, d) in result.iter_mut().enumerate() {
            if out[i] == given.ptrs[i] {
                *d = inputs[i].clone();
            }
        }
        Ok((
            Resolution {
                dtypes: result.into_iter().flatten().collect(),
                casting: casting(rc)?,
            },
            (offset != isize::MIN).then_some(offset),
        ))
    })
    .map_err(foreign)
}

fn resolve(method: &ArrayMethod, given: &[Option<DType>]) -> Result<Resolution, Error> {
    Ok(resolve_with_offset(method, given)?.0)
}

struct Prepared {
    descriptors: Descriptors,
    func: Loop,
    aux: OwnedAux,
}

// SAFETY: the engine follows the registered loop flags and owns this data
// for the bound call. No other code can use it after that call.
unsafe impl Send for Prepared {}
unsafe impl Sync for Prepared {}

/// A loop getter transfers one NpyAuxData allocation on success. Drop
/// it even if the loop is missing, or reports a Python exception.
#[repr(transparent)]
pub(crate) struct OwnedAux(pub(crate) *mut Aux);

impl Drop for OwnedAux {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: we own the getter's auxiliary data and call its
            // destructor at most once, with the GIL held.
            Python::attach(|_| unsafe {
                if let Some(free) = (*self.0).free {
                    free(self.0);
                }
            });
        }
    }
}

fn loop_flags(bits: u32) -> LoopFlags {
    let mut flags = LoopFlags(bits & 15);
    if bits & (1 << 17) != 0 {
        flags |= LoopFlags::FORCE_CAST_INPUTS;
    }
    flags
}

/// The getter transfers the actual function pointer and its (possibly
/// null) auxiliary data together. A capsule exposes both to the consumer.
pub(crate) struct StridedLoop {
    pub func: Loop,
    pub aux: OwnedAux,
    pub flags: LoopFlags,
}

/// Returns None for methods that need the Rust dispatch adapter.
///
/// # Safety
/// `ctx` must describe this method and the operands in `request`. Its
/// caller, method and descriptors must stay alive through loop execution.
pub(crate) unsafe fn native_loop(
    py: Python<'_>,
    method: &ArrayMethod,
    request: &LoopRequest<'_>,
    ctx: *mut Context,
) -> PyResult<Option<StridedLoop>> {
    let Some(native) = as_native(method) else {
        return Ok(None);
    };
    let slots = &native.slots;
    let mut aux = null_mut();
    let mut flags = native.flags;
    let func = if let Some(get) = slots.get_loop {
        let strides: Vec<_> = request
            .steps
            .iter()
            .map(|s| s.unwrap_or(isize::MAX))
            .collect();
        let mut func = None;
        // SAFETY: the caller supplied the context, with one stride
        // per operand. Both output fields start NULL.
        let status = unsafe {
            get(
                ctx,
                request.aligned.into(),
                0,
                strides.as_ptr(),
                &mut func,
                &mut aux,
                &mut flags,
            )
        };
        if status < 0 {
            return Err(failed(py, "failed to obtain a strided loop"));
        }
        func
    } else {
        let contiguous = request
            .steps
            .iter()
            .zip(request.dtypes)
            .all(|(s, d)| *s == Some(d.itemsize() as isize));
        match (request.aligned, contiguous) {
            (true, true) => slots.contiguous.or(slots.strided),
            (true, false) => slots.strided,
            (false, true) => slots.unaligned_contiguous.or(slots.unaligned),
            (false, false) => slots.unaligned,
        }
    };
    let aux = OwnedAux(aux);
    let func = func.ok_or_else(|| PyTypeError::new_err("missing strided loop"))?;
    Ok(Some(StridedLoop {
        func,
        aux,
        flags: loop_flags(flags),
    }))
}

fn bind(method: &ArrayMethod, request: &LoopRequest<'_>) -> Result<BoundLoop, Error> {
    Python::attach(|py| -> PyResult<_> {
        let descriptors = Descriptors::new(py, request.dtypes.iter().map(Some));
        let mut ctx = native(method).context(&descriptors);
        // SAFETY: the bound method owns its caller and method, and
        // Prepared keeps the descriptor references for the entire call.
        let StridedLoop { func, aux, flags } =
            unsafe { native_loop(py, method, request, &mut ctx)? }.expect("native array method");
        Ok(BoundLoop {
            func: LoopFn::Strided(run),
            data: Some(Arc::new(Prepared {
                descriptors,
                func,
                aux,
            })),
            flags,
        })
    })
    .map_err(foreign)
}

unsafe fn run(
    ctx: &LoopCtx<'_>,
    args: &[*mut u8],
    dims: &[isize],
    steps: &[isize],
) -> Result<(), Error> {
    let data = ctx
        .data
        .and_then(|d| d.downcast_ref::<Prepared>())
        .expect("bound loop data");
    let mut context = native(ctx.method).context(&data.descriptors);
    // SAFETY: the engine binds the loop for these exact operands and layouts.
    let status = unsafe {
        (data.func)(
            &mut context,
            args.as_ptr(),
            dims.as_ptr(),
            steps.as_ptr(),
            data.aux.0,
        )
    };
    if status < 0 {
        return Err(Python::attach(|py| {
            foreign(failed(py, "strided loop failed"))
        }));
    }
    Ok(())
}

// The C ABI carries the axis length in steps[3] for negative indices,
// while the Rust kernels take that value in dims[1].
unsafe fn run_indexed(
    ctx: &LoopCtx<'_>,
    args: &[*mut u8],
    dims: &[isize],
    steps: &[isize],
) -> Result<(), Error> {
    let method = native(ctx.method);
    let call = method.slots.indexed.expect("registered indexed loop");
    let strides = [steps[0], steps[1], steps[2], dims[1]];
    Python::attach(|py| {
        let descriptors = Descriptors::new(py, ctx.dtypes.iter().map(Some));
        let mut context = method.context(&descriptors);
        // SAFETY: checked intp index buffer, the original strided target,
        // optional broadcast operand and their descriptors all stay live.
        let rc = unsafe {
            call(
                &mut context,
                args.as_ptr(),
                dims.as_ptr(),
                strides.as_ptr(),
                null_mut(),
            )
        };
        if rc < 0 {
            return Err(foreign(failed(py, "indexed loop failed")));
        }
        Ok(())
    })
}

unsafe fn initial(
    method: &ArrayMethod,
    _: &Ufunc,
    dtypes: &[DType],
    empty: bool,
    out: *mut u8,
) -> Result<bool, Error> {
    let native = native(method);
    Python::attach(|py| {
        let descriptors = Descriptors::new(py, dtypes.iter().map(Some));
        let mut ctx = native.context(&descriptors);
        // SAFETY: the reduction provides a zeroed element of the first dtype.
        let status = unsafe { native.slots.initial.unwrap()(&mut ctx, empty.into(), out) };
        if status < 0 {
            return Err(foreign(failed(py, "reduction initial value failed")));
        }
        Ok(status != 0)
    })
}

/// Materialize the method while the native spec and all slot arrays live.
/// Cast specs substitute the class being initialized for NULL entries.
pub(super) unsafe fn parse(
    py: Python<'_>,
    spec: *const Spec,
    caller: Option<&Obj<'_>>,
    own: Option<DTypeClass>,
) -> PyResult<ArrayMethod> {
    // SAFETY: valid for this registration call.
    let spec = unsafe { spec.as_ref() }.ok_or_else(null_error)?;
    let size = spec.nin.checked_add(spec.nout).ok_or_else(null_error)?;
    if spec.nin < 0
        || spec.nout < 0
        || !(1..=64).contains(&size)
        || spec.dtypes.is_null()
        || spec.slots.is_null()
    {
        return Err(PyValueError::new_err("invalid ArrayMethod specification"));
    }
    let name = if spec.name.is_null() {
        "unknown".to_owned()
    } else {
        // SAFETY: the name is a C string.
        unsafe { CStr::from_ptr(spec.name) }
            .to_string_lossy()
            .into_owned()
    };
    // SAFETY: nin+nout classes in the spec.
    let classes = unsafe { slice(spec.dtypes, size as usize) }
        .iter()
        .map(|&d| {
            if d.is_null() {
                own.ok_or_else(null_error)
            } else {
                metadata::class(py, d)
            }
        })
        .collect::<PyResult<Vec<_>>>()?;
    let mut slots = Slots::default();
    let mut cur = spec.slots;
    // SAFETY: the caller supplies a zero-terminated array of typed slots.
    unsafe {
        while (*cur).slot != 0 {
            let f = (*cur).pfunc;
            if f.is_null() {
                return Err(null_error());
            }
            match (*cur).slot {
                2 => slots.resolve = Some(std::mem::transmute::<Ptr, Resolver>(f)),
                3 => slots.get_loop = Some(std::mem::transmute::<Ptr, GetLoop>(f)),
                4 => slots.initial = Some(std::mem::transmute::<Ptr, Initial>(f)),
                5 => slots.strided = Some(std::mem::transmute::<Ptr, Loop>(f)),
                6 => slots.contiguous = Some(std::mem::transmute::<Ptr, Loop>(f)),
                7 => slots.unaligned = Some(std::mem::transmute::<Ptr, Loop>(f)),
                8 => slots.unaligned_contiguous = Some(std::mem::transmute::<Ptr, Loop>(f)),
                9 => slots.indexed = Some(std::mem::transmute::<Ptr, Loop>(f)),
                id => {
                    return Err(pyo3::exceptions::PyRuntimeError::new_err(format!(
                        "invalid slot number {id} in ArrayMethod {name}"
                    )));
                }
            }
            cur = cur.add(1);
        }
    }
    if slots.get_loop.is_none() {
        if slots.strided.is_none() {
            return Err(PyTypeError::new_err("Must provide a strided inner loop"));
        }
        if (spec.flags & 4 != 0) != slots.unaligned.is_some() {
            return Err(PyTypeError::new_err(
                "unaligned loop and NPY_METH_SUPPORTS_UNALIGNED must agree",
            ));
        }
    }
    // SAFETY: TYPE is initialized together with the C API.
    let handle = unsafe { Instance::create(&TYPE.bind(py), name.clone())? };
    let mut method = ArrayMethod::new(name, spec.nin as usize, &classes);
    method.flags = loop_flags(spec.flags);
    method.casting = if spec.casting == -1 && slots.resolve.is_some() {
        Casting::Unsafe
    } else {
        casting(spec.casting)?
    };
    method.resolve = resolve;
    method.bind = bind;
    if slots.initial.is_some() {
        method.initial = initial;
    }
    if slots.indexed.is_some() {
        method.indexed = Some(LoopFn::Strided(run_indexed));
    }
    method.data = Some(Arc::new(Native {
        caller: caller.cloned().map(Bound::unbind),
        method: handle.unbind(),
        slots,
        flags: spec.flags,
    }));
    Ok(method)
}

fn register(owner: &Bound<'_, PyUfunc>, method: ArrayMethod) -> PyResult<()> {
    let f = owner.ufunc();
    if method.nin != f.nin || method.nout != f.nout {
        return Err(PyValueError::new_err(
            "ArrayMethod argument count does not match ufunc",
        ));
    }
    if f.methods().any(|m| m.classes == method.classes) {
        return Err(PyTypeError::new_err(
            "a loop is already registered for these DTypes",
        ));
    }
    // SAFETY: the caller supplied callbacks and signatures for this ufunc.
    unsafe { f.add_method(method) };
    Ok(())
}

unsafe extern "C" fn add(obj: Object, spec: *const Spec) -> c_int {
    boundary(-1, |py| {
        let u = object(py, obj)?.cast_into::<PyUfunc>()?;
        // SAFETY: valid spec, borrowed only during registration.
        let method = unsafe { parse(py, spec, Some(u.as_any()), None)? };
        register(&u, method)?;
        Ok(0)
    })
}

unsafe extern "C" fn add_many(mut entry: *const LoopSlot) -> c_int {
    boundary(-1, |py| {
        if entry.is_null() {
            return Err(null_error());
        }
        // SAFETY: NULL name terminates the list. Entries use either a
        // NumPy attribute name or a module:qualified.attribute path.
        unsafe {
            while !(*entry).name.is_null() {
                let name = CStr::from_ptr((*entry).name)
                    .to_str()
                    .map_err(|_| PyValueError::new_err("invalid method name"))?;
                let (module, path) = name
                    .split_once(':')
                    .unwrap_or((rustynumpy_core::package::name(), name));
                let mut obj = py.import(module)?.into_any();
                for part in path.split('.') {
                    obj = obj.getattr(part)?;
                }
                let u = obj.cast::<PyUfunc>()?;
                let method = parse(py, (*entry).spec, Some(&obj), None)?;
                register(u, method)?;
                entry = entry.add(1);
            }
        }
        Ok(0)
    })
}

fn pattern(obj: &Obj<'_>) -> PyResult<ClassPattern> {
    if obj.is_none() {
        return Ok(ClassPattern::Any);
    }
    if obj.as_ptr() == descr::DESCR_TYPE.as_ptr().cast() {
        return Ok(ClassPattern::AnyDType);
    }
    let abstract_types = [
        ClassPattern::AnyInteger,
        ClassPattern::AnyFloat,
        ClassPattern::AnyComplex,
    ];
    for (class, kind) in descr::ABSTRACT_CLASSES.iter().zip(abstract_types) {
        if obj.as_ptr() == class.as_ptr().cast() {
            return Ok(kind);
        }
    }
    Ok(ClassPattern::Class(metadata::class(
        obj.py(),
        obj.as_ptr(),
    )?))
}

fn optional_classes(classes: &[Option<DTypeClass>]) -> Vec<Object> {
    classes
        .iter()
        .map(|c| c.map_or(null_mut(), |c| descr::class_storage(c).as_ptr().cast()))
        .collect()
}

unsafe extern "C" fn promote(obj: Object, patterns: Object, capsule: Object) -> c_int {
    boundary(-1, |py| {
        let owner = object(py, obj)?.cast_into::<PyUfunc>()?;
        let signature = object(py, patterns)?.cast_into::<PyTuple>()?;
        let patterns = signature
            .iter()
            .map(|item| pattern(&item))
            .collect::<PyResult<Vec<_>>>()?;
        if patterns.len() != owner.ufunc().nargs() {
            return Err(PyTypeError::new_err(
                "incorrect length for promoter signature",
            ));
        }
        let held = object(py, capsule)?.unbind();
        // SAFETY: only named promoter capsules are accepted.
        let ptr = unsafe { ffi::PyCapsule_GetPointer(capsule, c"numpy._ufunc_promoter".as_ptr()) };
        if ptr.is_null() {
            return Err(PyErr::fetch(py));
        }
        // SAFETY: the capsule's name specifies this function signature.
        let callback = unsafe { std::mem::transmute::<Ptr, Promoter>(ptr) };
        let caller = owner.clone().unbind();
        owner.ufunc().add_context_promoter(
            &patterns,
            Arc::new(move |_, actual, fixed| {
                let _capsule = &held;
                Python::attach(|py| -> PyResult<_> {
                    let ops = optional_classes(actual);
                    let signature = optional_classes(fixed);
                    let mut out = vec![null_mut(); actual.len()];
                    // SAFETY: all three arrays have one entry per argument.
                    let rc = unsafe {
                        callback(
                            caller.as_ptr(),
                            ops.as_ptr(),
                            signature.as_ptr(),
                            out.as_mut_ptr(),
                        )
                    };
                    if rc < 0 {
                        return match PyErr::take(py) {
                            Some(e) => Err(e),
                            None => Ok(None),
                        };
                    }
                    let items: Vec<_> = out
                        .into_iter()
                        .map(|p| {
                            // SAFETY: promoters transfer new references, possibly NULL.
                            unsafe { Bound::from_owned_ptr_or_opt(py, p) }
                        })
                        .collect();
                    let next = items
                        .iter()
                        .map(|value| {
                            value
                                .as_ref()
                                .map(|v| metadata::class(py, v.as_ptr()))
                                .transpose()
                        })
                        .collect::<PyResult<_>>()?;
                    Ok(Some(next))
                })
                .map_err(foreign)
            }),
        );
        Ok(0)
    })
}

struct Wrapper {
    original: Arc<ArrayMethod>,
    given: Given,
    translated: Translated,
}

struct WrappedCall {
    dtypes: Vec<DType>,
    bound: BoundLoop,
}

fn wrapper(method: &ArrayMethod) -> &Wrapper {
    method
        .data
        .as_ref()
        .unwrap()
        .downcast_ref()
        .expect("wrapper")
}

impl Wrapper {
    fn translate(
        &self,
        py: Python<'_>,
        input: &Descriptors,
        optional: bool,
    ) -> PyResult<Vec<Option<DType>>> {
        let m = &self.original;
        let mut out = vec![null_mut(); m.nargs()];
        let classes = class_ptrs(&m.classes);
        // SAFETY: all arrays contain exactly nargs entries, including NULL
        // for absent outputs during resolution.
        let rc = unsafe {
            (self.given)(
                m.nin as c_int,
                m.nout as c_int,
                classes.as_ptr(),
                input.as_ptr(),
                out.as_mut_ptr(),
            )
        };
        if rc < 0 {
            return Err(failed(py, "translation of input dtypes failed"));
        }
        outputs(py, &out, &m.classes, optional)
    }

    fn for_call(&self, dtypes: &[DType]) -> Result<Vec<DType>, Error> {
        Python::attach(|py| {
            let input = Descriptors::new(py, dtypes.iter().map(Some));
            let d: Vec<_> = self
                .translate(py, &input, false)
                .map_err(foreign)?
                .into_iter()
                .flatten()
                .collect();
            if d.iter()
                .zip(dtypes)
                .any(|(d, original)| d.itemsize() != original.itemsize())
            {
                return Err(Error::type_("wrapped loop requires view-compatible dtypes"));
            }
            Ok(d)
        })
    }
}

fn wrap_resolve(method: &ArrayMethod, given: &[Option<DType>]) -> Result<Resolution, Error> {
    let w = wrapper(method);
    Python::attach(|py| {
        let input = Descriptors::new(py, given.iter().map(Option::as_ref));
        let original = w.translate(py, &input, true).map_err(foreign)?;
        let resolved = (w.original.resolve)(&w.original, &original)?;
        let source = Descriptors::new(py, resolved.dtypes.iter().map(Some));
        let classes = class_ptrs(&method.classes);
        let mut out = vec![null_mut(); method.nargs()];
        // SAFETY: the registered translator returns an owned descriptor
        // for each operand of the new signature.
        let rc = unsafe {
            (w.translated)(
                method.nin as c_int,
                method.nout as c_int,
                classes.as_ptr(),
                input.as_ptr(),
                source.as_ptr(),
                out.as_mut_ptr(),
            )
        };
        if rc < 0 {
            return Err(foreign(failed(py, "translation of loop dtypes failed")));
        }
        let dtypes = outputs(py, &out, &method.classes, false)
            .map_err(foreign)?
            .into_iter()
            .flatten()
            .collect();
        Ok(Resolution {
            dtypes,
            casting: resolved.casting,
        })
    })
}

fn wrap_bind(method: &ArrayMethod, request: &LoopRequest<'_>) -> Result<BoundLoop, Error> {
    let w = wrapper(method);
    let dtypes = w.for_call(request.dtypes)?;
    let bound = (w.original.bind)(
        &w.original,
        &LoopRequest {
            dtypes: &dtypes,
            ..*request
        },
    )?;
    Ok(BoundLoop {
        func: LoopFn::Strided(wrap_run),
        flags: bound.flags,
        data: Some(Arc::new(WrappedCall { dtypes, bound })),
    })
}

unsafe fn wrap_run(
    ctx: &LoopCtx<'_>,
    args: &[*mut u8],
    dims: &[isize],
    steps: &[isize],
) -> Result<(), Error> {
    let p = ctx
        .data
        .unwrap()
        .downcast_ref::<WrappedCall>()
        .expect("wrapped call");
    // SAFETY: the translators supply equivalent views, checked for size.
    unsafe {
        p.bound
            .call(&wrapper(ctx.method).original, &p.dtypes, args, dims, steps)
    }
}

unsafe fn wrap_initial(
    method: &ArrayMethod,
    f: &Ufunc,
    dtypes: &[DType],
    empty: bool,
    out: *mut u8,
) -> Result<bool, Error> {
    let w = wrapper(method);
    let dtypes = w.for_call(dtypes)?;
    // SAFETY: the reduction element has the same size in both views.
    unsafe { (w.original.initial)(&w.original, f, &dtypes, empty, out) }
}

unsafe extern "C" fn wrap(
    obj: Object,
    new: *const Object,
    old: *const Object,
    given: Given,
    translated: Translated,
) -> c_int {
    boundary(-1, |py| {
        let u = object(py, obj)?.cast_into::<PyUfunc>()?;
        let n = u.ufunc().nargs();
        // SAFETY: both vectors have one class per operand.
        let new = classes(py, unsafe { slice(new, n) })?;
        let old = classes(py, unsafe { slice(old, n) })?;
        let original = u
            .ufunc()
            .methods()
            .find(|m| m.classes.as_slice() == old)
            .cloned()
            .ok_or_else(|| {
                PyTypeError::new_err(
                    "Did not find the to-be-wrapped loop in the ufunc with given DTypes.",
                )
            })?;
        let method = ArrayMethod {
            flags: original.flags,
            casting: original.casting,
            resolve: wrap_resolve,
            bind: wrap_bind,
            initial: wrap_initial,
            data: Some(Arc::new(Wrapper {
                original,
                given,
                translated,
            })),
            ..ArrayMethod::new("wrapped-method", u.ufunc().nin, &new)
        };
        register(&u, method)?;
        Ok(0)
    })
}
