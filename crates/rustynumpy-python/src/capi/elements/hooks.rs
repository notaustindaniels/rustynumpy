// Public, legacy ndarray element operations. The historical integer index
// after NPY_VOID continues in castdict. Only flexible types need an array
// for their element size. Fixed-width operations may receive a null context.
use super::*;
use rustynumpy_core::format::parse::{
    fromstring::{LongLong as Signed64, NativeLongDouble, TextNumber, ULongLong as Unsigned64},
    numpyos::ScanError,
};
use rustynumpy_core::math::{c64, c128, f16};
use rustynumpy_core::sort_kernels::{SortError, SortKey, SortKind, generic};
use rustynumpy_core::{creation, loops, select};
use std::ffi::{c_long, c_ulong};

pub(super) fn configure<const N: usize>(table: &mut ArrFuncs) {
    macro_rules! ptr {
        ($f:path) => {
            $f as *const () as Ptr
        };
    }
    let num = TypeNum::ALL[N];
    if num != TypeNum::Object && num != TypeNum::VString {
        if (18..=22).contains(&N) {
            macro_rules! casts {
                ($($n:literal),+) => {
                    $(table.cast[$n] = ptr!(cast::<N, $n>);)+
                }
            }
            casts!(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16);
        }
        table.cast[18] = ptr!(cast::<N, 18>);
        table.cast[19] = ptr!(cast::<N, 19>);
        table.cast[20] = ptr!(cast::<N, 20>);
    }
    table.compare = ptr!(compare::<N>);
    if num != TypeNum::Void {
        table.argmax = ptr!(extreme::<N, true>);
        table.argmin = ptr!(extreme::<N, false>);
    }
    if loops::dot(num).is_some() {
        table.dotfunc = ptr!(dot::<N>);
    }
    if num == TypeNum::VString {
        table.copyswap = null_mut();
        table.copyswapn = null_mut();
    }
    if N <= 17 || (21..=23).contains(&N) {
        table.fill = ptr!(fill::<N>);
        table.fillwithscalar = ptr!(fillwithscalar::<N>);
    } else {
        table.fillwithscalar = null_mut();
    }
    if N <= 16 || (21..=23).contains(&N) {
        table.sort = [ptr!(sort::<N, 0>), ptr!(sort::<N, 1>), ptr!(sort::<N, 2>)];
        table.argsort = [
            ptr!(argsort::<N, 0>),
            ptr!(argsort::<N, 1>),
            ptr!(argsort::<N, 2>),
        ];
    }
    macro_rules! reader {
        ($ty:ty) => {{
            table.fromstr = ptr!(fromstr::<$ty>);
            if !num.is_datetime() {
                table.scanfunc = ptr!(scan::<$ty>);
            }
        }};
    }
    use TypeNum::*;
    match num {
        Bool => reader!(bool),
        Byte => reader!(i8),
        UByte => reader!(u8),
        Short => reader!(i16),
        UShort => reader!(u16),
        Int => reader!(i32),
        UInt => reader!(u32),
        Long => reader!(c_long),
        ULong => reader!(c_ulong),
        LongLong | Datetime | Timedelta => reader!(Signed64),
        ULongLong => reader!(Unsigned64),
        Half => reader!(f16),
        Float => reader!(f32),
        Double => reader!(f64),
        LongDouble => reader!(NativeLongDouble),
        CFloat => reader!(c64),
        CDouble => reader!(c128),
        _ => {}
    }
}

// Called once while installing numpy.core, before publishing the table.
// PyDataType_GetArrFuncs itself may be called without a Python thread state.
pub(super) fn cast_dicts(py: Python<'_>) -> PyResult<()> {
    fn register<const N: usize>(py: Python<'_>) -> PyResult<()> {
        let d = PyDescr::builtin(py, TypeNum::ALL[N]);
        // SAFETY: each table and all its capsules live as long as the type.
        unsafe {
            let ptr = get_funcs(d.as_descr_ptr());
            if !(*ptr).castdict.is_null() {
                return Ok(());
            }
            let dict = PyDict::new(py);
            let add = |id: i32, f: Ptr| -> PyResult<()> {
                let capsule = Bound::from_owned_ptr_or_err(
                    py,
                    ffi::PyCapsule_New(f, std::ptr::null(), None),
                )?;
                dict.set_item(id, capsule)
            };
            if (18..=22).contains(&N) {
                add(23, cast::<N, 23> as *const () as Ptr)?;
            }
            if N != 17 {
                add(21, cast::<N, 21> as *const () as Ptr)?;
                add(22, cast::<N, 22> as *const () as Ptr)?;
            }
            (*ptr).castdict = dict.into_ptr();
        }
        Ok(())
    }
    macro_rules! install_all {
        ($($n:literal),+) => { $(register::<$n>(py)?;)+ }
    }
    install_all!(
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23
    );
    Ok(())
}

// Callers pass native scalar elements. Structured elements are different:
// fields retain their own byte order and can be separated by padding. In
// particular, canonicalizing a record can move an object pointer to what
// is actually an integer or padding in the caller's storage.
fn context_dtype<const N: usize>(context: Option<&Arr<'_>>) -> DType {
    let dtype = dt::<N>(context);
    if dtype.is_swapped() {
        dtype.to_native()
    } else {
        dtype.clone()
    }
}

// A vector cast has two optional ndarray contexts. Item sizes and
// datetime metadata come from them. The runs themselves are native.
unsafe extern "C" fn cast<const A: usize, const B: usize>(
    src: *const u8,
    dst: *mut u8,
    n: isize,
    source: Object,
    target: Object,
) {
    boundary((), |py| {
        let (a, b) = (maybe_array(py, source)?, maybe_array(py, target)?);
        let from = context_dtype::<A>(a.as_ref());
        let to = context_dtype::<B>(b.as_ref());
        // SAFETY: the caller supplies consecutive elements of the given types.
        unsafe {
            transfer::cast_raw_arrays(
                n.max(0) as usize,
                src,
                dst,
                from.itemsize() as isize,
                to.itemsize() as isize,
                &from,
                &to,
            )
        }
        .or_raise()
    });
}

unsafe extern "C" fn compare<const N: usize>(x: *const u8, y: *const u8, obj: Object) -> c_int {
    boundary(0, |py| {
        let a = maybe_array(py, obj)?;
        let rule = select::Comparator::new(&context_dtype::<N>(a.as_ref())).or_raise()?;
        // SAFETY: both values are readable native elements.
        Ok(unsafe { rule.compare(x, y) }.or_raise()? as c_int)
    })
}

unsafe extern "C" fn extreme<const N: usize, const MAX: bool>(
    data: *mut u8,
    n: isize,
    out: *mut isize,
    obj: Object,
) -> c_int {
    boundary(-1, |py| {
        let context = maybe_array(py, obj)?;
        let values = RawArray::contiguous(
            data,
            &[n.max(0)],
            context_dtype::<N>(context.as_ref()),
            false,
        );
        let result = RawArray::scalar(out.cast(), TypeNum::INTP.into());
        let operation = if MAX { select::argmax } else { select::argmin };
        // SAFETY: the input has n values and the output is one writable intp.
        unsafe { operation(&values, Some(0), Some(&result), false) }.or_raise()?;
        Ok(0)
    })
}

unsafe extern "C" fn fill<const N: usize>(data: *mut u8, n: isize, obj: Object) -> c_int {
    boundary(-1, |py| {
        let context = maybe_array(py, obj)?;
        let values = RawArray::contiguous(
            data,
            &[n.max(0)],
            context_dtype::<N>(context.as_ref()),
            true,
        );
        // SAFETY: the caller supplied the first two terms, with space for n.
        unsafe { creation::fill_range(&values) }.or_raise()?;
        Ok(0)
    })
}

unsafe extern "C" fn dot<const N: usize>(
    x: *const u8,
    sx: isize,
    y: *const u8,
    sy: isize,
    out: *mut u8,
    n: isize,
    _obj: Object,
) {
    boundary((), |_| {
        let mul = loops::dot(TypeNum::ALL[N]).ok_or_else(null_error)?;
        // SAFETY: aligned native vectors of the indicated length and strides.
        unsafe { mul(x, sx, y, sy, out, n.max(0) as usize) }.or_raise()
    })
}

unsafe extern "C" fn sort<const N: usize, const K: usize>(
    values: *mut u8,
    n: isize,
    _obj: Object,
) -> c_int {
    // SAFETY: the caller supplies one writable run of n native elements.
    unsafe { sort_run(TypeNum::ALL[N], K, values, null_mut(), n) }
}

unsafe extern "C" fn argsort<const N: usize, const K: usize>(
    values: *mut u8,
    perm: *mut isize,
    n: isize,
    _obj: Object,
) -> c_int {
    if perm.is_null() && n > 0 {
        return -1;
    }
    // SAFETY: the caller supplies a valid permutation of the input.
    unsafe { sort_run(TypeNum::ALL[N], K, values, perm, n) }
}

unsafe fn sort_run(num: TypeNum, k: usize, values: *mut u8, perm: *mut isize, n: isize) -> c_int {
    boundary(-1, |_| {
        let kind = [SortKind::Quick, SortKind::Heap, SortKind::Stable][k];
        let n = n.max(0) as usize;
        // SAFETY: a native run and optionally a writable index permutation.
        if kind == SortKind::Quick && unsafe { select::try_quicksort(num, values, perm, n) } {
            return Ok(0);
        }
        let dtype = DType::builtin_ref(num);
        let rule = select::Comparator::new(dtype).or_raise()?;
        let size = dtype.itemsize();
        // SAFETY: a valid contiguous native run. For argsort, keep the
        // caller's input permutation (lexsort relies on this).
        let sorted = unsafe {
            // For half precision the standalone ArrFuncs.compare puts
            // NaNs first. The typed sort and argsort callbacks use
            // half_tag::less instead, which puts all NaNs last.
            let cmp = |a: *const u8, b: *const u8| {
                if num == TypeNum::Half {
                    let rank = |p: *const u8| p.cast::<f16>().read_unaligned().rank::<false>();
                    Ok(rank(a).cmp(&rank(b)))
                } else {
                    rule.compare(a, b)
                }
            };
            if perm.is_null() {
                generic::sort(values, n, size, kind, cmp)
            } else {
                generic::argsort(values, perm, n, size, kind, cmp)
            }
        };
        match sorted {
            Ok(()) => Ok(0),
            Err(SortError::Compare(e)) => Err(e).or_raise(),
            Err(SortError::NoMemory) => Err(pyo3::exceptions::PyMemoryError::new_err("sort")),
        }
    })
}

unsafe extern "C" fn fromstr<T: TextNumber>(
    text: *mut c_char,
    dst: *mut T,
    end: *mut *mut c_char,
    _d: Object,
) -> c_int {
    boundary(-1, |_| {
        // SAFETY: a terminated text argument and space for one native element.
        unsafe {
            let (value, used) = T::from_text(CStr::from_ptr(text).to_bytes());
            dst.write_unaligned(value);
            if !end.is_null() {
                end.write(text.add(used));
            }
        }
        Ok(0)
    })
}

unsafe extern "C" fn scan<T: TextNumber>(
    stream: *mut libc::FILE,
    dst: *mut T,
    _sep: Ptr,
    _d: Object,
) -> c_int {
    boundary(-1, |_| {
        match T::scan(&mut array::file::Bytes(stream)) {
            Ok(value) => {
                // SAFETY: the output holds a native element of this type.
                unsafe { dst.write_unaligned(value) };
                Ok(1)
            }
            Err(ScanError::EndOfFile) => Ok(libc::EOF),
            Err(ScanError::Mismatch) => Ok(0),
        }
    })
}
