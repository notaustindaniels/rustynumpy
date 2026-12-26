//! Printing with an object runtime whose objects can be arrays, print options as state, and
//! formats that golden files cannot hold. What is expected here was printed by NumPy.
//!
//! Every test starts with `set_runtime`: there is one runtime for the process, and the first
//! use of an object without it would install the default one for all threads.

use std::sync::Arc;

use rustynumpy_core::cast::{CastInfo, CastLoop, CastOpts};
use rustynumpy_core::dtype::{
    DType, DTypeClass, Metadata, NaKind, NaObject, ScalarType, TupleArg, UserClass, UserDType,
    VStringParams,
};
use rustynumpy_core::dtype_ops::{DTypeOps, dtype_ops};
use rustynumpy_core::object::{
    BinOp, CmpOp, MathFn, MethodCall, ObjectRef, ObjectRuntime, RawObject, UnOp, set_runtime,
};
use rustynumpy_core::printing::*;
use rustynumpy_core::{NdArray, Result, Scalar, bail};

/// An object: a reference to an array, or something with a text.
enum Object {
    Array(NdArray),
    Text(&'static str),
    /// Its `repr` fails.
    Broken,
}

struct Runtime;

fn object(o: Object) -> ObjectRef {
    // SAFETY: the count of the `Arc` is the one of the reference.
    unsafe { ObjectRef::from_owned(Arc::into_raw(Arc::new(o)) as RawObject) }
}

fn missing<T>() -> Result<T> {
    bail!(NotImplemented, "not used here")
}

// SAFETY: all objects are `Arc<Object>`, and tests do not share them between threads.
unsafe impl ObjectRuntime for Runtime {
    unsafe fn incref(&self, o: RawObject) {
        unsafe { Arc::increment_strong_count(o as *const Object) }
    }
    unsafe fn decref(&self, o: RawObject) {
        unsafe { Arc::decrement_strong_count(o as *const Object) }
    }
    fn binary(&self, _: BinOp, _: &ObjectRef, _: &ObjectRef) -> Result<ObjectRef> {
        missing()
    }
    fn unary(&self, _: UnOp, _: &ObjectRef) -> Result<ObjectRef> {
        missing()
    }
    fn compare(&self, _: CmpOp, _: &ObjectRef, _: &ObjectRef) -> Result<ObjectRef> {
        missing()
    }
    fn call_method(&self, _: &ObjectRef, _: &str, _: &[&ObjectRef]) -> Result<MethodCall> {
        missing()
    }
    fn math(&self, _: MathFn, _: &[&ObjectRef]) -> Result<ObjectRef> {
        missing()
    }
    fn get_attr(&self, _: &ObjectRef, _: &str) -> Result<Option<ObjectRef>> {
        missing()
    }
    fn type_name(&self, _: &ObjectRef) -> String {
        "object".to_owned()
    }
    fn is_true(&self, _: &ObjectRef) -> Result<bool> {
        missing()
    }
    fn hash(&self, _: &ObjectRef) -> Result<i64> {
        missing()
    }
    fn repr(&self, a: &ObjectRef) -> Result<String> {
        if a.as_raw().is_null() {
            return Ok("None".to_owned());
        }
        // SAFETY: see above.
        match unsafe { &*(a.as_raw() as *const Object) } {
            Object::Array(a) => array_repr(a),
            Object::Text(s) => Ok(s.to_string()),
            Object::Broken => bail!(Runtime, "no text"),
        }
    }
    fn str(&self, a: &ObjectRef) -> Result<String> {
        if a.as_raw().is_null() {
            return Ok("None".to_owned());
        }
        // SAFETY: see above.
        match unsafe { &*(a.as_raw() as *const Object) } {
            Object::Array(a) => array_str(a),
            _ => self.repr(a),
        }
    }
    fn from_scalar(&self, _: &Scalar) -> Result<ObjectRef> {
        missing()
    }
    unsafe fn load(&self, _: &DType, _: *const u8) -> Result<ObjectRef> {
        Ok(object(Object::Text("loaded")))
    }
    unsafe fn store(&self, _: &ObjectRef, _: &DType, _: *mut u8) -> Result<()> {
        missing()
    }
    /// Prints while it compares, like Python code could.
    fn same_metadata(&self, _: &Metadata, _: &Metadata) -> bool {
        array_str(&NdArray::from([1i64])).unwrap() == "[1]"
    }
}

/// An array of objects; `None` for null.
fn objects(shape: &[usize], items: Vec<Option<Object>>) -> NdArray {
    set_runtime(&Runtime);
    let a = NdArray::zeros(shape, DType::OBJECT).unwrap();
    for (i, item) in items.into_iter().enumerate() {
        if let Some(item) = item {
            set(&a, i, item);
        }
    }
    a
}

/// Store an object as element `i` of a contiguous array.
fn set(a: &NdArray, i: usize, item: Object) {
    assert!(i < a.size() && a.is_c_contiguous());
    // SAFETY: an element of an object array.
    unsafe { object(item).store(a.data_ptr().add(i * a.itemsize())) }
}

fn clear(a: &NdArray, i: usize) {
    // SAFETY: as above.
    unsafe { ObjectRef::NONE.store(a.data_ptr().add(i * a.itemsize())) }
}

fn repr(a: &NdArray) -> String {
    array_repr(a).unwrap()
}

#[test]
fn arrays_that_contain_themselves() {
    let zero = objects(&[], vec![None]);
    set(&zero, 0, Object::Array(zero.view()));
    assert_eq!(repr(&zero), "array(array(..., dtype=object), dtype=object)");
    assert_eq!(array2string(&zero).unwrap(), "array(..., dtype=object)");
    clear(&zero, 0);

    let one = objects(&[2], vec![None, None]);
    set(&one, 1, Object::Array(one.view()));
    assert_eq!(repr(&one), "array([None, array(..., dtype=object)], dtype=object)");
    assert_eq!(array_str(&one).unwrap(), "[None array(..., dtype=object)]");
    clear(&one, 1);
    assert_eq!(repr(&one), "array([None, None], dtype=object)");

    let (first, second) = (objects(&[], vec![None]), objects(&[], vec![None]));
    set(&first, 0, Object::Array(second.view()));
    set(&second, 0, Object::Array(first.view()));
    assert_eq!(repr(&first), "array(array(array(..., dtype=object), dtype=object), dtype=object)");
    assert_eq!(array_str(&first).unwrap(), "...");
    clear(&first, 0);
    assert_eq!(repr(&second), "array(array(None, dtype=object), dtype=object)");
    assert_eq!(array_str(&second).unwrap(), "None");
}

/// Looking for the array among those that are being printed can run code that prints.
#[test]
fn comparisons_that_print() {
    use std::cell::RefCell;
    thread_local! {
        static OTHER: RefCell<Option<NdArray>> = const { RefCell::new(None) };
    }
    set_runtime(&Runtime);
    let dtype = || {
        let na = NaObject { object: Arc::new(()), kind: NaKind::Other, name: "NA".to_owned() };
        DType::vstring(VStringParams { na: Some(Arc::new(na)), no_coerce: false })
    };
    let a = NdArray::zeros([1], dtype()).unwrap();
    OTHER.set(Some(a.view_dtype(dtype()).unwrap()));
    let show = |_: &Scalar| OTHER.with_borrow(|other| array_str(other.as_ref().unwrap()));
    let formatter = Some(Formatters::new().with(FormatterKey::NumpyStr, show));
    let opts = PrintOpts { formatter, ..Default::default() };
    assert_eq!(printoptions(&opts, |_| array_str(&a)).unwrap().unwrap(), "[...]");
    OTHER.set(None);
}

/// Two views of the same memory are different arrays if the caller says so.
#[test]
fn identities() {
    let a = objects(&[1], vec![None]);
    set(&a, 0, Object::Array(a.view()));
    let opts = ArrayReprOpts { identity: Some(1), ..Default::default() };
    let text = array_repr_with(&a, &opts).unwrap();
    assert_eq!(text, "array([array([array(..., dtype=object)], dtype=object)], dtype=object)");
    clear(&a, 0);
}

#[test]
fn text_of_several_lines() {
    let two = || Some(Object::Text("Line 1\nLine 2"));
    let a = objects(&[2, 2], vec![None, two(), two(), None]);
    assert_eq!(
        array2string(&a).unwrap(),
        "[[None Line 1\n       Line 2]\n [Line 1\n  Line 2 None]]"
    );
    let narrow = Array2StringOpts { max_line_width: Some(5), ..Default::default() };
    assert_eq!(
        array2string_with(&a, &narrow).unwrap(),
        "[[None\n  Line 1\n  Line 2]\n [Line 1\n  Line 2\n  None]]"
    );
    assert_eq!(
        repr(&a),
        "array([[None, Line 1\n              Line 2],\n       [Line 1\n        Line 2, None]], \
         dtype=object)"
    );

    let long = || Some(Object::Text("Line 1\nLooooooooooongestLine2\nLongerLine 3"));
    let a = objects(&[2, 2], vec![None, long(), long(), None]);
    assert_eq!(
        repr(&a),
        "array([[None, Line 1
              LooooooooooongestLine2
              LongerLine 3          ],
       [Line 1
        LooooooooooongestLine2
        LongerLine 3          , None]], dtype=object)"
    );
    let narrow = ArrayReprOpts { max_line_width: Some(20), ..Default::default() };
    assert_eq!(
        array_repr_with(&a, &narrow).unwrap(),
        "array([[None,
        Line 1
        LooooooooooongestLine2
        LongerLine 3          ],
       [Line 1
        LooooooooooongestLine2
        LongerLine 3          ,
        None]],
      dtype=object)"
    );
}

fn eye(n: usize) -> NdArray {
    let v = (0..n * n).map(|i| (i % (n + 1) == 0) as u8 as f64).collect();
    NdArray::from_shape_vec([n, n], v).unwrap()
}

#[test]
fn nested_arrays() {
    let ones = NdArray::from_shape_vec([3, 1], vec![1.0; 3]).unwrap();
    let items = vec![
        Some(Object::Array(eye(2))),
        Some(Object::Array(eye(3))),
        None,
        Some(Object::Array(ones)),
    ];
    assert_eq!(
        repr(&objects(&[2, 2], items)),
        "array([[array([[1., 0.],
               [0., 1.]]), array([[1., 0., 0.],
                                  [0., 1., 0.],
                                  [0., 0., 1.]])],
       [None, array([[1.],
                     [1.],
                     [1.]])]], dtype=object)"
    );
}

/// What fails inside leaves no traces, and `Display` never does.
#[test]
fn errors_of_elements() {
    let a = objects(&[2], vec![None, Some(Object::Broken)]);
    for _ in 0..2 {
        assert_eq!(array_repr(&a).unwrap_err().message(), "no text");
        assert_eq!(array_str(&a).unwrap_err().message(), "no text");
    }
    assert_eq!(a.to_string(), "<unprintable: no text>");
    assert_eq!(format!("{a:?}"), "<unprintable: no text>");
    clear(&a, 1);
    assert_eq!(a.to_string(), "[None None]");
}

struct Rational {
    ops: DTypeOps,
    own_text: bool,
}

impl UserDType for Rational {
    fn class_name(&self) -> &str {
        "numpy.dtype[rational]"
    }
    fn name(&self, _: &DType) -> String {
        "rational".to_owned()
    }
    fn kind(&self) -> char {
        'V'
    }
    fn char(&self) -> char {
        'r'
    }
    fn itemsize(&self) -> usize {
        8
    }
    fn alignment(&self) -> usize {
        4
    }
    fn cast_info(&self, _: &DType, _: DTypeClass, _: Option<&DType>) -> Result<Option<CastInfo>> {
        Ok(None)
    }
    fn cast_loop(&self, _: &DType, _: &DType, _: CastOpts) -> Result<CastLoop> {
        missing()
    }
    fn promote(&self, _: &DType, _: &DType) -> Result<Option<DType>> {
        Ok(None)
    }
    fn ops(&self) -> &DTypeOps {
        &self.ops
    }
    unsafe fn element_str(&self, dtype: &DType, ptr: *const u8) -> Result<String> {
        if !self.own_text {
            let runtime = rustynumpy_core::object::runtime();
            return runtime.str(&unsafe { runtime.load(dtype, ptr)? });
        }
        let [n, d] = unsafe { (ptr as *const [i32; 2]).read_unaligned() };
        Ok(if d == 1 { n.to_string() } else { format!("{n}/{d}") })
    }
    unsafe fn element_repr(&self, dtype: &DType, ptr: *const u8) -> Result<String> {
        Ok(format!("rational({})", unsafe { self.element_str(dtype, ptr)? }))
    }
}

fn rational(own_text: bool) -> DType {
    let ops = dtype_ops(&DType::void(8));
    let class = UserClass::register(Box::leak(Box::new(Rational { ops, own_text }))).unwrap();
    class.dtype(None)
}

#[test]
#[cfg_attr(miri, ignore)] // registered classes live forever
fn elements_of_other_types() {
    set_runtime(&Runtime);
    let dtype = rational(true);
    let a = NdArray::zeros([2], &dtype).unwrap();
    // SAFETY: the memory of two elements.
    unsafe { (a.data_ptr() as *mut [i32; 4]).write_unaligned([1, 2, 3, 1]) };
    assert_eq!(repr(&a), "array([1/2, 3], dtype=rational)");
    assert_eq!(array_str(&a).unwrap(), "[1/2 3]");
    let first = a.view_layout(0, Default::default(), Default::default()).unwrap();
    assert_eq!(repr(&first), "array(1/2, dtype=rational)");
    assert_eq!(array_str(&first).unwrap(), "1/2");
    let with = |key| Array2StringOpts {
        formatter: Some(Formatters::new().with(key, |x| Ok(format!("v{x}")))),
        ..Default::default()
    };
    assert_eq!(array2string_with(&a, &with(FormatterKey::Void)).unwrap(), "[v1/2 v3]");
    assert_eq!(array2string_with(&a, &with(FormatterKey::NumpyStr)).unwrap(), "[1/2 3]");

    let a = NdArray::zeros([1], rational(false)).unwrap();
    assert_eq!(array_str(&a).unwrap(), "[loaded]");
}

/// Numbers with fields print as numbers, scalars of foreign classes with their `str`.
#[test]
fn unusual_scalar_types() {
    set_runtime(&Runtime);
    let halves = DType::from_text("i2,i2", false).unwrap();
    let union = DType::from_tuple(DType::I32, TupleArg::DType(&halves)).unwrap();
    let a = NdArray::from([1i32, -20]).view_dtype(&union).unwrap();
    let text = "dtype=(numpy.int32, [('f0', '<i2'), ('f1', '<i2')])";
    assert_eq!(repr(&a), format!("array([  1, -20], {text})"));
    assert_eq!(array_str(&a).unwrap(), "[  1 -20]");
    assert_eq!(scalar_repr(&a.item_at(&[0]).unwrap()).unwrap(), "np.int32(1)");
    let opts = PrintOpts { legacy: Some(Legacy::V1_13), ..Default::default() };
    printoptions(&opts, |_| assert_eq!(repr(&a), format!("array([  1, -20], {text})"))).unwrap();

    let class = ScalarType::Other {
        class: Arc::new(()),
        module: "numpy.other".to_owned(),
        name: "Pair".to_owned(),
    };
    let floats = NdArray::from([0.1f32, 1.0, 20.0, 3.0]);
    let pair = DType::from_text("f4,f4", false).unwrap().with_scalar_type(Some(class));
    let a = floats.view_dtype(pair).unwrap();
    assert_eq!(array_str(&a).unwrap(), "[(0.1, 1.0) (20.0, 3.0)]");
    assert_eq!(
        scalar_repr(&a.item_at(&[0]).unwrap()).unwrap(),
        "np.other.Pair((0.1, 1.0), dtype=[('f0', '<f4'), ('f1', '<f4')])"
    );
    assert_eq!(
        repr(&a),
        "array([(0.1, 1.0), (20.0, 3.0)],
      dtype=(numpy.other.Pair, [('f0', '<f4'), ('f1', '<f4')]))"
    );
    assert!(!dtype_is_implied(a.dtype()).unwrap());
}

/// The examples of NumPy's tests with functions of their own.
#[test]
fn custom_formatters() {
    set_runtime(&Runtime);
    let text = |a: &NdArray, key: FormatterKey, f: fn(&Scalar) -> Result<String>| {
        let formatter = Some(Formatters::new().with(key, f));
        array2string_with(a, &Array2StringOpts { formatter, ..Default::default() }).unwrap()
    };
    fn int(x: &Scalar) -> i64 {
        match x {
            Scalar::I64(v) => *v,
            other => panic!("{other:?} is no int64"),
        }
    }
    let x = NdArray::from([0i64, 1, 2]);
    let size = |x: &Scalar| {
        Ok(match int(x) {
            0 => ".",
            1 => "o",
            _ => "O",
        }
        .to_owned())
    };
    assert_eq!(text(&x, FormatterKey::All, size), "[. o O]");
    assert_eq!(text(&x, FormatterKey::IntKind, size), "[. o O]");
    assert_eq!(text(&x, FormatterKey::Int, |x| Ok(format!("{:#x}", int(x)))), "[0x0 0x1 0x2]");
    let x = NdArray::from([0.0, 1.0, 2.0]);
    let fixed = |x: &Scalar| scalar_format(x, ".2f");
    assert_eq!(text(&x, FormatterKey::FloatKind, fixed), "[0.00 1.00 2.00]");
    assert_eq!(text(&x, FormatterKey::Float, fixed), "[0.00 1.00 2.00]");
}

#[test]
fn subclasses_have_their_own_name() {
    set_runtime(&Runtime);
    let name = |a: &NdArray| {
        let opts = ArrayReprOpts { class_name: "sub".to_owned(), ..Default::default() };
        array_repr_with(a, &opts).unwrap()
    };
    let a = NdArray::from_shape_vec([2, 2], vec![1i64, 2, 3, 4]).unwrap();
    assert_eq!(name(&a), "sub([[1, 2],\n     [3, 4]])");
    let ones = NdArray::from_shape_vec([2, 2], vec![1i32; 4]).unwrap().view_dtype("i4,i4");
    assert_eq!(
        name(&ones.unwrap()),
        "sub([[(1, 1)],\n     [(1, 1)]], dtype=[('f0', '<i4'), ('f1', '<i4')])"
    );
}

#[test]
fn override_repr() {
    set_runtime(&Runtime);
    let a = NdArray::from([0i64, 1]);
    let replaced = Some(OverrideRepr::new(|a| Ok(format!("{} elements", a.size()))));
    let opts = PrintOpts { override_repr: replaced, ..Default::default() };
    set_printoptions(&opts).unwrap();
    assert_eq!(format!("{a:?} {a}"), "2 elements [0 1]");
    // Any other change of the options ends it.
    set_printoptions(&PrintOpts::default()).unwrap();
    assert_eq!(format!("{a:?} {a}"), "array([0, 1]) [0 1]");
}

fn precision(n: isize) -> PrintOpts {
    PrintOpts { precision: Some(n), ..Default::default() }
}

fn active() -> isize {
    get_printoptions().unwrap().precision
}

#[test]
fn options_end_with_their_block() {
    set_runtime(&Runtime);
    set_printoptions(&precision(5)).unwrap();
    let inner = printoptions(&precision(2), |options| {
        assert_eq!((options.precision, active()), (2, 2));
        set_printoptions(&precision(3)).unwrap();
        assert_eq!(active(), 3);
        printoptions(&PrintOpts::default(), |_| assert_eq!(active(), 3)).unwrap();
        active()
    });
    assert_eq!((inner.unwrap(), active()), (3, 5));

    let failed = std::panic::catch_unwind(|| {
        let _ = printoptions(&precision(1), |_| panic!("on purpose"));
    });
    assert!(failed.is_err());
    assert_eq!(active(), 5);
    let nan = PrintOpts { threshold: Some(f64::NAN), ..Default::default() };
    assert!(set_printoptions(&nan).is_err());
    assert!(printoptions(&nan, |_| unreachable!("the block does not start")).is_err());
    assert_eq!(active(), 5);

    // Every thread has its own options.
    std::thread::spawn(|| {
        assert_eq!(active(), 8);
        set_printoptions(&precision(7)).unwrap();
        assert_eq!(active(), 7);
    })
    .join()
    .unwrap();
    assert_eq!(active(), 5);
}

/// Only what is shown is read: the memory of this array does not exist.
#[test]
fn huge_arrays() {
    set_runtime(&Runtime);
    let one = NdArray::from([1.5f64]);
    let n = 100_000_000;
    let a = one.broadcast_to([n, 3, n / 1000]).unwrap();
    let start = std::time::Instant::now();
    let text = array_str(&a).unwrap();
    assert!(text.starts_with("[[[1.5 1.5 1.5 ... 1.5 1.5 1.5]\n"));
    assert!(repr(&a).ends_with("shape=(100000000, 3, 100000))"));
    assert!(cfg!(miri) || start.elapsed().as_secs() < 5);
}

/// Elements of every kind at odd addresses and in both byte orders.
#[test]
fn packed_elements() {
    set_runtime(&Runtime);
    let text = "i1,>f8,U1,>c8,>M8[D],S2,(2,2)>i2,>U1,e,V2,m8[s]";
    let mut bytes = [0u8; 110];
    for i in [3, 17, 24, 31, 38, 45, 52, 59, 73, 80, 87, 101, 108] {
        bytes[i] = 1;
    }
    for (i, c) in [(9, b'A'), (42, b'A'), (64, b'B'), (97, b'B')] {
        bytes[i] = c;
    }
    let a = NdArray::from(bytes).view_dtype(text).unwrap();
    assert_eq!(
        array_str(&a).unwrap(),
        "[(0, 5.43230922e-312, 'A', 0.+2.3509887e-38j, '11761191-01-21', b'', [[256,   0], \
         [  0,   1]], 'A', 0., b'\\x01\\x00',   1099511627776)\n \
         (0, 2.12199579e-314, 'B', 0.+9.1835496e-41j,    '47904-06-17', b'', [[  1,   0], \
         [  0,   0]], 'B', 0., b'\\x00\\x01', 281474976710656)]"
    );
    assert!(scalar_repr(&a.item_at(&[0]).unwrap()).unwrap().starts_with(
        "np.void((0, 5.43230922487e-312, 'A', 0.+2.3509887e-38j, '11761191-01-21', b'', \
         [[256,   0], [  0,   1]], 'A', 0.0, b'\\x01\\x00', 1099511627776), dtype=["
    ));
}
