//! What C extensions can do to ufuncs. The first two tests have the ufuncs of NumPy's modules
//! `_operand_flag_tests` and `_struct_ufunc_tests`.

use super::*;
use crate::math::fpstatus;
use crate::nditer::{IterFlags, OpFlags};
use crate::ufunc::reduce::{ReduceArgs, prepare_reduce};
use crate::ufunc::{LoopFlags, LoopFn};
use smallvec::smallvec;

fn run(ufunc: &Ufunc, inputs: &[Input<'_>]) -> Result<Outputs> {
    // SAFETY: the tests keep their arrays alive, and give the right flags to those that
    // nobody may write to.
    unsafe { prepare(ufunc, &CallArgs::new(inputs))?.run() }
}

/// # Safety
/// See [`Kernel`].
unsafe fn add_in_place(args: &[*mut u8], dims: &[isize], steps: &[isize]) {
    for i in 0..dims[0] {
        let [a, b] = [0, 1].map(|k| args[k].wrapping_offset(i * steps[k]).cast::<i64>());
        // SAFETY: guaranteed by the caller.
        unsafe { a.write(a.read() + b.read()) };
    }
}

#[test]
fn inputs_that_are_written_to() {
    let mut ufunc = Ufunc::new("inplace_add", 2, 0).unwrap();
    ufunc.op_flags = smallvec![OpFlags::READWRITE, OpFlags::NONE];
    // SAFETY: the loop is for `i64`.
    unsafe { ufunc.add_loop(&[TypeNum::INT64; 2], LoopFn::Kernel(add_in_place), None) };
    let add = |ufunc: &Ufunc, a: &RawArray, b: &Allocated| {
        let result = run(ufunc, &[a.into(), b.into()]);
        result.map_or_else(|err| describe(&err), |_| a.show())
    };
    let (matrix, row) = (arange("i8", &[2, 3]), arange("i8", &[3]));
    assert_eq!(add(&ufunc, matrix.raw(), &row), "<i8[2,3] 0 2 4 3 5 7");
    // Buffers are written back.
    let small = arange("i4", &[2, 3]);
    assert_eq!(add(&ufunc, small.raw(), &row), "<i4[2,3] 0 2 4 3 5 7");
    let constant = borrow(&[3], &[0_i64, 1, 2]);
    assert_eq!(
        add(&ufunc, &constant, &row),
        "ValueError: operand array with iterator write flag set is read-only"
    );

    // Adding several numbers to one is a reduction, which has to be allowed.
    let numbers = arange("i8", &[2, 3]);
    assert!(add(&ufunc, row.raw(), &numbers).starts_with("ValueError"));
    ufunc.iter_flags = IterFlags::REDUCE_OK;
    assert_eq!(add(&ufunc, row.raw(), &numbers), "<i8[3] 3 6 9");
    // This number is one that nobody will ever see.
    let one = Literal::int(1);
    let outputs = run(&ufunc, &[(&one).into(), (&row).into()]).unwrap();
    assert!(outputs.is_empty());
}

/// # Safety
/// See [`Kernel`].
unsafe fn add_triplets(args: &[*mut u8], dims: &[isize], steps: &[isize]) {
    for i in 0..dims[0] {
        let [a, b, out] = [0, 1, 2].map(|k| args[k].wrapping_offset(i * steps[k]).cast::<u64>());
        for field in 0..3 {
            // SAFETY: guaranteed by the caller.
            unsafe {
                out.add(field)
                    .write(a.add(field).read() + b.add(field).read())
            };
        }
    }
}

#[test]
fn loops_for_structured_dtypes() {
    let triplet = |dtype: &str| {
        let fields = ["f0", "f1", "f2"].map(|name| (name, dt(dtype)));
        DType::structured(fields, false).unwrap()
    };
    fn structs<T: Element>(dtype: DType, values: &[T]) -> RawArray {
        let data = values.as_ptr().cast_mut().cast();
        RawArray::contiguous(data, &[values.len() as isize / 3], dtype, false)
    }
    /// The numbers in an array of triplets.
    fn fields(array: &RawArray) -> String {
        let shape = [array.size() as isize, 3];
        RawArray::contiguous(array.data, &shape, dt("u8"), false).show()
    }

    let ufunc = Ufunc::new("add_triplet", 2, 1).unwrap();
    let func = LoopFn::Kernel(add_triplets);
    let dtypes = [(); 3].map(|()| triplet("u8"));
    // SAFETY: the loop works for all triplets of these numbers.
    let add_loop = |dtypes| unsafe { ufunc.add_structured_loop(dtypes, func, None) };
    add_loop(&dtypes).unwrap();
    assert_eq!(
        show(add_loop(&dtypes)),
        "RuntimeError: loop already registered"
    );
    let numbers = [(); 3].map(|()| dt("u8"));
    assert_eq!(
        show(add_loop(&numbers)),
        "TypeError: unknown user-defined type"
    );

    let values = [1_u64, 2, 3, 4, 5, 6];
    let a = structs(triplet("u8"), &values);
    let add = |b: &RawArray| {
        let outputs = run(&ufunc, &[(&a).into(), b.into()])?;
        let sum = outputs[0].as_ref().unwrap();
        assert!(sum.dtype.equiv(&triplet("u8")));
        Ok(fields(sum))
    };
    assert_eq!(add(&a).unwrap(), "<u8[2,3] 2 4 6 8 10 12");
    // Other structs are cast, as long as nothing can get lost.
    let small = [10_u32, 20, 30];
    let small = structs(triplet("u4"), &small);
    assert_eq!(add(&small).unwrap(), "<u8[2,3] 11 22 33 14 25 36");
    let not_supported = "TypeError: ufunc 'add_triplet' not supported for the input types, and \
                         the inputs could not be safely coerced to any supported types according \
                         to the casting rule ''safe''";
    let signed = structs(triplet("i8"), &values);
    assert_eq!(describe(&add(&signed).unwrap_err()), not_supported);
    let numbers = arange("u8", &[2]);
    assert_eq!(describe(&add(numbers.raw()).unwrap_err()), not_supported);

    // SAFETY: the array is alive.
    let sum = unsafe { prepare_reduce(&ufunc, &ReduceArgs::new(&a)).unwrap().run() };
    assert_eq!(fields(&sum.unwrap().unwrap()), "<u8[1,3] 5 7 9");
}

#[test]
fn loops_can_be_exchanged() {
    unsafe fn twice<T: rnp_math::Float>(args: &[*mut u8], dims: &[isize], steps: &[isize]) {
        for i in 0..dims[0] {
            let [x, out] = [0, 1].map(|k| args[k].wrapping_offset(i * steps[k]).cast::<T>());
            // SAFETY: guaranteed by the caller.
            unsafe { out.write(T::TWO * x.read()) };
        }
    }
    unsafe fn infinite(args: &[*mut u8], dims: &[isize], steps: &[isize]) {
        for i in 0..dims[0] {
            let out = args[1].wrapping_offset(i * steps[1]).cast::<f64>();
            // SAFETY: guaranteed by the caller.
            unsafe { out.write(f64::INFINITY) };
        }
        fpstatus::raise_divide_by_zero();
    }

    let mut ufunc = Ufunc::new("test", 1, 1).unwrap();
    ufunc.flags = LoopFlags::NO_FP_ERRORS;
    // SAFETY: use each dtype's own storage for the same operation.
    unsafe {
        ufunc.add_loop(&[TypeNum::Double; 2], LoopFn::Kernel(twice::<f64>), None);
        ufunc.add_loop(
            &[TypeNum::LongDouble; 2],
            LoopFn::Kernel(twice::<rnp_math::LongDouble>),
            None,
        );
    }
    let results = |dtype: &str| {
        let outputs = run(&ufunc, &[(&arange(dtype, &[3])).into()]).unwrap();
        elements(outputs[0].as_ref().unwrap()).join(" ")
    };
    assert_eq!(results("d"), "0.0 2.0 4.0");

    let double = [TypeNum::Double; 2];
    // SAFETY: the loops are for `f64`. For other types nothing is replaced.
    let replace = |types: &[_], func| unsafe { ufunc.replace_loop(types, func) };
    assert!(replace(&[TypeNum::Int; 2], LoopFn::Kernel(infinite)).is_none());
    let old = replace(&double, LoopFn::Kernel(infinite)).unwrap();
    // The new loop may raise errors, although the old one did not.
    let warnings = warnings(|| {
        assert_eq!(results("d"), "inf inf inf");
        Ok(())
    });
    assert_eq!(warnings, ["Runtime: divide by zero encountered in test"]);
    // Other loops are still the same.
    assert_eq!(results("g"), "0.0 2.0 4.0");

    // What was put in is what one gets back.
    let new = replace(&double, old).unwrap();
    assert_eq!(results("d"), "0.0 2.0 4.0");
    replace(&double, new).unwrap();
    assert_eq!(results("d"), "inf inf inf");
}
