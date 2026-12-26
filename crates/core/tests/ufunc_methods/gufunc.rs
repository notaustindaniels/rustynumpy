//! Generalized ufuncs, against `tools/golden/gen_ufunc_gufunc.py`. The kernels are those of
//! NumPy's `_umath_tests.c.src` and `_operand_flag_tests.c`.

use std::ops::{Add, Mul, Sub};
use std::sync::LazyLock;

use rustynumpy_core::args::{Casting, Order};
use rustynumpy_core::dtype::TypeArg;
use rustynumpy_core::element::Element;
use rustynumpy_core::error::Result;
use rustynumpy_core::ufunc::{Identity, LoopCtx, LoopDef, LoopFn, UFunc, UFuncOpts};
use rustynumpy_core::{NdArray, bail};
use rustynumpy_testkit::{Arg, Case, Value, golden};

use crate::kernels::{real, types};

/// Numbers, whose integers wrap around.
trait Number: Element + Default {
    fn plus(self, other: Self) -> Self;
    fn minus(self, other: Self) -> Self;
    fn times(self, other: Self) -> Self;
}
macro_rules! number {
    ($t:ty, $add:expr, $sub:expr, $mul:expr) => {
        impl Number for $t {
            fn plus(self, other: $t) -> $t {
                $add(self, other)
            }
            fn minus(self, other: $t) -> $t {
                $sub(self, other)
            }
            fn times(self, other: $t) -> $t {
                $mul(self, other)
            }
        }
    };
}
number!(i64, i64::wrapping_add, i64::wrapping_sub, i64::wrapping_mul);
number!(f32, Add::add, Sub::sub, Mul::mul);
number!(f64, Add::add, Sub::sub, Mul::mul);

/// One operand of the outer loop: reads and writes elements by their core indices.
#[derive(Clone, Copy)]
struct Core<'a> {
    at: *mut u8,
    steps: &'a [isize],
}

impl Core<'_> {
    fn place(&self, index: &[usize]) -> *mut u8 {
        let offset: isize = index.iter().zip(self.steps).map(|(i, s)| *i as isize * s).sum();
        self.at.wrapping_offset(offset)
    }
    fn get<T: Element>(&self, index: &[usize]) -> T {
        // SAFETY: the kernels stay within the core dimensions.
        unsafe { T::read(self.place(index)) }
    }
    fn set<T: Element>(&self, index: &[usize], value: T) {
        // SAFETY: as above.
        unsafe { T::write(self.place(index), value) }
    }
}

/// Call `f` for every step of the outer loop. `ndims`: the number of core dimensions of
/// each operand.
fn outer<const N: usize>(
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
    ndims: [usize; N],
    f: impl Fn([Core; N]),
) {
    for i in 0..dims[0] as isize {
        let mut at = N;
        f(std::array::from_fn(|k| {
            let own = &steps[at..at + ndims[k]];
            at += ndims[k];
            Core { at: args[k].wrapping_offset(i * steps[k]), steps: own }
        }));
    }
}

unsafe fn inner1d<T: Number>(
    _: &LoopCtx,
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
) -> Result<()> {
    outer(args, dims, steps, [1, 1, 0], |[a, b, o]| {
        let sum =
            (0..dims[1]).fold(T::default(), |s, i| s.plus(a.get::<T>(&[i]).times(b.get(&[i]))));
        o.set(&[], sum);
    });
    Ok(())
}

unsafe fn innerwt<T: Number>(
    _: &LoopCtx,
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
) -> Result<()> {
    outer(args, dims, steps, [1, 1, 1, 0], |[a, b, w, o]| {
        let term = |i| a.get::<T>(&[i]).times(b.get(&[i])).times(w.get(&[i]));
        o.set(&[], (0..dims[1]).fold(T::default(), |s, i| s.plus(term(i))));
    });
    Ok(())
}

unsafe fn matrix_multiply<T: Number>(
    _: &LoopCtx,
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
) -> Result<()> {
    let (m, n, p) = (dims[1], dims[2], dims[3]);
    outer(args, dims, steps, [2, 2, 2], |[a, b, o]| {
        // The order matters for an output that is one of the inputs.
        for i in 0..m {
            if n == 0 {
                (0..p).for_each(|k| o.set(&[i, k], T::default()));
            }
            for j in 0..n {
                let x: T = a.get(&[i, j]);
                for k in 0..p {
                    if j == 0 {
                        o.set(&[i, k], T::default());
                    }
                    o.set(&[i, k], o.get::<T>(&[i, k]).plus(x.times(b.get(&[j, k]))));
                }
            }
        }
    });
    Ok(())
}

unsafe fn cross1d<T: Number>(
    _: &LoopCtx,
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
) -> Result<()> {
    outer(args, dims, steps, [1, 1, 1], |[a, b, o]| {
        // The output may be one of the inputs.
        let [a, b] = [a, b].map(|x| [0, 1, 2].map(|i| x.get::<T>(&[i])));
        for i in 0..3 {
            let (j, k) = ((i + 1) % 3, (i + 2) % 3);
            o.set(&[i], a[j].times(b[k]).minus(a[k].times(b[j])));
        }
    });
    Ok(())
}

unsafe fn cumsum<T: Number>(
    _: &LoopCtx,
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
) -> Result<()> {
    outer(args, dims, steps, [1, 1], |[a, o]| {
        let mut sum = T::default();
        for i in 0..dims[1] {
            sum = sum.plus(a.get(&[i]));
            o.set(&[i], sum);
        }
    });
    Ok(())
}

macro_rules! euclidean_pdist {
    ($t:ty) => {{
        unsafe fn run(
            _: &LoopCtx,
            args: &[*mut u8],
            dims: &[usize],
            steps: &[isize],
        ) -> Result<()> {
            let (n, d, p) = (dims[1], dims[2], dims[3]);
            // NumPy's kernel trusts the caller with this.
            assert_eq!(p, n * n.saturating_sub(1) / 2);
            outer(args, dims, steps, [2, 1], |[a, o]| {
                let mut at = 0;
                for (i, j) in (0..n).flat_map(|i| (i + 1..n).map(move |j| (i, j))) {
                    let difference = |k| a.get::<$t>(&[i, k]) - a.get::<$t>(&[j, k]);
                    let sum = (0..d).fold(0.0, |s: $t, k| s + difference(k) * difference(k));
                    o.set(&[at], sum.sqrt());
                    at += 1;
                }
            });
            Ok(())
        }
        run as LoopFn
    }};
}

unsafe fn conv1d_full(
    _: &LoopCtx,
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
) -> Result<()> {
    let (m, n, p) = (dims[1], dims[2], dims[3]);
    outer(args, dims, steps, [1, 1, 1], |[x, y, o]| {
        for k in 0..p {
            let range = (k + 1).saturating_sub(n)..m.min(k + 1);
            let term = |i: usize| x.get::<f64>(&[i]) * y.get::<f64>(&[k - i]);
            o.set(&[k], range.fold(0.0, |s, i| s + term(i)));
        }
    });
    Ok(())
}

fn conv1d_full_dims(_: &UFunc, sizes: &mut [Option<usize>]) -> Result<()> {
    let (m, n) = (sizes[0].unwrap(), sizes[1].unwrap());
    if m == 0 && n == 0 {
        bail!(
            Value,
            "conv1d_full: both inputs have core dimension 0; the function requires that at least \
             one input has positive size."
        );
    }
    let p = *sizes[2].get_or_insert(m + n - 1);
    if p != m + n - 1 {
        bail!(
            Value,
            "conv1d_full: the core dimension p of the out parameter does not equal m + n - 1, \
             where m and n are the core dimensions of the inputs x and y; got m={m} and n={n} so \
             p must be {}, but got p={p}.",
            m + n - 1
        );
    }
    Ok(())
}

unsafe fn always_error(_: &LoopCtx, _: &[*mut u8], _: &[usize], _: &[isize]) -> Result<()> {
    bail!(Runtime, "How unexpected :)!")
}

/// Eigenvalues and eigenvectors of a multiple of the identity.
unsafe fn eigh_lo<T: Number + From<f32>>(
    _: &LoopCtx,
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
) -> Result<()> {
    outer(args, dims, steps, [2, 1, 2], |[a, w, v]| {
        for i in 0..dims[1] {
            w.set(&[i], a.get::<T>(&[i, i]));
            for j in 0..dims[1] {
                v.set(&[i, j], T::from(if i == j { 1.0 } else { 0.0 }));
            }
        }
    });
    Ok(())
}

unsafe fn inplace_add(
    _: &LoopCtx,
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
) -> Result<()> {
    outer(args, dims, steps, [0, 0], |[a, b]| a.set(&[], a.get::<i64>(&[]).plus(b.get(&[]))));
    Ok(())
}

fn build(
    name: &str,
    nin: usize,
    nout: usize,
    signature: Option<&str>,
    rows: &[(&str, LoopFn)],
) -> UFunc {
    let rows = rows.iter().map(|(text, func)| LoopDef::new(types(text), *func)).collect();
    UFunc::new(name, nin, nout, Identity::None, signature, rows).unwrap()
}

static UFUNCS: LazyLock<Vec<UFunc>> = LazyLock::new(|| {
    let products: [(&str, LoopFn); 3] = [
        ("lll", matrix_multiply::<i64>),
        ("fff", matrix_multiply::<f32>),
        ("ddd", matrix_multiply::<f64>),
    ];
    let f32s = euclidean_pdist!(f32);
    let f64s = euclidean_pdist!(f64);
    let error: [(&str, LoopFn); 1] = [("ddd", always_error)];
    vec![
        build(
            "inner1d",
            2,
            1,
            Some("(i),(i)->()"),
            &[("lll", inner1d::<i64>), ("ddd", inner1d::<f64>)],
        ),
        build(
            "innerwt",
            3,
            1,
            Some("(i),(i),(i)->()"),
            &[("llll", innerwt::<i64>), ("dddd", innerwt::<f64>)],
        ),
        build("matrix_multiply", 2, 1, Some("(m,n),(n,p)->(m,p)"), &products),
        build("matmul", 2, 1, Some("(m?,n),(n,p?)->(m?,p?)"), &products),
        build(
            "cross1d",
            2,
            1,
            Some("(3),(3)->(3)"),
            &[("lll", cross1d::<i64>), ("ddd", cross1d::<f64>)],
        ),
        build("euclidean_pdist", 1, 1, Some("(n,d)->(p)"), &[("ff", f32s), ("dd", f64s)]),
        build("cumsum", 1, 1, Some("(i)->(i)"), &[("ll", cumsum::<i64>), ("dd", cumsum::<f64>)]),
        build("conv1d_full", 2, 1, Some("(m),(n)->(p)"), &[("ddd", conv1d_full)])
            .with_core_dims(conv1d_full_dims),
        build(
            "eigh_lo",
            1,
            2,
            Some("(m,m)->(m),(m,m)"),
            &[("fff", eigh_lo::<f32>), ("ddd", eigh_lo::<f64>)],
        ),
        build("always_error", 2, 1, None, &error),
        build("always_error_gufunc", 2, 1, Some("(i),()->()"), &error),
        build("inplace_add", 2, 0, None, &[("ll", inplace_add)]).with_in_place_input(0),
    ]
});

fn call(ufunc: &UFunc, case: &Case) -> Result<Value> {
    let inputs: Vec<_> = case.args().into_iter().map(Arg::operand).collect();
    let mut opts = UFuncOpts {
        casting: case.kwarg_or("casting", Casting::SameKind, Arg::casting),
        order: case.kwarg_or("order", Order::K, Arg::order),
        mask: case.opt_kwarg("where").map(Arg::array),
        axis: case.opt_kwarg("axis").map(Arg::isize),
        axes: case.opt_kwarg("axes").map(|axes| axes.items().into_iter().map(Arg::axis).collect()),
        keepdims: case.opt_kwarg("keepdims").map(Arg::bool),
        ..Default::default()
    };
    if let Some(out) = case.opt_kwarg("out") {
        opts.out = match out.is_array() {
            true => [Some(out.array())].into_iter().collect(),
            false => out.items().into_iter().map(Arg::opt_array).collect(),
        };
    }
    if let Some(dtype) = case.opt_kwarg("dtype") {
        opts.signature = ufunc.signature_from_dtype(TypeArg::Instance(dtype.dtype()))?;
    }
    let mut out = ufunc.call_with(&inputs, &opts)?;
    Ok(match out.len() {
        1 => out.pop().unwrap().into(),
        _ => Value::Tuple(out.into_iter().map(Value::from).collect()),
    })
}

#[test]
fn generalized() {
    golden!("ufunc_gufunc").layout().run(|case| {
        let ufunc = UFUNCS.iter().find(|u| u.name() == case.op()).expect("a ufunc of this test");
        call(ufunc, case)
    });
}

/// The usual products. NumPy copies their outputs if they overlap any input.
#[test]
#[ignore = "late: needs W-linear"]
fn products_of_matrices() {
    golden!("ufunc_matmul").layout().run(|case| call(real(case.op()), case));
}

/// A few calls with small operands, which can also run where golden files cannot be read.
#[test]
fn overlapping_and_converted_operands() {
    let find = |name: &str| UFUNCS.iter().find(|u| u.name() == name).unwrap();
    let multiply = find("matrix_multiply");
    let block = |a: &NdArray, start: isize, shape: [usize; 2]| {
        let steps = a.strides().iter().copied().collect();
        a.view_layout(start * a.itemsize() as isize, shape.into_iter().collect(), steps).unwrap()
    };
    let nine = || NdArray::from_shape_vec([3, 3], (0..9).map(f64::from).collect()).unwrap();
    let opts = |out: NdArray| UFuncOpts {
        out: [Some(out)].into_iter().collect(),
        casting: Casting::Unsafe,
        ..Default::default()
    };

    let y = nine();
    let other = NdArray::from_shape_vec([2, 2], vec![1i64, 2, 3, 4]).unwrap();
    let inputs = [block(&y, 0, [2, 2]).into(), other.into()];
    multiply.call_with(&inputs, &opts(block(&y, 4, [2, 2]))).unwrap();
    assert_eq!(y.to_vec::<f64>().unwrap(), [0.0, 1.0, 2.0, 3.0, 3.0, 4.0, 6.0, 15.0, 22.0]);

    let y = nine();
    let other = NdArray::from_shape_vec([3, 2], vec![1i64, 2, 1, 2, 3, 4]).unwrap();
    let inputs = [(&y).into(), other.into()];
    multiply.call_with(&inputs, &opts(block(&y, 0, [3, 2]))).unwrap();
    assert_eq!(y.to_vec::<f64>().unwrap(), [7.0, 10.0, 2.0, 22.0, 34.0, 5.0, 37.0, 58.0, 8.0]);

    let stack = [0, 1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4, 5, 6, 7, 8, 9];
    let stack = NdArray::from_shape_vec([2, 3, 3], stack.to_vec()).unwrap();
    let columns = NdArray::from_shape_vec([3, 3], vec![0i32, 3, 6, 1, 4, 7, 2, 5, 8]).unwrap();
    let r = multiply.call([(&stack).into(), (&columns).into()]).unwrap();
    assert_eq!(r.shape(), [2, 3, 3]);
    assert_eq!(
        r.to_vec::<i64>().unwrap(),
        [5, 14, 23, 14, 50, 86, 23, 86, 149, 8, 26, 44, 17, 62, 107, 26, 98, 170]
    );

    let y = NdArray::from_shape_vec([3, 3], (0..9).map(|i| i as f32).collect()).unwrap();
    let column = |i: isize| {
        let steps = [y.strides()[0]].into_iter().collect();
        y.view_layout(i * 4, [3].into_iter().collect(), steps).unwrap()
    };
    let row = y.view_layout(0, [3].into_iter().collect(), [4].into_iter().collect()).unwrap();
    find("inner1d").call_with(&[(&y).into(), row.into()], &opts(column(2))).unwrap();
    assert_eq!(y.to_vec::<f32>().unwrap(), [0.0, 1.0, 5.0, 3.0, 4.0, 14.0, 6.0, 7.0, 23.0]);
}
