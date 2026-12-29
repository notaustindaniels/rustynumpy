//! How the loops of the `umath` module treat stacks, failures, floating point flags
//! and arguments that are out of the ordinary.

use rnp_linalg::umath::{GUFUNCS, take_memory_error};
use rnp_math::fpstatus::{self, FpFlags};

/// An operand made of `f64`: complex numbers have a trailing dimension of 2 and the
/// type character `D`.
struct Operand {
    data: Vec<f64>,
    kind: char,
    /// Sizes of the core dimensions.
    core: Vec<usize>,
    /// Whether all iterations use the same matrix.
    shared: bool,
}

fn real(data: &[f64], core: &[usize]) -> Operand {
    Operand {
        data: data.to_vec(),
        kind: 'd',
        core: core.to_vec(),
        shared: false,
    }
}

fn shared(data: &[f64], core: &[usize]) -> Operand {
    Operand {
        shared: true,
        ..real(data, core)
    }
}

/// An output with recognisable contents.
fn output(count: usize, kind: char, core: &[usize]) -> Operand {
    let parts = if kind == 'D' { 2 } else { 1 };
    let len = count * core.iter().product::<usize>() * parts;
    Operand {
        data: vec![-77.0; len],
        kind,
        core: core.to_vec(),
        shared: false,
    }
}

/// Runs a loop and returns the exceptions it raises on top of those in `before`.
fn call(
    name: &str,
    count: usize,
    dims: &[usize],
    operands: &mut [&mut Operand],
    before: FpFlags,
) -> FpFlags {
    let ufunc = GUFUNCS.iter().find(|g| g.name == name).unwrap();
    let types: String = operands.iter().map(|x| x.kind).collect();
    let typed = ufunc.loops.iter().find(|l| l.types == types).unwrap();
    let mut all = vec![count as isize];
    all.extend(dims.iter().map(|&n| n as isize));
    let (mut outer, mut inner) = (Vec::new(), Vec::new());
    for x in operands.iter() {
        let mut step = if x.kind == 'D' { 16 } else { 8 };
        let mut core = vec![0; x.core.len()];
        for (step_of, &n) in core.iter_mut().zip(&x.core).rev() {
            *step_of = step;
            step *= n as isize;
        }
        inner.extend(core);
        outer.push(if x.shared { 0 } else { step });
    }
    outer.extend(inner);
    let args: Vec<*mut u8> = operands
        .iter_mut()
        .map(|x| x.data.as_mut_ptr() as *mut u8)
        .collect();
    fpstatus::clear();
    fpstatus::raise(before);
    // SAFETY: the operands are contiguous and have the sizes the steps say.
    unsafe { (typed.run)(&args, &all, &outer) };
    fpstatus::take()
}

fn close(x: &[f64], y: &[f64]) -> bool {
    x.len() == y.len() && x.iter().zip(y).all(|(x, y)| (x - y).abs() <= 1e-14)
}

#[test]
fn one_failure_does_not_spoil_the_rest() {
    let mut a = real(
        &[1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 2.0, 4.0, 2.0, 0.0, 0.0, 4.0],
        &[2, 2],
    );
    let mut x = output(3, 'd', &[2, 2]);
    let flags = call("inv", 3, &[2], &mut [&mut a, &mut x], FpFlags::NONE);
    assert_eq!(flags, FpFlags::INVALID);
    assert!(close(&x.data[..4], &[-2.0, 1.0, 1.5, -0.5]));
    assert!(x.data[4..8].iter().all(|x| x.is_nan()));
    assert!(close(&x.data[8..], &[0.5, 0.0, 0.0, 0.25]));

    let mut b = shared(&[2.0, 4.0], &[2]);
    let mut x = output(3, 'd', &[2]);
    let operands = &mut [&mut a, &mut b, &mut x];
    let flags = call("solve1", 3, &[2], operands, FpFlags::NONE);
    assert_eq!(flags, FpFlags::INVALID);
    assert!(close(&x.data[..2], &[0.0, 1.0]) && close(&x.data[4..], &[1.0, 1.0]));
    assert!(x.data[2..4].iter().all(|x| x.is_nan()));

    let mut a = real(&[1.0, 9.0, 2.0, 1.0, 4.0, 9.0, 2.0, 5.0], &[2, 2]);
    let mut x = output(2, 'd', &[2, 2]);
    let flags = call("cholesky_lo", 2, &[2], &mut [&mut a, &mut x], FpFlags::NONE);
    assert_eq!(flags, FpFlags::INVALID);
    assert!(x.data[..4].iter().all(|x| x.is_nan()));
    assert_eq!(x.data[4..], [2.0, 0.0, 1.0, 2.0]);
}

#[test]
fn flags_before_and_after() {
    let mut a = real(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
    for (before, after) in [
        (FpFlags::NONE, FpFlags::NONE),
        (FpFlags::OVERFLOW | FpFlags::UNDERFLOW, FpFlags::NONE),
        (FpFlags::ALL, FpFlags::INVALID),
    ] {
        let mut x = output(1, 'd', &[2, 2]);
        let flags = call("inv", 1, &[2], &mut [&mut a, &mut x], before);
        assert_eq!(flags, after);
        // The determinant leaves everything as it was.
        let mut x = output(1, 'd', &[]);
        let flags = call("det", 1, &[2], &mut [&mut a, &mut x], before);
        assert_eq!(flags.0 & before.0, before.0);
        assert!(close(&x.data, &[-2.0]));
        assert_eq!(
            flags.contains(FpFlags::INVALID),
            before.contains(FpFlags::INVALID)
        );
    }
    // It overflows, which is not invalid.
    let mut a = real(&[1e200, 0.0, 0.0, -1e200], &[2, 2]);
    let mut x = output(1, 'd', &[]);
    let flags = call("det", 1, &[2], &mut [&mut a, &mut x], FpFlags::NONE);
    assert_eq!(x.data, [f64::NEG_INFINITY]);
    assert!(flags.contains(FpFlags::OVERFLOW) && !flags.contains(FpFlags::INVALID));
    // The determinant of NaN is.
    let mut a = real(&[1.0, 0.0, 0.0, f64::NAN], &[2, 2]);
    let flags = call("det", 1, &[2], &mut [&mut a, &mut x], FpFlags::NONE);
    assert!(x.data[0].is_nan() && flags.contains(FpFlags::INVALID));
}

/// The compiler computes some things that are not needed, which must not have an effect.
#[test]
fn no_flags_without_a_reason() {
    let matrices = [
        [1.0, 0.5, 0.5, 1.0],
        [0.0, 1.0, 1.0, 0.0],
        [1.0, 2.0, 2.0, 4.0], // This one and the next are singular.
        [0.0, 0.0, 0.0, 1.0],
    ];
    let real_parts = matrices.as_flattened();
    let complex: Vec<f64> = real_parts.iter().flat_map(|&x| [x, 0.0]).collect();
    for (kind, data) in [('d', real_parts), ('D', &complex)] {
        let mut a = Operand {
            kind,
            ..real(data, &[2, 2])
        };
        let mut x = output(4, kind, &[]);
        let flags = call("det", 4, &[2], &mut [&mut a, &mut x], FpFlags::NONE);
        assert_eq!(flags, FpFlags::NONE, "{kind}");
        let step = x.data.len() / 4;
        let result: Vec<f64> = x.data.iter().step_by(step).copied().collect();
        assert!(close(&result, &[0.75, -1.0, 0.0, 0.0]), "{result:?}");

        let (mut sign, mut log) = (output(4, kind, &[]), output(4, 'd', &[]));
        let operands = &mut [&mut a, &mut sign, &mut log];
        let flags = call("slogdet", 4, &[2], operands, FpFlags::NONE);
        assert_eq!(flags, FpFlags::NONE, "{kind}");
        assert_eq!(log.data[1..], [0.0, -f64::INFINITY, -f64::INFINITY]);

        // That a matrix is singular is the only thing that this reports.
        let mut x = output(4, kind, &[2, 2]);
        let flags = call("inv", 4, &[2], &mut [&mut a, &mut x], FpFlags::NONE);
        assert_eq!(flags, FpFlags::INVALID, "{kind}");
    }
}

#[test]
fn nothing_to_do() {
    let mut a = real(&[], &[2, 2]);
    let mut x = output(0, 'd', &[2, 2]);
    let flags = call("inv", 0, &[2], &mut [&mut a, &mut x], FpFlags::NONE);
    assert_eq!(flags, FpFlags::NONE);

    // An empty matrix has the determinant 1.
    let mut a = real(&[], &[0, 0]);
    let (mut sign, mut log) = (output(2, 'd', &[]), output(2, 'd', &[]));
    let operands = &mut [&mut a, &mut sign, &mut log];
    call("slogdet", 2, &[0], operands, FpFlags::NONE);
    assert_eq!((sign.data, log.data), (vec![1.0; 2], vec![0.0; 2]));
    let mut x = output(2, 'd', &[]);
    call("det", 2, &[0], &mut [&mut a, &mut x], FpFlags::NONE);
    assert_eq!(x.data, [1.0; 2]);

    // LAPACK does not write the singular vectors of an empty matrix.
    let (mut u, mut s, mut v) = (
        output(1, 'd', &[2, 2]),
        output(1, 'd', &[0]),
        output(1, 'd', &[0, 0]),
    );
    let mut a = real(&[], &[2, 0]);
    let operands = &mut [&mut a, &mut u, &mut s, &mut v];
    call("svd_f", 1, &[2, 0, 0], operands, FpFlags::NONE);
    assert_eq!(u.data, [1.0, 0.0, 0.0, 1.0]);
}

#[test]
fn least_squares_without_rows() {
    let mut a = real(&[], &[0, 2]);
    let mut b = real(&[], &[0, 1]);
    let mut cut = real(&[1e-15], &[]);
    let (mut x, mut residual, mut s) = (
        output(1, 'd', &[2, 1]),
        output(1, 'd', &[1]),
        output(1, 'd', &[0]),
    );
    let mut rank = [-77i32; 2];
    let ufunc = GUFUNCS.iter().find(|g| g.name == "lstsq").unwrap();
    let typed = ufunc.loops.iter().find(|l| l.types == "dddddid").unwrap();
    let args = [
        a.data.as_mut_ptr() as *mut u8,
        b.data.as_mut_ptr() as *mut u8,
        cut.data.as_mut_ptr() as *mut u8,
        x.data.as_mut_ptr() as *mut u8,
        residual.data.as_mut_ptr() as *mut u8,
        rank.as_mut_ptr() as *mut u8,
        s.data.as_mut_ptr() as *mut u8,
    ];
    let steps = [0, 0, 0, 0, 0, 0, 0, 16, 8, 8, 8, 8, 8, 8, 8];
    // SAFETY: the operands are contiguous and have the sizes the steps say.
    unsafe { (typed.run)(&args, &[1, 0, 2, 1, 0], &steps) };
    assert_eq!(x.data, [0.0; 2]);
    assert!(residual.data[0].is_nan());
    assert_eq!(rank, [0, -77]);
}

#[test]
fn least_squares_without_right_hand_sides() {
    // The middle matrix returns early, even between two failures.
    let mut a = [[1.0f64, 0.0, 0.0, 1.0], [0.0; 4], [1.0; 4]];
    let mut cut = 1e-15f64;
    let mut rank = [-77i32; 3];
    let mut s = [[-77.0f64; 2]; 3];
    let mut unused = -77.0f64;
    let empty = (&raw mut unused).cast::<u8>();
    let args = [
        a.as_mut_ptr().cast(),
        empty,
        (&raw mut cut).cast(),
        empty,
        empty,
        rank.as_mut_ptr().cast(),
        s.as_mut_ptr().cast(),
    ];
    let steps = [32, 0, 0, 0, 0, 4, 16, 16, 8, 0, 8, 0, 8, 8, 8];
    fpstatus::clear();
    // SAFETY: three 2-by-2 matrices, one shared cutoff, and matching
    // outputs. The right-hand sides, solutions and residuals have no entries.
    unsafe { rnp_linalg::umath::lstsq::<f64>(&args, &[3, 2, 2, 0, 2], &steps) };
    assert_eq!(fpstatus::take(), FpFlags::INVALID);
    assert_eq!(rank, [-1, 0, -1]);
    assert!(s[0].iter().chain(&s[2]).all(|v| v.is_nan()));
    assert_eq!(s[1], [0.0; 2]);
    assert_eq!(unused, -77.0);
}

#[test]
fn too_large_for_memory() {
    // The outputs stay as they are, and nothing is read.
    let n = 1usize << 40;
    for (name, dims, outputs) in [
        ("det", vec![n], 1),
        ("slogdet", vec![n], 2),
        ("inv", vec![n], 1),
        ("eigvalsh_lo", vec![n], 1),
        ("cholesky_up", vec![n], 1),
        ("svd", vec![n, n, n], 1),
        ("svd_f", vec![n, n, n], 3),
        ("qr_r_raw", vec![n, n, n], 1),
    ] {
        let ufunc = GUFUNCS.iter().find(|g| g.name == name).unwrap();
        let typed = ufunc
            .loops
            .iter()
            .find(|l| l.types.starts_with('d'))
            .unwrap();
        let mut all = vec![1];
        all.extend(dims.iter().map(|&n| n as isize));
        let mut out = [-77.0f64; 4];
        let args: Vec<*mut u8> = out[..1 + outputs]
            .iter_mut()
            .map(|x| x as *mut f64 as *mut u8)
            .collect();
        assert!(!take_memory_error());
        // SAFETY: the loop gives up before it touches the operands.
        unsafe { (typed.run)(&args, &all, &[0; 20]) };
        assert!(take_memory_error(), "{name}");
        assert_eq!(out, [-77.0; 4], "{name}");
    }
}

#[test]
fn reduced_q_of_the_wrong_size() {
    let mut a = real(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
    let mut tau = real(&[0.0; 3], &[3]);
    let mut q = output(1, 'd', &[2, 3]);
    let operands = &mut [&mut a, &mut tau, &mut q];
    let flags = call("qr_reduced", 1, &[2, 2, 3], operands, FpFlags::NONE);
    assert_eq!(flags, FpFlags::INVALID);
    assert!(q.data.iter().all(|x| x.is_nan()));
}

#[test]
fn decompositions_of_a_stack() {
    // Q and R of two matrices, of which the second one is the first one doubled.
    let mut a = real(
        &[3.0, 1.0, 4.0, 2.0, 0.0, 5.0, 6.0, 2.0, 8.0, 4.0, 0.0, 10.0],
        &[3, 2],
    );
    let mut tau = output(2, 'd', &[2]);
    call(
        "qr_r_raw",
        2,
        &[3, 2, 2],
        &mut [&mut a, &mut tau],
        FpFlags::NONE,
    );
    assert!(close(&a.data[..2], &[-5.0, -2.2]) && close(&a.data[6..8], &[-10.0, -4.4]));
    let mut q = output(2, 'd', &[3, 2]);
    let operands = &mut [&mut a, &mut tau, &mut q];
    call("qr_reduced", 2, &[3, 2, 2], operands, FpFlags::NONE);
    assert!(close(&q.data[..6], &q.data[6..]));
    let mut full = output(2, 'd', &[3, 3]);
    let operands = &mut [&mut a, &mut tau, &mut full];
    call("qr_complete", 2, &[3, 2], operands, FpFlags::NONE);
    for i in 0..3 {
        assert!(close(
            &full.data[3 * i..3 * i + 2],
            &q.data[2 * i..2 * i + 2]
        ));
        let row = &full.data[3 * i..3 * i + 3];
        assert!((row.iter().map(|x| x * x).sum::<f64>() - 1.0).abs() < 1e-15);
    }

    // Eigenvalues of real matrices are complex numbers.
    let mut a = real(&[0.0, -1.0, 1.0, 0.0, 2.0, 1.0, 0.0, 3.0], &[2, 2]);
    let (mut w, mut v) = (output(2, 'D', &[2]), output(2, 'D', &[2, 2]));
    call("eig", 2, &[2], &mut [&mut a, &mut w, &mut v], FpFlags::NONE);
    assert_eq!(w.data, [0.0, 1.0, 0.0, -1.0, 2.0, 0.0, 3.0, 0.0]);
    let r = 0.5f64.sqrt();
    assert!(close(&v.data[..8], &[r, 0.0, r, 0.0, 0.0, -r, 0.0, r]));
    assert!(close(&v.data[8..], &[1.0, 0.0, r, 0.0, 0.0, 0.0, r, 0.0]));
}
