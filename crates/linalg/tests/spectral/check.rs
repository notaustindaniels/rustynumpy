//! Comparison of decompositions, which are unique only up to factors of modulus 1 and, where
//! eigenvalues or singular values coincide, up to a rotation of their common space.
//!
//! Each function first checks what the results have to fulfil, then compares them with those of
//! NumPy as far as the matrix determines them. At the end the arrays get the expected elements, so
//! that the usual comparison after it is about their types, shapes and memory.

use rustynumpy_core::array::moveaxis;
use rustynumpy_core::{DType, NdArray, c128};
use rustynumpy_math::blas::cpu::{self, Level};

/// Allowed errors in units of `n * eps * |A|`. All of the algorithms are backward stable with
/// small constants, and both results have such an error.
const FACTOR: f64 = 20.0;

#[derive(Clone, Debug)]
pub struct Dense {
    pub rows: usize,
    pub cols: usize,
    /// By rows.
    pub data: Vec<c128>,
}

impl Dense {
    pub fn at(&self, i: usize, j: usize) -> c128 {
        self.data[i * self.cols + j]
    }
    fn from_fn(rows: usize, cols: usize, f: impl Fn(usize, usize) -> c128) -> Dense {
        let data = (0..rows * cols).map(|i| f(i / cols, i % cols)).collect();
        Dense { rows, cols, data }
    }
    pub fn adjoint(&self) -> Dense {
        Dense::from_fn(self.cols, self.rows, |i, j| self.at(j, i).conj())
    }
    pub fn times(&self, b: &Dense) -> Dense {
        assert_eq!(self.cols, b.rows);
        let element = |i, j| (0..self.cols).map(|k| self.at(i, k) * b.at(k, j)).sum();
        Dense::from_fn(self.rows, b.cols, element)
    }
    /// The matrix with the columns multiplied by numbers.
    fn scaled(&self, w: &[c128]) -> Dense {
        Dense::from_fn(self.rows, self.cols, |i, j| self.at(i, j) * w[j])
    }
    fn columns(&self, columns: &[usize]) -> Dense {
        Dense::from_fn(self.rows, columns.len(), |i, j| self.at(i, columns[j]))
    }
    /// Frobenius norm, without overflow.
    pub fn size(&self) -> f64 {
        let largest = self.data.iter().map(|x| x.norm()).fold(0.0, f64::max);
        if largest == 0.0 {
            return 0.0;
        }
        largest * self.data.iter().map(|x| (x / largest).norm_sqr()).sum::<f64>().sqrt()
    }
    pub fn distance(&self, b: &Dense) -> f64 {
        assert_eq!((self.rows, self.cols), (b.rows, b.cols));
        Dense::from_fn(self.rows, self.cols, |i, j| self.at(i, j) - b.at(i, j)).size()
    }
    fn identity(n: usize) -> Dense {
        Dense::from_fn(n, n, |i, j| c128::from(f64::from(u8::from(i == j))))
    }
    pub fn is_finite(&self) -> bool {
        self.data.iter().all(|x| x.is_finite())
    }
    /// The Hermitian matrix that has one triangle in common with this one.
    pub fn hermitian(&self, upper: bool) -> Dense {
        Dense::from_fn(self.rows, self.cols, |i, j| {
            if i == j {
                self.at(i, i).re.into()
            } else if (i < j) == upper {
                self.at(i, j)
            } else {
                self.at(j, i).conj()
            }
        })
    }
}

fn numbers(a: &NdArray) -> Vec<c128> {
    a.astype(DType::C128).unwrap().to_vec::<c128>().unwrap()
}

/// The matrices of a stack.
pub fn matrices(a: &NdArray) -> Vec<Dense> {
    let [.., rows, cols] = *a.shape() else { panic!("not a matrix") };
    let count: usize = a.shape()[..a.ndim() - 2].iter().product();
    let all = numbers(a);
    let size = rows * cols;
    (0..count).map(|i| Dense { rows, cols, data: all[i * size..(i + 1) * size].to_vec() }).collect()
}

/// The vectors of a stack.
fn vectors(a: &NdArray) -> Vec<Vec<c128>> {
    let n = a.shape()[a.ndim() - 1];
    let count: usize = a.shape()[..a.ndim() - 1].iter().product();
    let all = numbers(a);
    (0..count).map(|i| all[i * n..(i + 1) * n].to_vec()).collect()
}

/// The unit of rounding of the results.
pub fn precision(a: &NdArray) -> f64 {
    match a.dtype().itemsize() / if a.dtype().kind() == 'c' { 2 } else { 1 } {
        4 => f32::EPSILON.into(),
        _ => f64::EPSILON,
    }
}

/// How exact the results have to be, relative to the size of the matrix.
#[derive(Clone, Copy)]
pub struct Accuracy {
    /// Of the calculation.
    pub calculation: f64,
    /// Of the numbers in the results.
    pub results: f64,
}

impl Accuracy {
    /// `single`: the whole calculation has single precision, not only the results.
    pub fn new(results: &NdArray, n: usize, single: bool) -> Accuracy {
        let results = precision(results);
        let eps = if single { f64::from(f32::EPSILON) } else { f64::EPSILON };
        Accuracy { calculation: FACTOR * n.max(1) as f64 * eps, results }
    }
    /// For a product of matrices with `n` columns.
    fn both(self, n: usize) -> f64 {
        self.calculation + 2.0 * n as f64 * self.results
    }
}

fn assert_near(what: &str, distance: f64, bound: f64) {
    assert!(distance <= bound, "{what}: error {distance:e}, allowed {bound:e}");
}

fn assert_orthonormal(what: &str, q: &Dense, accuracy: Accuracy) {
    let error = q.adjoint().times(q).distance(&Dense::identity(q.cols));
    assert_near(what, error, accuracy.both(q.cols));
}

/// Compare the spaces of orthonormal vectors that belong to different values. `values` are those
/// that NumPy found for the columns of `expected`, and `skip` says which have no space of their own.
fn assert_same_spaces(
    what: &str,
    values: &[f64],
    ours: &Dense,
    expected: &Dense,
    size: f64,
    accuracy: Accuracy,
    skip: impl Fn(f64) -> bool,
) {
    let error = accuracy.calculation * size;
    let mut order: Vec<usize> = (0..values.len()).collect();
    order.sort_by(|i, j| values[*i].total_cmp(&values[*j]));
    // Closer values than this do not have vectors of their own.
    let clusters: Vec<&[usize]> =
        order.chunk_by(|i, j| values[*j] - values[*i] <= 100.0 * error).collect();
    for (k, cluster) in clusters.iter().enumerate() {
        if cluster.iter().any(|j| skip(values[*j])) {
            continue;
        }
        let (first, last) = (values[cluster[0]], values[cluster[cluster.len() - 1]]);
        let below = k.checked_sub(1).map(|k| first - values[clusters[k][clusters[k].len() - 1]]);
        let above = clusters.get(k + 1).map(|next| values[next[0]] - last);
        let gap = below.into_iter().chain(above).fold(f64::INFINITY, f64::min);
        let (v, e) = (ours.columns(cluster), expected.columns(cluster));
        let projected = v.times(&v.adjoint().times(&e));
        // The theorem of Davis and Kahan.
        let bound = 2.0 * error / gap + accuracy.both(cluster.len());
        assert_near(&format!("{what} for {first}"), projected.distance(&e), bound);
    }
}

/// Are these results of a failure? Then they are all NaN, like the expected ones.
fn failed(expected: &[c128], ours: &[c128]) -> bool {
    let nan = |x: &c128| x.re.is_nan();
    let failed = expected.iter().any(nan);
    assert!(!failed || ours.iter().all(nan) == expected.iter().all(nan), "not the same NaNs");
    failed
}

fn same_kind(ours: &[&NdArray], expected: &[NdArray]) -> bool {
    ours.len() == expected.len()
        && ours.iter().zip(expected).all(|(a, b)| a.shape() == b.shape() && a.dtype() == b.dtype())
}

/// Put the expected elements into the results.
fn replace(ours: &[&NdArray], expected: &[NdArray]) {
    for (a, b) in ours.iter().zip(expected) {
        a.assign(b).unwrap();
    }
}

/// Eigenvalues, and vectors if there are two arrays, of the Hermitian matrices `a`.
pub fn hermitian(a: &[Dense], ours: &[&NdArray], expected: &[NdArray], single: bool) {
    if !same_kind(ours, expected) {
        return;
    }
    let n = ours[0].shape()[ours[0].ndim() - 1];
    let accuracy = Accuracy::new(ours[0], n, single);
    let vectors_of = |arrays: Option<&NdArray>| arrays.map(matrices);
    let (v, expected_v) = (vectors_of(ours.get(1).copied()), vectors_of(expected.get(1)));
    let (w, expected_w) = (vectors(ours[0]), vectors(&expected[0]));
    for (i, a) in a.iter().enumerate() {
        if failed(&expected_w[i], &w[i]) || !a.is_finite() {
            continue;
        }
        let size = a.size();
        assert!(w[i].windows(2).all(|w| w[0].re <= w[1].re), "not in ascending order");
        for (x, y) in w[i].iter().zip(&expected_w[i]) {
            let bound = accuracy.calculation * size + accuracy.results * y.norm();
            assert_near("eigenvalue", (x - y).norm(), bound);
        }
        let (Some(v), Some(expected)) = (&v, &expected_v) else { continue };
        let v = &v[i];
        assert_orthonormal("eigenvectors", v, accuracy);
        let residual = a.times(v).distance(&v.scaled(&w[i]));
        assert_near("A V - V W", residual, accuracy.both(n) * size);
        let values: Vec<f64> = expected_w[i].iter().map(|w| w.re).collect();
        let what = "eigenvector";
        assert_same_spaces(what, &values, v, &expected[i], size, accuracy, |_| false);
    }
    replace(ours, expected);
}

/// `ours` are the values alone, or `u, s, vh`.
pub fn singular(a: &[Dense], ours: &[&NdArray], expected: &[NdArray], single: bool) {
    if !same_kind(ours, expected) {
        return;
    }
    let place = usize::from(ours.len() == 3);
    let (s, expected_s) = (vectors(ours[place]), vectors(&expected[place]));
    let Some(first) = a.first() else { return };
    let (m, n) = (first.rows, first.cols);
    let accuracy = Accuracy::new(ours[place], m.max(n), single);
    let of = |i: usize| (ours.len() == 3).then(|| (matrices(ours[i]), matrices(&expected[i])));
    let (left, right) = (of(0), of(2));
    for (i, a) in a.iter().enumerate() {
        if failed(&expected_s[i], &s[i]) || !a.is_finite() {
            continue;
        }
        let size = a.size();
        assert!(s[i].windows(2).all(|s| s[0].re >= s[1].re), "not in descending order");
        assert!(s[i].iter().all(|s| s.re >= 0.0), "a negative singular value");
        for (x, y) in s[i].iter().zip(&expected_s[i]) {
            let bound = accuracy.calculation * size + accuracy.results * y.norm();
            assert_near("singular value", (x - y).norm(), bound);
        }
        let (Some((u, expected_u)), Some((vh, expected_vh))) = (&left, &right) else { continue };
        let (u, v) = (&u[i], &vh[i].adjoint());
        assert_orthonormal("left vectors", u, accuracy);
        assert_orthonormal("right vectors", v, accuracy);
        let k: Vec<usize> = (0..m.min(n)).collect();
        let product = u.columns(&k).scaled(&s[i]).times(&v.columns(&k).adjoint());
        assert_near("A - U S V^H", product.distance(a), accuracy.both(k.len()) * size);
        for (what, ours, expected) in
            [("left vector", u, &expected_u[i]), ("right vector", v, &expected_vh[i].adjoint())]
        {
            // Vectors that complete a basis belong to zero; without them, those of zero are only
            // some of its space.
            let mut values: Vec<f64> = expected_s[i].iter().map(|s| s.re).collect();
            values.resize(ours.cols, 0.0);
            let incomplete = ours.cols < ours.rows;
            let zero = 1000.0 * accuracy.calculation * size;
            let skip = |s: f64| incomplete && s <= zero;
            assert_same_spaces(what, &values, ours, expected, size, accuracy, skip);
        }
    }
    replace(ours, expected);
}

/// How well the eigenvalues of a general matrix are determined, see the generator.
#[derive(Clone, Copy, Debug)]
pub enum Sensitivity {
    /// Condition number of the eigenvectors.
    Condition(f64),
    /// Relative error of the eigenvalues.
    Spread(f64),
}

/// For each of our eigenvalues the place of the expected one. Where the iteration can find several
/// first, rounding decides, so that only a CPU with the instructions of the one that NumPy ran on
/// has to give the same order.
fn pairing(ours: &[c128], expected: &[c128]) -> Vec<usize> {
    if cpu::current() >= Level::V3 {
        return (0..ours.len()).collect();
    }
    let mut left: Vec<usize> = (0..ours.len()).collect();
    let mut nearest = |x: &c128| {
        let distance = |i: usize| (x - expected[i]).norm();
        let places = 0..left.len();
        let best = places.min_by(|i, j| distance(left[*i]).total_cmp(&distance(left[*j])));
        left.remove(best.expect("as many expected ones"))
    };
    ours.iter().map(&mut nearest).collect()
}

/// Eigenvalues along any axis, each with an absolute error.
pub fn eigenvalues(ours: &NdArray, expected: &NdArray, axis: isize, atol: f64) {
    if !same_kind(&[ours], std::slice::from_ref(expected)) {
        return;
    }
    let along = |w: &NdArray| vectors(&moveaxis(w, axis, -1).unwrap());
    for (w, expected) in along(ours).iter().zip(&along(expected)) {
        for (x, i) in w.iter().zip(pairing(w, expected)) {
            assert_near("eigenvalue", (x - expected[i]).norm(), atol);
        }
    }
    replace(&[ours], std::slice::from_ref(expected));
}

/// Eigenvalues, and vectors if there are two arrays. Those of `real` matrices come in pairs of
/// conjugate numbers.
pub fn general(
    a: &[Dense],
    real: bool,
    ours: &[&NdArray],
    expected: &[NdArray],
    sensitivity: Option<Sensitivity>,
    single: bool,
) {
    if !same_kind(ours, expected) {
        return;
    }
    let (w, expected_w) = (vectors(ours[0]), vectors(&expected[0]));
    let v = ours.get(1).map(|v| matrices(v));
    let expected_v = expected.get(1).map(matrices);
    for (i, a) in a.iter().enumerate() {
        if a.rows == 0 || failed(&expected_w[i], &w[i]) || !a.is_finite() {
            continue;
        }
        let (n, size) = (a.rows, a.size());
        let accuracy = Accuracy::new(ours[0], n, single);
        let error = match sensitivity.expect("the generator says how exact the eigenvalues are") {
            Sensitivity::Condition(cond) => accuracy.calculation * cond,
            Sensitivity::Spread(spread) => spread,
        };
        let pairs = pairing(&w[i], &expected_w[i]);
        let expected_w: Vec<c128> = pairs.iter().map(|k| expected_w[i][*k]).collect();
        for (x, y) in w[i].iter().zip(&expected_w) {
            let bound = error * size + accuracy.results * y.norm();
            assert_near("eigenvalue", (x - y).norm(), bound);
        }
        let mut j = 0;
        while real && j < n {
            if w[i][j].im != 0.0 {
                assert!(w[i][j].im > 0.0, "the positive imaginary part comes first");
                assert_eq!(w[i][j + 1], w[i][j].conj());
                j += 1;
            }
            j += 1;
        }
        let (Some(v), Some(expected)) = (&v, &expected_v) else { continue };
        let v = &v[i];
        let residual = a.times(v).distance(&v.scaled(&w[i]));
        assert_near("A V - V W", residual, accuracy.both(n) * size);
        for j in 0..n {
            let column = v.columns(&[j]);
            assert_near("length", (column.size() - 1.0).abs(), accuracy.both(n));
            let largest = column.data.iter().map(|x| x.norm()).fold(0.0, f64::max);
            // If several have the same size, rounding decides which of them is made real.
            let mut large = column.data.iter().filter(|x| x.norm() >= largest * (1.0 - 1e-5));
            assert!(large.any(|x| x.im == 0.0), "the largest component is not real");

            let distances = expected_w.iter().enumerate().filter(|(k, _)| *k != j);
            let gap =
                distances.map(|(_, w)| (w - expected_w[j]).norm()).fold(f64::INFINITY, f64::min);
            let Sensitivity::Condition(cond) = sensitivity.unwrap() else { continue };
            let bound = 4.0 * accuracy.calculation * size * cond * cond / gap + accuracy.both(n);
            if bound < 0.1 {
                let expected = expected[i].columns(&[pairs[j]]);
                let phase = column.adjoint().times(&expected).data[0];
                let aligned = column.scaled(&[phase / phase.norm()]);
                assert_near("eigenvector", aligned.distance(&expected), bound);
            }
        }
    }
    replace(ours, expected);
}

/// Elements within an absolute error, and those that are not finite the same.
pub fn close(what: &str, ours: &NdArray, expected: &NdArray, atol: f64, rtol: f64) {
    if !same_kind(&[ours], std::slice::from_ref(expected)) {
        return;
    }
    for (x, y) in numbers(ours).iter().zip(&numbers(expected)) {
        if y.is_finite() {
            assert_near(what, (x - y).norm(), atol + rtol * y.norm());
        } else {
            assert_eq!(format!("{x:?}"), format!("{y:?}"), "{what}");
        }
    }
    replace(&[ours], std::slice::from_ref(expected));
}

/// Condition numbers of singular matrices depend on rounding: any huge number will do.
pub fn huge(ours: &NdArray, expected: &NdArray) {
    if !same_kind(&[ours], std::slice::from_ref(expected)) {
        return;
    }
    let limit = if precision(ours) > 1e-10 { 1e6 } else { 1e12 };
    let found = numbers(ours);
    let mut wanted = numbers(expected);
    for (x, y) in wanted.iter_mut().zip(&found) {
        if x.re > limit {
            assert!(y.re > limit, "{y} instead of {x}");
        } else {
            *x = *y;
        }
    }
    let wanted = NdArray::from_shape_vec(ours.shape(), wanted).unwrap().real().unwrap();
    replace(&[ours], &[wanted.astype(ours.dtype()).unwrap()]);
}

/// Frobenius norm of all numbers.
pub fn norm_of(a: &NdArray) -> f64 {
    let data = numbers(a);
    Dense { rows: 1, cols: data.len(), data }.size()
}
