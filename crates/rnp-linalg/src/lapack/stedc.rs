//! Divide and conquer for the symmetric tridiagonal eigenproblem: `xSTEDC`,
//! `xLAED0`, `xLAED1`, `xLAED2`, `xLAED3`, `xLAMRG`.
//!
//! The matrix is cut in two, which leaves a modification of rank one between the
//! halves. Once both have been solved, the eigenvalues of the whole are roots of a
//! secular equation, and the eigenvectors follow by a matrix product. Entries of
//! the modification that do not matter numerically are deflated first, which
//! often saves most of the work.

use super::Error;
use super::rotations::{lascl_slice, max_abs};
use super::secular::laed4;
use super::steqr::steqr;
use crate::blas::level1::{nrm2_v, rot_v, swap_v};
use crate::blas::level2::Op;
use crate::blas::level3::gemm_v;
use crate::blas::simd::{Kernel, Simd};
use crate::scalar::{Real, lit, sign};
use crate::view::{Mat, Vct};
use rnp_math::Float;

/// Largest problem that is not divided (`ILAENV` with `ISPEC = 9`).
pub(crate) const SMLSIZ: usize = 25;

/// Computes all eigenvalues, in ascending order, and eigenvectors of the symmetric
/// tridiagonal matrix with diagonal `d` and off-diagonal `e` (`xSTEDC` with
/// `COMPZ = 'I'`). `e` is destroyed.
pub(crate) fn stedc<R: Real>(d: &mut [R], e: &mut [R], z: Mat<'_, R>) -> Result<(), Error> {
    let n = d.len();
    assert!(z.rows() == n && z.cols() == n && e.len() + 1 >= n);
    z.fill(R::ZERO, R::ONE);
    if n <= 1 {
        return Ok(());
    }
    if n <= SMLSIZ {
        return steqr(d, e, z);
    }
    if max_abs([&*d, &e[..n - 1]]) == R::ZERO {
        return Ok(());
    }
    let mut start = 0;
    while start < n {
        // Find the end of the next block that does not decouple.
        let mut finish = start;
        while finish < n - 1 {
            let tiny = R::EPS * Float::abs(d[finish]).sqrt() * Float::abs(d[finish + 1]).sqrt();
            if Float::abs(e[finish]) > tiny {
                finish += 1;
            } else {
                break;
            }
        }
        let m = finish - start + 1;
        if m > 1 {
            let block = z.sub(start, start, m, m);
            let (d, e) = (&mut d[start..=finish], &mut e[start..finish]);
            if m > SMLSIZ {
                let norm = max_abs([&*d, &*e]);
                lascl_slice(norm, R::ONE, d);
                lascl_slice(norm, R::ONE, e);
                if let Err(Error::NoConvergence(info)) = laed0(d, e, block) {
                    let info = (info / (m + 1) + start) * (n + 1) + info % (m + 1) + start;
                    return Err(Error::NoConvergence(info));
                }
                lascl_slice(R::ONE, norm, d);
            } else if steqr(d, e, block).is_err() {
                return Err(Error::NoConvergence((start + 1) * (n + 1) + finish + 1));
            }
        }
        start = finish + 1;
    }
    // Selection sort, to minimise swaps.
    for i in 0..n - 1 {
        let (mut k, mut p) = (i, d[i]);
        for (j, &x) in d.iter().enumerate().skip(i + 1) {
            if x < p {
                (k, p) = (j, x);
            }
        }
        if k != i {
            d.swap(i, k);
            swap_v(z.col(i), z.col(k));
        }
    }
    Ok(())
}

/// Buffers shared by all merge steps.
struct Workspace<R> {
    z: Vec<R>,
    dlambda: Vec<R>,
    w: Vec<R>,
    /// Matrices: the eigenvectors of the halves without deflated ones, and the
    /// factor they are multiplied by.
    q2: Vec<R>,
    indx: Vec<usize>,
    indxc: Vec<usize>,
    indxp: Vec<usize>,
    coltyp: Vec<u8>,
}

/// Solves an unreduced block with largest element 1 (`xLAED0`); `q` must be the
/// identity.
fn laed0<R: Real>(d: &mut [R], e: &mut [R], q: Mat<'_, R>) -> Result<(), Error> {
    let n = d.len();
    // Halve until all parts are small. `ends` lists where they end.
    let mut ends = vec![n];
    while ends[ends.len() - 1] > SMLSIZ {
        ends = ends
            .iter()
            .flat_map(|&size| [size / 2, size.div_ceil(2)])
            .collect();
    }
    for i in 1..ends.len() {
        ends[i] += ends[i - 1];
    }
    // Cut the matrix: each boundary becomes a modification of rank one.
    for &cut in &ends[..ends.len() - 1] {
        let rho = Float::abs(e[cut - 1]);
        d[cut - 1] -= rho;
        d[cut] -= rho;
    }
    let failed =
        |start: usize, size: usize| Error::NoConvergence((start + 1) * (n + 1) + start + size);
    // For each part, the permutation that sorts its eigenvalues.
    let mut indxq = vec![0; n];
    let mut start = 0;
    for &end in &ends {
        let size = end - start;
        let part = q.sub(start, start, size, size);
        steqr(&mut d[start..end], &mut e[start..end - 1], part).map_err(|_| failed(start, size))?;
        for (k, index) in indxq[start..end].iter_mut().enumerate() {
            *index = k;
        }
        start = end;
    }
    let mut ws = Workspace {
        z: vec![R::ZERO; n],
        dlambda: vec![R::ZERO; n],
        w: vec![R::ZERO; n],
        q2: vec![R::ZERO; n * n + n],
        indx: vec![0; n],
        indxc: vec![0; n],
        indxp: vec![0; n],
        coltyp: vec![0; n],
    };
    while ends.len() > 1 {
        let mut start = 0;
        for &[middle, end] in ends.as_chunks::<2>().0 {
            let size = end - start;
            let cut = middle - start;
            let part = q.sub(start, start, size, size);
            let range = start..end;
            let rho = e[start + cut - 1];
            laed1(
                &mut d[range.clone()],
                part,
                &mut indxq[range],
                rho,
                cut,
                &mut ws,
            )
            .map_err(|_| failed(start, size))?;
            start = end;
        }
        ends = ends
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&[_, end]| end)
            .collect();
    }
    // Bring everything into ascending order.
    let sorted = Mat::packed(&mut ws.q2[..n * n], n, n);
    for (i, &j) in indxq.iter().enumerate() {
        ws.w[i] = d[j];
        sorted.col(i).copy_from(q.col(j));
    }
    d.copy_from_slice(&ws.w);
    q.copy_from(sorted);
    Ok(())
}

/// Merges the eigensystems of two halves (`xLAED1`): the first `n1` columns of `q`
/// belong to the first `n1` rows, the others to the remaining rows. `indxq` sorts
/// the eigenvalues of each half on entry and those of the whole on return.
fn laed1<R: Real>(
    d: &mut [R],
    q: Mat<'_, R>,
    indxq: &mut [usize],
    rho: R,
    n1: usize,
    ws: &mut Workspace<R>,
) -> Result<(), Error> {
    let n = d.len();
    let n2 = n - n1;
    let z = &mut ws.z[..n];
    for j in 0..n1 {
        z[j] = q.at(n1 - 1, j);
    }
    for j in n1..n {
        z[j] = q.at(n1, j);
    }
    let z = Vct::new(z);

    // Deflation (xLAED2). First sort the eigenvalues of both halves.
    let dlambda = &mut ws.dlambda[..n];
    let w = &mut ws.w[..n];
    let (indx, indxc) = (&mut ws.indx[..n], &mut ws.indxc[..n]);
    let (indxp, coltyp) = (&mut ws.indxp[..n], &mut ws.coltyp[..n]);
    let zscale = R::ONE / R::TWO.sqrt();
    for j in 0..n {
        let x = if j >= n1 && rho < R::ZERO {
            -z.at(j)
        } else {
            z.at(j)
        };
        z.set(j, x * zscale);
    }
    let rho = Float::abs(R::TWO * rho);
    for index in &mut indxq[n1..] {
        *index += n1;
    }
    for (x, &j) in dlambda.iter_mut().zip(&*indxq) {
        *x = d[j];
    }
    lamrg(n1, dlambda, false, indxc);
    for (x, &j) in indx.iter_mut().zip(&*indxc) {
        *x = indxq[j];
    }
    let zmax = Float::abs(z.at(crate::blas::level1::iamax_v(z)));
    let dmax = Float::abs(d[crate::blas::level1::iamax_v(Vct::new(d))]);
    let tol = lit::<R>(64.0) * R::EPS * Float::max(dmax, zmax);
    if rho * zmax <= tol {
        // The halves are decoupled; only sort.
        let sorted = Mat::packed(&mut ws.q2[..n * n], n, n);
        for (i, &j) in indx.iter().enumerate() {
            sorted.col(i).copy_from(q.col(j));
            dlambda[i] = d[j];
        }
        q.copy_from(sorted);
        d.copy_from_slice(dlambda);
        for (i, index) in indxq.iter_mut().enumerate() {
            *index = i;
        }
        return Ok(());
    }

    // Column types: 0 has zeros in the lower half, 2 in the upper half, 1 is
    // dense, 3 has been deflated.
    coltyp[..n1].fill(0);
    coltyp[n1..].fill(2);
    let mut k = 0;
    // Deflated columns are collected at the end, by descending eigenvalue.
    let mut k2 = n;
    let mut pending: Option<usize> = None;
    for &nj in indx.iter() {
        if rho * Float::abs(z.at(nj)) <= tol {
            k2 -= 1;
            coltyp[nj] = 3;
            indxp[k2] = nj;
            continue;
        }
        let Some(pj) = pending.replace(nj) else {
            continue;
        };
        // Two close eigenvalues: a rotation can make one component of z vanish.
        let (s, c) = (z.at(pj), z.at(nj));
        let tau = super::householder::lapy2(c, s);
        let t = d[nj] - d[pj];
        let (c, s) = (c / tau, -s / tau);
        if Float::abs(t * c * s) <= tol {
            z.set(nj, tau);
            z.set(pj, R::ZERO);
            if coltyp[nj] != coltyp[pj] {
                coltyp[nj] = 1;
            }
            coltyp[pj] = 3;
            rot_v(q.col(pj), q.col(nj), c, s);
            let t = d[pj] * (c * c) + d[nj] * (s * s);
            d[nj] = d[pj] * (s * s) + d[nj] * (c * c);
            d[pj] = t;
            k2 -= 1;
            let mut at = k2;
            while at + 1 < n && d[pj] < d[indxp[at + 1]] {
                indxp[at] = indxp[at + 1];
                at += 1;
            }
            indxp[at] = pj;
        } else {
            dlambda[k] = d[pj];
            w[k] = z.at(pj);
            indxp[k] = pj;
            k += 1;
        }
    }
    let Some(pj) = pending else {
        return Err(Error::NoConvergence(1));
    };
    dlambda[k] = d[pj];
    w[k] = z.at(pj);
    indxp[k] = pj;

    // Group the columns by type.
    let mut count = [0; 4];
    for &t in coltyp.iter() {
        count[t as usize] += 1;
    }
    let mut at = [
        0,
        count[0],
        count[0] + count[1],
        count[0] + count[1] + count[2],
    ];
    let k = n - count[3];
    for (j, &js) in indxp.iter().enumerate() {
        let slot = &mut at[coltyp[js] as usize];
        indx[*slot] = js;
        indxc[*slot] = j;
        *slot += 1;
    }
    let (n12, n23) = (count[0] + count[1], count[1] + count[2]);
    let (upper_part, rest) = ws.q2.split_at_mut(n12 * n1);
    let (lower_part, rest) = rest.split_at_mut(n23 * n2);
    let upper_part = Mat::packed(upper_part, n1, n12);
    let lower_part = Mat::packed(lower_part, n2, n23);
    for (i, &js) in indx[..n12].iter().enumerate() {
        upper_part.col(i).copy_from(q.col_at(0, js, n1));
    }
    for (i, &js) in indx[count[0]..k].iter().enumerate() {
        lower_part.col(i).copy_from(q.col_at(n1, js, n2));
    }
    let deflated = Mat::packed(&mut rest[..n * count[3]], n, count[3]);
    for (i, &js) in indx[k..].iter().enumerate() {
        deflated.col(i).copy_from(q.col(js));
        z.set(k + i, d[js]);
    }
    q.sub(0, k, n, n - k).copy_from(deflated);
    for i in k..n {
        d[i] = z.at(i);
    }

    // Eigenvalues and eigenvectors of the modified diagonal matrix (xLAED3).
    let (dlambda, w) = (&dlambda[..k], &mut w[..k]);
    let delta = q.sub(0, 0, k, k);
    for j in 0..k {
        // SAFETY: nothing else refers to `q` during the call, here and below.
        let distances = unsafe { column(delta, j) };
        d[j] = laed4(j, dlambda, w, distances, rho).ok_or(Error::NoConvergence(1))?;
    }
    let s = &mut rest[..n];
    if k == 2 {
        for j in 0..2 {
            let x = [delta.at(0, j), delta.at(1, j)];
            delta.set(0, j, x[indxc[0]]);
            delta.set(1, j, x[indxc[1]]);
        }
    } else if k > 2 {
        // Recompute z so that the computed eigenvalues are exact for it; then the
        // eigenvectors come out orthogonal (Gu and Eisenstat).
        s[..k].copy_from_slice(w);
        for j in 0..k {
            w[j] = delta.at(j, j);
        }
        for j in 0..k {
            multiply_ratios(w, unsafe { column(delta, j) }, dlambda, j);
        }
        for (x, &old) in w.iter_mut().zip(&*s) {
            *x = sign(Float::max(-*x, R::ZERO).sqrt(), old);
        }
        for j in 0..k {
            let vector = unsafe { column(delta, j) };
            divide(w, vector, &mut s[..k]);
            let norm = nrm2_v(Vct::new(&mut s[..k]));
            for (x, &i) in vector.iter_mut().zip(&indxc[..k]) {
                *x = s[i] / norm;
            }
        }
    }
    // Update the eigenvectors.
    let (zero, one) = (R::ZERO, R::ONE);
    let factor = Mat::packed(&mut rest[..n23 * k], n23, k);
    factor.copy_from(delta.sub(count[0], 0, n23, k));
    gemm_v(
        Op::N,
        Op::N,
        one,
        lower_part,
        factor,
        zero,
        q.sub(n1, 0, n2, k),
    );
    let factor = Mat::packed(&mut rest[..n12 * k], n12, k);
    factor.copy_from(delta.sub(0, 0, n12, k));
    gemm_v(
        Op::N,
        Op::N,
        one,
        upper_part,
        factor,
        zero,
        q.sub(0, 0, n1, k),
    );
    lamrg(k, d, true, indxq);
    Ok(())
}

/// Column `j` as a slice.
///
/// # Safety
/// While the slice is in use, its elements must not be accessed in other ways.
pub(crate) unsafe fn column<'a, R: Real>(a: Mat<'a, R>, j: usize) -> &'a mut [R] {
    let c = a.col(j);
    // SAFETY: the view vouches for the elements, which are contiguous.
    unsafe { core::slice::from_raw_parts_mut(c.as_ptr(), c.len()) }
}

/// Merges two sorted runs `a[..n1]` and `a[n1..]` into a permutation that sorts
/// `a` in ascending order (`xLAMRG`). The first run is ascending, the second one
/// descending if `descending` is set.
pub(crate) fn lamrg<R: Real>(n1: usize, a: &[R], descending: bool, index: &mut [usize]) {
    let n = a.len();
    let second = |j: usize| if descending { n - 1 - j } else { n1 + j };
    let (mut i, mut j) = (0, 0);
    for out in index[..n].iter_mut() {
        let from_first = j == n - n1 || (i < n1 && a[i] <= a[second(j)]);
        *out = if from_first { i } else { second(j) };
        if from_first {
            i += 1;
        } else {
            j += 1;
        }
    }
}

/// `w[i] *= q[i] / (d[i] - d[j])` for all `i != j`.
fn multiply_ratios<R: Real>(w: &mut [R], q: &[R], d: &[R], j: usize) {
    struct Ratios<'a, R> {
        w: &'a mut [R],
        q: &'a [R],
        d: &'a [R],
        pole: R,
    }
    impl<R: Real> Kernel<R> for Ratios<'_, R> {
        type Out = ();

        #[inline(always)]
        unsafe fn run<S: Simd<E = R>>(self) {
            let n = self.w.len();
            let mut i = 0;
            // SAFETY: all slices have the same length.
            unsafe {
                let pole = S::splat(self.pole);
                while n - i >= S::N {
                    let p = self.w.as_mut_ptr().add(i);
                    let gap = S::sub(S::load(self.d.as_ptr().add(i)), pole);
                    let ratio = S::div(S::load(self.q.as_ptr().add(i)), gap);
                    S::store(p, S::mul(S::load(p), ratio));
                    i += S::N;
                }
            }
            while i < n {
                self.w[i] *= self.q[i] / (self.d[i] - self.pole);
                i += 1;
            }
        }
    }
    let n = w.len();
    assert!(q.len() == n && d.len() == n);
    let pole = d[j];
    for r in [0..j, j + 1..n] {
        // SAFETY: the lengths match.
        unsafe {
            R::dispatch(Ratios {
                w: &mut w[r.clone()],
                q: &q[r.clone()],
                d: &d[r],
                pole,
            })
        };
    }
}

/// `out[i] = a[i] / b[i]`.
pub(crate) fn divide<R: Real>(a: &[R], b: &[R], out: &mut [R]) {
    struct Divide<'a, R> {
        a: &'a [R],
        b: &'a [R],
        out: &'a mut [R],
    }
    impl<R: Real> Kernel<R> for Divide<'_, R> {
        type Out = ();

        #[inline(always)]
        unsafe fn run<S: Simd<E = R>>(self) {
            let n = self.out.len();
            let mut i = 0;
            // SAFETY: all slices have the same length.
            unsafe {
                while n - i >= S::N {
                    let x = S::load(self.a.as_ptr().add(i));
                    let y = S::load(self.b.as_ptr().add(i));
                    S::store(self.out.as_mut_ptr().add(i), S::div(x, y));
                    i += S::N;
                }
            }
            while i < n {
                self.out[i] = self.a[i] / self.b[i];
                i += 1;
            }
        }
    }
    assert!(a.len() == out.len() && b.len() == out.len());
    // SAFETY: the lengths match.
    unsafe { R::dispatch(Divide { a, b, out }) }
}
