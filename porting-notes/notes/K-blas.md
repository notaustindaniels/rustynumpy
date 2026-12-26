# K-blas: notes of its authors

use rustynumpy_math::blas::*;  use rustynumpy_math::parallel::*;
CONVENTIONS: element (i,j) at a + i*rsa + j*csa (strides in elements; transpose by exchanging them). Strides may be negative, and zero for read-only operands. A vector is a pointer to its FIRST element plus a stride (for negative strides this differs from Fortran). beta==0 never reads the output; alpha==0 never reads the operands. NaN/inf propagate through zeros. Unowned triangles are neither read nor written. Outputs must not overlap inputs. All routines are `unsafe fn`.
Enums: Side{Left,Right}; Uplo{Upper,Lower} (.flipped()); Diag{NonUnit,Unit}; Trans{No,Trans,ConjTrans,Conj} (.is_transposed() .is_conj() .transposed())
trait BlasScalar { type Real: RealScalar; ZERO ONE IS_COMPLEX; zero one epsilon from_real from_parts from_f64 real imag conj conj_if abs abs1 abs_sqr scale unscale safe_div(Smith) recip is_nan is_finite }
trait RealScalar: BlasScalar { EPSILON MIN_POSITIVE MAX INFINITY NAN PI DIGITS MIN_EXP MAX_EXP; from_f64_real from_usize to_f64 sqrt hypot copysign max min (as f2c macros: second argument if a comparison with NaN fails) powi powf exp ln log2 sin cos atan2 floor ceil round trunc is_infinite mul_add }
Note: call RealScalar::max/min by path on f32/f64; the inherent methods treat NaN differently.
Level 1:
 dot(n,x,incx,conj_x,y,incy)->T   dotu/dotc(n,x,incx,y,incy)->T (dotc conjugates x)
 axpy(n,alpha,x,incx,y,incy)  scal(n,alpha,x,incx)  scal_real(n,alpha:Real,x,incx)
 copy/swap(n,x,incx,y,incy)  asum(n,x,incx)->Real (|re|+|im|)  nrm2(n,x,incx)->Real (no overflow/underflow)
 iamax(n,x,incx)->usize  0-BASED, 0 for n==0;  rot(n,x,incx,y,incy,c:Real,s:Real)
 scale_matrix(m,n,beta,c,rs,cs)
Level 2:
 gemv(trans,m,n,alpha,a,rsa,csa,x,incx,beta,y,incy)   (A is m by n BEFORE op)
 gemv_conj(conj_a,m,n,alpha,a,rsa,csa,conj_x,x,incx,beta,y,incy)
 ger(m,n,alpha,x,incx,y,incy,conj_y,a,rsa,csa); geru/gerc without conj_y
 symv/hemv(uplo,n,alpha,a,rsa,csa,x,incx,beta,y,incy)
 syr2/her2(uplo,n,alpha,x,incx,y,incy,a,rsa,csa)
 trmv/trsv(uplo,trans,diag,n,a,rsa,csa,x,incx)
Level 3:
 gemm(m,n,k,alpha,a,rsa,csa,conj_a,b,rsb,csb,conj_b,beta,c,rsc,csc)  A m*k, B k*n
 syrk(uplo,trans,n,k,alpha,a,rsa,csa,beta,c,rsc,csc);  herk: alpha and beta are Real
 syr2k(uplo,trans,n,k,alpha,a,rsa,csa,b,rsb,csb,beta,c,rsc,csc);  her2k: beta is Real
   For complex types these PANIC on a meaningless trans: syrk/syr2k take No|Trans, herk/her2k take No|ConjTrans. The Hermitian ones make the diagonal real.
 symm/hemm(side,uplo,m,n,alpha,a,rsa,csa,b,rsb,csb,beta,c,rsc,csc)
 trmm/trsm(side,uplo,trans,diag,m,n,alpha,a,rsa,csa,b,rsb,csb)  in place on B; a zero diagonal gives inf/NaN
Views (Copy; bounds checked by debug_assert):
 Vector::new(ptr,len,inc) / from_slice; ptr len is_empty inc at set at_ptr sub(start,len) from(start) reversed as_column as_row fill copy_from to_vec conjugate scal scal_real axpy dotu dotc nrm2 asum iamax swap rot
   y.gemv(alpha,a,x,beta)  y.hemv(uplo,alpha,a,x,beta)  x.trmv/trsv(uplo,trans,diag,a)
 Mat::new(ptr,rows,cols,rs,cs) / col_major(ptr,rows,cols,ld) / from_slice(slice,rows,cols,ld) (panics if too short)
   ptr rows cols rs cs is_empty order at set at_ptr sub(i,j,rows,cols) from(i,j) split_rows split_cols row col diag t() fill(off,diag) copy_from scale
   h() conj() op(trans) -> Op (a Mat plus a conjugation flag), accepted by gemm and gemv
   c.gemm(alpha,a,b,beta) a.geru/gerc(alpha,x,y) a.her2(uplo,alpha,x,y) c.herk(uplo,trans,alpha,a,beta) c.her2k(uplo,trans,alpha,a,b,beta) b.trmm/trsm(side,uplo,trans,diag,alpha,a)
CPU level: blas::cpu::{Level{Base,V2,V3,V4}, detected(), current()}; hidden cpu::with_level(level, f) forces a lower level for one call (tests)
parallel:
 max_threads()  available CPUs capped by the first usable of RUSTYNUMPY_NUM_THREADS, OMP_NUM_THREADS, OPENBLAS_NUM_THREADS
 set_max_threads(n)  0 restores the default, limit 256;  in_parallel()
 for_each_range(len, min_chunk, |range| ...)  disjoint ranges covering 0..len; runs inline when nested, when the pool is busy or when one thread suffices; panics propagate
 SyncPtr::new(*mut T) / from_const(*const T) / .get()  share a raw pointer with parallel closures

Known gaps (missing):
- The 4-thread performance comparison with OpenBLAS is not reliable. The machine always had 5 to 9 competing processes on 4 cores, so real scaling still has to be measured on an idle machine (see performance).
- The aarch64 path was only run under miri. It uses portable kernels with no NEON intrinsics, its speed is unmeasured, and its floating point flag forwarding in parallel.rs is untested.
- RUSTYNUMPY_CPU=v2 is accepted but runs the same kernels as base.
- On x86-64 the portable vector kernels are no longer compiled (SSE2 intrinsics replace them); only the miri runs covered them.

Changed later:
No signatures changed. Behaviour: dot/dotu/dotc return a NaN real part when the imaginary part of a complex result is inf or NaN (as numpy.dot); herk/her2k return without touching C when beta is 1 and alpha or k is 0.

Known gaps (remaining):
- Multi-thread speed is still not measured reliably. The load average was about 10 on 4 cores, and OpenBLAS with 4 threads collapsed at medium sizes. At n=1000 with 4 threads our gemm took 0.3 to 0.7 of OpenBLAS's time, but that needs repeating on an idle machine.
- aarch64 is still unmeasured: portable kernels without NEON intrinsics, and the floating point flag forwarding in parallel.rs is untested there. I did not run anything for that target.
- trmm, trmv, trsm and trsv can differ from OpenBLAS in where inf and NaN appear. OpenBLAS multiplies by packed zeros or by a unit diagonal and so yields NaN where the port, like the reference, keeps a finite number or inf. Complex symv, hemv, ger and her2 can also differ in inf versus NaN. NumPy reaches these routines only through LAPACK. I left this as it is.
- gemm and gemv with alpha=0 leave A and B unread, as in the reference. Some OpenBLAS gemm kernels still compute 0*inf = NaN there. NumPy always passes alpha=1.
- RUSTYNUMPY_CPU=v2 runs the same kernels as base (documented). Threads start at about 2 million products, not at the 64^3 named in the package text.
- Kernels are slow in debug builds (opt-level 0). The engineer's suggestion of a profile override in the shared Cargo.toml is still open.
