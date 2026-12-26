# Soundness review: rules for the packages S-*

The port has about 100,000 lines and 1,900 uses of `unsafe`. Every package was reviewed for right results; these packages look only at **memory safety**. You did not write this code. Assume it contains undefined behaviour, and prove it.
Order of work: (1) read the area and list what each `unsafe` block, `unsafe fn` and `unsafe impl` relies on; (2) for each condition find out who guarantees it, and try to break that with the public API (safe Rust, or Python code); (3) write the attack as a test that
fails (Miri, AddressSanitizer, a crash, or a wrong value that shows the access); (4) fix the cause at the right place, not at the caller you found; (5) run the tests of the area.
What counts: use after free, reads or writes out of bounds, data races, references to memory that others write (`&[T]` or `&mut [T]` made from shared array memory), uninitialised values of types that must be valid (`bool`, enums, references) or that are read as numbers,
misaligned access, wrong `Send`/`Sync`, integer overflow in sizes and offsets that decides about an access, unwinding across `extern "C"`, double drop and leaks of references, invalid pointers from offset arithmetic (`offset` outside an allocation: `wrapping_*` is fine).
What does not count: results that differ from NumPy, style, speed (but do not make hot loops slower: measure if you add a check to one).
Where NumPy itself has undefined behaviour for the same input, the port has to be safe: raise the error NumPy's authors would raise, and add a line to section 11 of docs/ARCHITECTURE.md.
A comment `// SAFETY:` that is wrong or says nothing is a defect: correct it.

Tools
* Miri: `$S/bin/cargo +nightly miri test -p CRATE --target-dir target/miri --test NAME -- FILTER`, small inputs; also with `MIRIFLAGS="-Zmiri-tree-borrows"` where Stacked Borrows is too strict, and `-Zmiri-symbolic-alignment-check`.
* AddressSanitizer for the Python extension: see S-asan.md; when that package is done, `$S/bin/accept --asan PATH...` exists.
* Debug build of the extension (overflow checks and debug assertions): `$S/bin/accept --debug PATH...`.
Report: every defect with its attack, what was changed, what you looked at without finding anything, and what is left.
