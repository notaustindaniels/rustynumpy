# S-core: memory safety of the core crate, part 1: arrays, storage, views, iterators, indexing

Read SOUND.md. Area: `crates/core/src/{array,storage*,strided*,index,manip,create,operand*,element*,nditer,iter*,raw,io}` (whatever of these exists).
Questions to ask, among others: which safe functions hand out `&[T]`/`&mut [T]`/iterators into memory that another handle, another view, a user's callback (object `__eq__`, a closure given to `map_inplace`, a user dtype) can write or free meanwhile? What happens if a handle is resized, its shape, strides or
dtype replaced while a view, an iterator, a buffer export or a loop exists? Are `from_raw`-like constructors `unsafe`, and do they check negative strides, overflow of `shape * strides`, zero-size arrays with odd pointers? Can a dtype with offsets, titles, overlapping fields, subarrays or objects at unaligned places
lead a loop out of an element? Memory maps: the file shrinks, two maps of one file, read-only maps. `npy` files with hostile headers. Uninitialised memory from `empty` and from errors in the middle of a fill. Sizes near `isize::MAX`. `MapIter` when objects run code that changes the index array.
