# W-npy: notes of its authors

All in rustynumpy_core::io::npy.
SAVE: save(path,&a); save_with(path,&a,&SaveOpts{allow_pickle:true,pickle}); save_to(impl Write,&a,&SaveOpts). The path gets `.npy` if it lacks it.
LOAD: load(path)->NdArray (error for .npz); load_npz(path)->NpzFile<'static>; load_with(path,&LoadOpts)->Loaded; load_from(impl Read+Seek,&LoadOpts)->Loaded<'a>; unsafe load_mmap(path,MemmapMode,&LoadOpts)->Loaded.
enum Loaded{Array(NdArray),Object(ObjectRef),Npz(NpzFile),Memmap(Memmap)} (non_exhaustive).
LoadOpts{allow_pickle:false,pickle:Option<Arc<dyn PickleHooks>>,fix_imports:true,encoding:PickleEncoding(Ascii|Latin1|Bytes, FromStr),max_header_size:10000,is_file:false}. Set is_file=true with load_from when the stream is a real OS file (np.load(open(..))): only the truncation message changes.
All option structs need `..Default::default()`.
trait PickleHooks: Debug { dumps(&self,&NdArray)->Result<Vec<u8>>; loads(&self,&mut dyn Read,&PickleArgs{encoding,fix_imports})->Result<Unpickled{Array|Object}>; error_repr(&self,&Error)->String (override for the exact repr of a Python exception) }. Without hooks, object data with allow_pickle=true is NotImplemented.
NPZ: NpzFile::open(path,&LoadOpts), NpzFile::new(stream,&LoadOpts); files(), keys(), len(), is_empty(), contains(k), getitem(k)->NpzItem{Array|Object|Bytes}, array(k)->NdArray, get(k)->Option, items(), values(), f(name) (AttributeError), close(&self), Debug/Display = repr. Keys work with or without `.npy`. Not Send/Sync (RefCell/Rc).
savez(path,args:&[&NdArray],kwds:&[(&str,&NdArray)]); savez_with(..,&SavezOpts{allow_pickle,pickle,compress}); savez_compressed; savez_compressed_with; savez_to(impl Write,..) for streams that cannot seek (data descriptors); savez_seek_to(impl Write+Seek,..). opts.compress counts only for the two stream functions.
FORMAT: MAGIC_PREFIX, MAGIC_LEN, ARRAY_ALIGN, BUFFER_SIZE, GROWTH_AXIS_MAX_DIGITS, EXPECTED_KEYS, MAX_HEADER_SIZE; type Version=(u8,u8); magic(major:i64,minor:i64); read_magic(&mut r); isfileobj(&dyn Any)
 header_data_from_array_1_0(&a)->HeaderData{descr:Descr,fortran_order,shape:Dims}
 write_array_header_1_0/2_0(&mut w,&HeaderData); read_array_header_1_0/2_0(&mut r,max_header_size)->ArrayHeader{shape:Vec<PyInt>,fortran_order,dtype}; read_array_header(&mut r,version,max)
 write_array(&mut w,&a); write_array_with(..,&WriteArrayOpts{version,allow_pickle,pickle})
 read_array(&mut r)->NdArray; read_array_with(..,&ReadArrayOpts{allow_pickle,pickle,encoding,fix_imports,max_header_size,is_file})->Unpickled
 dtype_to_descr(&DType)->Descr; descr_to_dtype(&Literal)->DType; drop_metadata(&DType)->DType; enum Literal = value of a Python literal.
MEMMAP (all unsafe fn: the file must not change or shrink except through maps): memmap(path) = u1, r+; memmap_with(path,&MemmapOpts{dtype,mode,offset:u64,shape:Option<Dims>,order}); memmap_file(&File,&MemmapOpts); open_memmap(path,mode); open_memmap_with(path,mode,&OpenMemmapOpts{dtype,shape,fortran_order,version,max_header_size}).
 enum MemmapMode{R,C,RPlus,WPlus}, FromStr takes "r","c","r+","w+" and "readonly","copyonwrite","readwrite","write", with NumPy's error text.
 Memmap: Deref<Target=NdArray>, array(), into_array(), offset(), mode(), filename(), flush(). Views and clones keep the map alive.
DATASOURCE: DataSource::new(Option<&str>) (None = temporary directory), destpath(), abspath(p), exists(p), open(p,mode)->DataFile; Repository has the same methods plus listdir(). DataFile: Read+Write (bytes), path(), read_text(encoding,newline), close().
WARNINGS go through crate::warnings. OS errors are Os/FileNotFound with Python's "[Errno n] text: 'path'".
FOR THE PYTHON LAYER: negative memmap offsets (NumPy: OverflowError "memory mapped offset must be positive") and negative shape entries (offset 0: OverflowError "memory mapped length must be positive") cannot be expressed here, so check them before the call. NumPy's open_memmap passes long mode names to open(), so of those only "readonly" works there. The memmap subclass behaviour (__array_finalize__, __array_wrap__, __getitem__) belongs in Python.

Known gaps (missing):
- memmap of dtypes with Python objects (dtype 'O', or structured with 'O') is a ValueError "Array can't be memory-mapped: Python objects in dtype."; NumPy interprets the bytes of the file as object addresses, which is memory-unsafe. Please add a line to section 11 of docs/ARCHITECTURE.md.
- np.load(path, mmap_mode='w+') gives the same TypeError as NumPy, but the file stays as it was; NumPy has already emptied it by then. Suggest a line in section 11 too.
- ZIP members with broken deflate data give kind BadZipFile with a text beginning "Error -3 while decompressing data", where Python raises zlib.error, which has no kind in core.
- Members written by savez_compressed hold the same contents, but their compressed bytes differ from NumPy's, because flate2's Rust backend is not zlib.
- DataSource: .bz2, .xz, .lzma and downloads of URLs are NotImplementedError, as the package asks. DataFile::read_text knows only UTF-8, ASCII and Latin-1; other encodings are a LookupError.
- Field titles that are not strings, and names with lone surrogates, are NotImplementedError in descr_to_dtype.
- Header texts that are valid Python expressions with syntax no literal has (e.g. a*b, f(x)) are rejected with a ValueError as in NumPy, but the message can differ. Headers with several thousand signs in a row are a ValueError, where Python raises MemoryError or RecursionError.
- Memory maps on Windows and other non-unix systems: r and c work on a copy of the file, r+ and w+ are NotImplemented. This code was not compiled or tested here.

Changed later:
New `ErrorKind::Zlib` (Python name `error`, from `zlib`). New method `ArrayHeader::shape_literal()`; `ArrayHeader` has a private field now, so it cannot be built outside of the crate. No other public signature changed.

Known gaps (remaining):
- Lines wanted in section 11 of docs/ARCHITECTURE.md (not added by me): (1) memory maps of dtypes with objects are a ValueError, where NumPy takes the bytes of the file for addresses; (2) `np.load(path, mmap_mode='w+')` and `open_memmap(path, 'w+', shape=None)` fail without emptying the file, NumPy empties it first
- `.bz2`, `.xz`, `.lzma` files and downloads of URLs in DataSource are NotImplementedError; text only in UTF-8, ASCII and Latin-1
- Field titles that are no strings, and names with single surrogates, are NotImplementedError when a file is read
- Maps on systems other than unix were not tested: r and c work on a copy, r+ and w+ are NotImplementedError
- Compressed npz members have other bytes than those of zlib (both sides read each other's files); the text after 'Error -3 while decompressing data' differs
- Headers that are broken or no literals: how often invalid escapes and numbers like `1if` warn, some messages about f-strings, and messages for valid Python that is no literal can differ (the kind of error is right). Several thousand signs in a row are a ValueError instead of MemoryError/RecursionError
- Odd descriptions, all rare: a dtype dictionary with the key -1 (`_usefields`) is an error; a nameless field of type `('<i4', '')` is a field here, padding in NumPy; an integer as the size of an empty subarray is an error on purpose
- `np.memmap` of an empty file with mode r+, no shape and an offset equal to the item size: ValueError 'negative dimensions are not allowed' here, an empty array by accident in NumPy
- Miri: `views`, `growth_axis` and `one_after_the_other` pass. `damaged_files` did not finish within its time limit, `larger_than_the_buffer` gave no result, and `paths` stops at an assertion about the text of an OS error, which I take for a difference of Miri's own error texts but did not confirm. The mmap code cannot run under Miri and was only read and tested natively
