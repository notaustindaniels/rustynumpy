# K-string: notes of its authors

use rustynumpy_core::strings::{buffer::*, search, unicode};

ENCODINGS: `Ascii` (S, u8 units), `Utf32` (U, native-endian unaligned `search::Ucs4` units), `Utf8` (StringDType, bytes). Everything is generic over `E: Encoding`; `E::FIXED` = NUL-padded fixed width.
CONVENTIONS: positions, start/end, width and str_len count characters. Sizes (`*_size`, return values of writers) count UNITS: bytes for Ascii/Utf8, 4-byte units for Utf32. Fixed-width inputs ignore trailing NULs.

Buffer<'a,E> (Copy): `Buffer::new(&[u8])`; `unsafe Buffer::from_raw(ptr: *const u8, nbytes)` (unaligned ok, null ok if nbytes==0).
  width(), trimmed(), num_codepoints() (= str_len), first()->Option<u32>, num_bytes_next_character(), advance(n), find_unit(ch)->Option<usize>, chars(), to_code_points()->Vec<u32>
  is_alpha is_decimal is_digit is_space is_alnum is_numeric is_lower is_upper is_title ()->bool
  compare(&other, rstrip: bool)->Ordering, equal(&other, rstrip)->bool  (S/U semantics: trailing NULs ignored. StringDType compares plain bytes, so do not use these for it.)
BufferMut<'a,E>: `new(&mut [u8])`, `unsafe from_raw(*mut u8, nbytes)`, width(). Passed by value.
WRITERS return Result<usize> = units written; fixed-width destinations are zero-filled behind the text, Utf8 ones are not. A destination that is too small gives ValueError "output string is too small for the result", never an out-of-bounds write. It may overlap the input only as described at Buffer::from_raw (in-place strip is fine).

find/rfind/count(text, needle, start: i64, end: i64)->i64 (-1 = not found); pass 0, i64::MAX for defaults
index/rindex -> Result<i64> (ValueError "substring not found"); startswith/endswith(text, tail, start, end)->bool; tailmatch(.., StartPosition::{Front,Back})
adjust_offsets(start,end,len)->(i64,i64); adjust_slice_indices(len,start,stop,step)->(start,stop,count)
concat(a,b,out), concat_size->Option<usize>
multiply(text, reps, out): fixed-width truncates to the destination; OverflowError messages as NumPy. multiply_size->Option
lrstrip_whitespace(text, StripType::{Left,Right,Both}, out); lrstrip_chars(text, chars, kind, out): result <= text.width()
replace: n = replace_count(text, old, limit) (limit<0 = all) -> replace_size(text,old,new,n)->Option -> replace(text,old,new,n,out). replace itself treats count<=0 as "none".
expandtabs_length(text, tabsize)->Result<i64>: NumPy's `_expandtabs_length` (dtype size; for Utf32 larger than needed; OverflowError "new string is too long"); expandtabs(text, tabsize, out)
pad(text, width, fill: u32, Justify::{Center,Left,Right}, out), pad_size(text,width,fill)->Option; zfill(text,width,out) (size = pad_size with '0'); ascii_fill_char(fill)->Result<u32> for S buffer with U fill
partition(text, sep, position, StartPosition, [out;3])->Result<[usize;3]>, partition_sizes(..)->Result<[usize;3]>; position = find (Front) or rfind (Back) over the whole text; works for Utf8 too; ValueError "empty separator"
slice(text,start,stop,step,out), slice_size->Result<usize>; omitted bounds = i64::MIN/MAX as np.strings.slice; ValueError for step 0
`*_size` returning None = does not fit in isize: raise the error of the ufunc at hand ("Overflow encountered in _center", MemoryError in replace, ...).
utf8:: num_bytes_for_utf8_character(lead), utf8_char_len(&[u8]) (bounded), utf8_char_to_ucs4(&[u8])->(u32,usize), ucs4_code_to_utf8_char(u32,&mut [u8;4])->usize, num_utf8_bytes_for_codepoint(u32)->Option<usize> (None: surrogate/invalid), utf8_size(&[U: Unit])->Option<(chars,bytes)>, utf8_buffer_size(&[u8])->Option<usize> (None: invalid), num_codepoints_for_utf8_bytes(&[u8])->Result<usize,usize>, find_previous_utf8_character(s,at,n), find_start_end_locs, utf8_character_index

search:: trait Unit (u8, u32, Ucs4); find(s,p)/rfind(s,p)->Option<usize>, count(s,p,max)->usize, find_char/rfind_char/count_char, fastsearch(s,p,max_count,Mode::{Count,Search,RSearch})->isize (C convention, -1), TwoWay::new(p).find/count. Empty needles are "not found" here; buffer:: handles them like Python.

unicode:: is_alpha is_alnum is_digit is_decimal is_numeric is_space is_lower is_upper is_title (u32)->bool (is_title = titlecase digraphs only)
  to_upper to_lower to_title to_casefold (u32)->SmallVec<[u32;3]>; upper lower swapcase capitalize title casefold (&[u32])->Vec<u32>, istitle(&[u32])
  bytes_upper bytes_lower bytes_swapcase bytes_capitalize bytes_title (&[u8])->Vec<u8>, bytes_istitle
  Values > U+10FFFF map to themselves; NumPy's _vec_string cannot build a str from them, so that check belongs to the caller, as does truncating the result to the array's item size.

Known gaps (missing):
- Differs on purpose: where NumPy's private ufuncs write past the end of a destination that is too small (_center, _replace, _expandtabs with a short out=), these kernels return ValueError "output string is too small for the result".
- Differs on purpose: a separator position beyond the text given to partition is a ValueError instead of an out-of-bounds read.

Changed later:
`strings::buffer::Encoding` is now sealed: it can be used as a bound but no longer implemented outside the module. No signatures changed. `slice` and `slice_size` give different results for invalid UTF-8 only.

Known gaps (remaining):
- LICENSES/THIRD-PARTY.md still has no rows for CPython's fastsearch.h (search.rs, via NumPy) or the Unicode Character Database (unicode_tables.rs). I left it alone because this package does not own the file; its owner needs to add them.
- rfind has a quadratic worst case (needle length times text length), exactly like NumPy's default_rfind. Example: a 1200-unit near-miss needle in a 2M-unit text took about 0.3-0.6 s. Kept on purpose; the linear guarantee is for forward searches only.
- For invalid UTF-8, the class predicates (is_alpha etc.) look at the whole text while NumPy stops at the first invalid byte. I found no way for StringDType to hold such text, so I did not change it.
- Deliberate differences reported by the engineer remain: a destination that is too small, or a separator position out of range in partition, gives a ValueError where NumPy accesses memory out of bounds.
- A few kernels were slower than NumPy on short strings in a noisy, shared-machine benchmark: startswith (S about 8 vs 3 ns, U about 14 vs 7 ns, T about 87 vs 61 ns per element) and single-character find on S (about 15-21 vs 8-10 ns). The package text names no numeric targets, so I did not tune these.
