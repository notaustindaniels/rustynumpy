//! `np.loadtxt`'s parser (`textreading/readtext.c`, `stream_pyobject.c`): what
//! `rnp_text::textread` needs to work with Python objects.

use crate::array::coercion::pack;
use crate::array::ctors::{Layout, Options, allocate};
use crate::array::storage::resize;
use crate::prelude::*;
use crate::support::convert::{bool_arg, int_arg, short_repr, string_from_ucs4, text_len};
use crate::support::to_pyerr;
use pyo3::exceptions::{PyIndexError, PyOverflowError, PyTypeError};
use pyo3::types::PyIterator;
use pyo3::types::string::PyStringData;
use rustynumpy_core::text::textread::{
    self, BufferState, Chunk, Converters, ElementKind, FieldType, ParserConfig, READ_CHUNK_SIZE,
    ReadError, RowOptions, RowStorage, Stream, control_character, control_character_error,
    converter_column, field_types, invalid_converter, invalid_converter_key, invalid_converters,
    read_rows,
};
use std::ffi::CString;

fn raise(error: rustynumpy_core::text::Error) -> PyErr {
    to_pyerr(error.into())
}

/// Gives the text that an object with a method `read` or an iterator over lines returns.
struct PyStream<'py> {
    source: Source<'py>,
    encoding: Option<CString>,
    text: Bound<'py, PyString>,
}

enum Source<'py> {
    File { read: Obj<'py>, size: Obj<'py> },
    Lines(Bound<'py, PyIterator>),
}

impl<'py> PyStream<'py> {
    /// `process_stringlike`
    fn decode(&self, obj: Obj<'py>) -> PyResult<Bound<'py, PyString>> {
        if obj.is_instance_of::<PyBytes>() {
            let encoding = self
                .encoding
                .as_ref()
                .map_or(std::ptr::null(), |encoding| encoding.as_ptr());
            // SAFETY: returns a new string or fails.
            return unsafe {
                let text =
                    ffi::PyUnicode_FromEncodedObject(obj.as_ptr(), encoding, std::ptr::null());
                Ok(Bound::from_owned_ptr_or_err(obj.py(), text)?.cast_into_unchecked())
            };
        }
        obj.cast_into()
            .map_err(|_| PyTypeError::new_err(textread::NON_STRING))
    }
}

impl Stream<PyErr> for PyStream<'_> {
    fn next_buffer(&mut self) -> PyResult<BufferState> {
        let (obj, state) = match &mut self.source {
            Source::File { read, size } => (read.call1((&*size,)), BufferState::MayContainNewline),
            Source::Lines(lines) => match lines.next() {
                Some(line) => (line, BufferState::IsLineEnd),
                None => return Ok(BufferState::IsFileEnd),
            },
        };
        self.text = self.decode(obj?)?;
        let is_end = state == BufferState::MayContainNewline && self.chunk().is_empty();
        Ok(if is_end {
            BufferState::IsFileEnd
        } else {
            state
        })
    }

    fn chunk(&self) -> Chunk<'_> {
        // SAFETY: strings do not change.
        match unsafe { self.text.data() } {
            Ok(PyStringData::Ucs1(chars)) => Chunk::Ucs1(chars),
            Ok(PyStringData::Ucs2(chars)) => Chunk::Ucs2(chars),
            Ok(PyStringData::Ucs4(chars)) => Chunk::Ucs4(chars),
            Err(_) => Chunk::Ucs1(&[]),
        }
    }
}

/// The array that takes the rows.
struct ArrayStorage<'a, 'py> {
    dtype: &'a Descr<'py>,
    /// Whether columns are a dimension of the array, not fields.
    homogeneous: bool,
    columns: usize,
    array: Option<Arr<'py>>,
}

impl ArrayStorage<'_, '_> {
    fn shape(&self, rows: usize) -> Dims {
        let shape = [rows as isize, self.columns as isize];
        Dims::from_slice(if self.homogeneous {
            &shape
        } else {
            &shape[..1]
        })
    }
}

impl RowStorage<PyErr> for ArrayStorage<'_, '_> {
    fn allocate(
        &mut self,
        rows: usize,
        columns: usize,
        _row_size: usize,
    ) -> textread::Result<(), PyErr> {
        self.columns = columns;
        let shape = self.shape(rows);
        let dtype = self.dtype.dtype();
        let options = Options {
            // The array has room for one character then, which no row stores.
            zeroed: dtype.itemsize() == 0,
            ..Options::default()
        };
        let array = allocate(self.dtype.py(), dtype, &shape, Layout::C, options);
        self.array = Some(array.map_err(ReadError::External)?);
        Ok(())
    }

    fn resize(&mut self, rows: usize) -> textread::Result<(), PyErr> {
        let array = self.array.as_ref().expect("allocated before");
        resize(array, &self.shape(rows), false).map_err(ReadError::External)
    }

    fn data(&mut self) -> &mut [u8] {
        let Some(array) = &self.array else {
            return &mut [];
        };
        // SAFETY: nobody else knows the array.
        unsafe {
            std::slice::from_raw_parts_mut(array.data(), array.size() * array.dtype().itemsize())
        }
    }
}

/// Converts what the parser cannot, by way of Python objects.
struct PyConverters<'a, 'py> {
    py: Python<'py>,
    dtypes: Vec<DType>,
    /// The argument `converters`, and the function it has for each column.
    converters: Option<&'a Obj<'py>>,
    functions: Vec<Option<Obj<'py>>>,
    /// Whether the functions want `bytes`, and whether dtypes do.
    byte_converters: bool,
    c_byte_converters: bool,
}

impl PyConverters<'_, '_> {
    /// `create_conv_funcs`
    fn find_functions(&mut self, columns: usize, usecols: Option<&[isize]>) -> PyResult<()> {
        let Some(converters) = self.converters else {
            return Ok(());
        };
        if converters.is_callable() {
            self.functions = vec![Some(converters.clone()); columns];
            return Ok(());
        }
        let converters = converters
            .cast::<PyDict>()
            .map_err(|_| raise(invalid_converters()))?;
        self.functions = vec![None; columns];
        let overflow = self.py.get_type::<PyIndexError>().into_any();
        // Converting a key can change the dictionary.
        for (key, function) in converters.copy()? {
            let column = match as_index(&key, &overflow) {
                Ok(column) => column,
                Err(_) => return Err(raise(invalid_converter_key(&short_repr(&key)?))),
            };
            let Some(column) = converter_column(column, columns, usecols).map_err(raise)? else {
                continue;
            };
            if !function.is_callable() {
                return Err(raise(invalid_converter(&key.repr()?.to_string_lossy())));
            }
            self.functions[column] = Some(function);
        }
        Ok(())
    }
}

impl Converters<PyErr> for PyConverters<'_, '_> {
    fn prepare(
        &mut self,
        columns: usize,
        usecols: Option<&[isize]>,
    ) -> textread::Result<(), PyErr> {
        self.find_functions(columns, usecols)
            .map_err(ReadError::External)
    }

    fn has_converter(&self, column: usize) -> bool {
        self.functions.get(column).is_some_and(Option::is_some)
    }

    fn convert(
        &mut self,
        field: usize,
        column: usize,
        text: &[u32],
        item: &mut [u8],
    ) -> PyResult<()> {
        let function = self.functions.get(column).and_then(Option::as_ref);
        let as_bytes = if function.is_some() {
            self.byte_converters
        } else {
            self.c_byte_converters
        };
        let mut value = string_from_ucs4(self.py, text)?;
        if as_bytes {
            // SAFETY: returns new bytes or fails.
            value = unsafe {
                let bytes = ffi::PyUnicode_AsEncodedString(
                    value.as_ptr(),
                    c"latin1".as_ptr(),
                    std::ptr::null(),
                );
                Bound::from_owned_ptr_or_err(self.py, bytes)?
            };
        }
        if let Some(function) = function {
            value = function.call1((value,))?;
        }
        // SAFETY: `item` is an element of the array, which is zeroed if it needs to be.
        unsafe { pack(&self.dtypes[field], &value, item.as_mut_ptr()) }
    }

    fn dtype_name(&mut self, field: usize, field_type: &FieldType) -> String {
        let name = PyDescr::from_dtype(self.py, &self.dtypes[field]).str();
        name.map_or_else(
            |_| field_type.name(),
            |name| name.to_string_lossy().into_owned(),
        )
    }
}

/// What the parser needs to know about a dtype (`get_from_ucs4_function`).
fn layout_of(dtype: &DType) -> textread::Layout<DType> {
    if let Some((base, shape)) = dtype.subarray_info() {
        let count = shape.iter().product::<isize>() as usize;
        return textread::Layout::Subarray {
            base: base.clone(),
            base_size: base.itemsize(),
            count,
        };
    }
    if let Some(fields) = dtype.fields() {
        return textread::Layout::Fields(
            fields
                .iter()
                .map(|field| (field.dtype.clone(), field.offset))
                .collect(),
        );
    }
    let size = dtype.itemsize();
    let kind = match dtype.num() {
        TypeNum::Bool => ElementKind::Bool,
        TypeNum::Float => ElementKind::Float32,
        TypeNum::Double => ElementKind::Float64,
        TypeNum::CFloat => ElementKind::Complex64,
        TypeNum::CDouble => ElementKind::Complex128,
        TypeNum::String => ElementKind::Bytes(size),
        TypeNum::Unicode => ElementKind::Unicode(size / 4),
        num => match (num.is_signed(), num.is_unsigned(), size) {
            (true, _, 1) => ElementKind::Int8,
            (true, _, 2) => ElementKind::Int16,
            (true, _, 4) => ElementKind::Int32,
            (true, _, 8) => ElementKind::Int64,
            (_, true, 1) => ElementKind::UInt8,
            (_, true, 2) => ElementKind::UInt16,
            (_, true, 4) => ElementKind::UInt32,
            (_, true, 8) => ElementKind::UInt64,
            _ => ElementKind::Other(size),
        },
    };
    textread::Layout::Element {
        kind,
        swapped: dtype.is_swapped(),
    }
}

/// `parse_control_character`: a single character, or `None`.
fn control_character_arg(obj: Option<&Obj<'_>>, default: char) -> PyResult<Option<u32>> {
    let Some(obj) = obj else {
        return Ok(Some(default as u32));
    };
    if obj.is_none() {
        return Ok(None);
    }
    if let Ok(text) = obj.cast::<PyString>()
        && text_len(text) == Some(1)
    {
        let mut chars = [0];
        // SAFETY: there is room for the only character.
        if unsafe { ffi::PyUnicode_AsUCS4(text.as_ptr(), chars.as_mut_ptr(), 1, 0) }.is_null() {
            return Err(PyErr::fetch(text.py()));
        }
        return control_character(&chars).map(Some).map_err(raise);
    }
    Err(raise(control_character_error(&short_repr(obj)?)))
}

/// `PyNumber_AsSsize_t`, which raises `overflow` for integers that are too large.
fn as_index(obj: &Obj<'_>, overflow: &Obj<'_>) -> PyResult<isize> {
    // SAFETY: plain C API calls on live objects.
    let value = unsafe { ffi::PyNumber_AsSsize_t(obj.as_ptr(), overflow.as_ptr()) };
    match PyErr::take(obj.py()) {
        Some(err) if value == -1 => Err(err),
        _ => Ok(value),
    }
}

fn usecols_arg(obj: &Obj<'_>) -> PyResult<Vec<isize>> {
    let py = obj.py();
    let overflow = py.get_type::<PyOverflowError>().into_any();
    let columns = (0..obj.len()?).map(|i| {
        let column = obj.get_item(i)?;
        as_index(&column, &overflow).map_err(|err| {
            if !err.is_instance_of::<PyTypeError>(py) {
                return err;
            }
            PyTypeError::new_err(format!(
                "usecols must be an int or a sequence of ints but it contains at least one element of type '{}'",
                crate::support::type_name_of(&column)
            ))
        })
    });
    columns.collect()
}

/// `_load_from_filelike(file, delimiter, comment, quote, …)`
pub fn load_from_filelike<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let ([file], optional) = args.parse_required(
        "_load_from_filelike",
        ["file"],
        [
            "|delimiter",
            "|comment",
            "|quote",
            "|imaginary_unit",
            "|usecols",
            "|skiplines",
            "|max_rows",
            "|converters",
            "|dtype",
            "|encoding",
            "|filelike",
            "|byte_converters",
            "|c_byte_converters",
        ],
    )?;
    let [
        delimiter,
        comment,
        quote,
        imaginary_unit,
        usecols,
        skiplines,
        max_rows,
        ..,
    ] = optional;
    let [
        ..,
        converters,
        dtype,
        encoding,
        filelike,
        byte_converters,
        c_byte_converters,
    ] = optional;
    let config = ParserConfig {
        delimiter: control_character_arg(delimiter, ',')?,
        comment: control_character_arg(comment, '#')?,
        quote: control_character_arg(quote, '"')?,
        imaginary_unit: control_character_arg(imaginary_unit, 'j')?,
    };
    let skiplines = skiplines.map_or(Ok(0), int_arg)?;
    let max_rows = max_rows.map_or(Ok(-1), int_arg)?;
    let filelike = bool_arg(filelike, true)?;
    let byte_converters = bool_arg(byte_converters, false)?;
    let c_byte_converters = bool_arg(c_byte_converters, false)?;
    config.check().map_err(raise)?;
    let Some(Ok(dtype)) = dtype.map(|dtype| dtype.cast::<PyDescr>()) else {
        return Err(PyTypeError::new_err(
            "internal error: dtype must be provided and be a NumPy dtype",
        ));
    };
    let encoding = match encoding.filter(|encoding| !encoding.is_none()) {
        None => None,
        Some(encoding) => match encoding.cast::<PyString>() {
            Ok(encoding) => Some(CString::new(encoding.to_str()?)?),
            Err(_) => return Err(PyTypeError::new_err("encoding must be a unicode string.")),
        },
    };
    let usecols = usecols
        .filter(|usecols| !usecols.is_none())
        .map(usecols_arg)
        .transpose()?;
    let source = if filelike {
        Source::File {
            read: file.getattr("read")?,
            size: READ_CHUNK_SIZE.into_pyobject(py)?.into_any(),
        }
    } else {
        let lines = file
            .cast::<PyIterator>()
            .map_err(|_| PyTypeError::new_err(textread::NOT_ITERABLE))?;
        Source::Lines(lines.clone())
    };

    dtype.dtype().check_storage().or_raise()?;
    let item_size = dtype.dtype().itemsize();
    let (row_type, dtypes) =
        field_types(dtype.dtype().clone(), item_size, layout_of).map_err(raise)?;
    let mut stream = PyStream {
        source,
        encoding,
        text: PyString::new(py, ""),
    };
    let mut storage = ArrayStorage {
        dtype,
        homogeneous: row_type.homogeneous,
        columns: 0,
        array: None,
    };
    let mut converters = PyConverters {
        py,
        dtypes,
        converters: converters.filter(|converters| !converters.is_none()),
        functions: Vec::new(),
        byte_converters,
        c_byte_converters,
    };
    let options = RowOptions {
        usecols: usecols.as_deref(),
        skiplines: usize::try_from(skiplines).unwrap_or(0),
        max_rows: usize::try_from(max_rows).ok(),
    };
    match read_rows(
        &mut stream,
        &config,
        &row_type,
        &options,
        &mut storage,
        &mut converters,
    ) {
        Ok(_) => Ok(storage
            .array
            .expect("allocated even if there is no data")
            .into_any()),
        Err(ReadError::Error(error)) => Err(raise(error)),
        Err(ReadError::External(err)) => Err(err),
        Err(ReadError::Converter { error, cause }) => {
            let err = raise(error);
            err.set_cause(py, Some(cause));
            Err(err)
        }
    }
}
