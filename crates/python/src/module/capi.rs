//! The capsules `_ARRAY_API` and `_UFUNC_API`: tables with the functions and types of NumPy's C API
//! (`_core/code_generators/numpy_api.py`, `multiarray/public_dtype_api.c`). Compiled packages find
//! the right versions and types in them. The functions are not ported: they raise
//! `NotImplementedError` with their name.
//!
//! To port one, write it as an `extern "C"` function and change its line to
//! `42 => data array_incref as *const c_void;`.

use std::ffi::{c_int, c_uint, c_void};
use std::ptr;

use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyModule, PyType};

use super::functions;
use super::placeholder::not_ported;
use crate::dtype::classes;
use crate::runtime::{Object, StaticType};
use crate::scalars::layout;

/// `NPY_VERSION`: the ABI.
pub const ABI_VERSION: u32 = 0x0200_0000;
/// `NPY_API_VERSION`: what NumPy 2.5 can do.
const FEATURE_VERSION: u32 = 0x16;

extern "C" fn get_abi_version() -> c_uint {
    ABI_VERSION
}
extern "C" fn get_feature_version() -> c_uint {
    FEATURE_VERSION
}
/// `NPY_CPU_LITTLE` or `NPY_CPU_BIG`
extern "C" fn get_endianness() -> c_int {
    if cfg!(target_endian = "little") { 1 } else { 2 }
}

/// `NPY_NUMUSERTYPES`: how many dtypes `PyArray_RegisterDataType` registered.
static USER_TYPES: c_int = 0;
/// `NPY_DEFAULT_ASSIGN_CASTING`: `NPY_SAME_KIND_CASTING`
static DEFAULT_CASTING: c_int = 3;

/// What stands in a place of a table.
#[derive(Clone, Copy)]
enum Item {
    Unused,
    Data(*const c_void),
    /// A type in `_multiarray_umath`.
    Class(&'static str),
    /// The type of an object there.
    TypeOf(&'static str),
    /// The scalar type, the DType class, and its metaclass, for a name in `typeinfo`.
    Scalar(&'static str),
    DType(&'static str),
    Metaclass(&'static str),
    /// A type that has no name in `_multiarray_umath`.
    Static(&'static StaticType),
    /// `[numpy.False_, numpy.True_]`
    Booleans,
}

// SAFETY: the pointers point to functions and constants.
unsafe impl Sync for Item {}

/// `PyTimeIntegerArrType_Type`, a type that NumPy has declared but never filled in. This is as empty.
// SAFETY: a type without contents consists of zeros.
static PY_TIME_INTEGER: Zeroed = Zeroed(unsafe { std::mem::zeroed() });
struct Zeroed(#[allow(dead_code)] ffi::PyTypeObject);
// SAFETY: nothing here changes it.
unsafe impl Sync for Zeroed {}

/// Leave the error behind that says that the function `name` is missing.
fn fail(name: &str) {
    // The API has functions that can be called without the GIL.
    Python::attach(|py| {
        let what = format!("the function {name} of NumPy's C API");
        not_ported(&what).restore(py);
    });
}

macro_rules! item {
    (int $name:literal) => {{
        // The caller passes arguments, which a C function without parameters ignores.
        extern "C" fn missing() -> isize {
            fail($name);
            -1
        }
        Item::Data(missing as *const c_void)
    }};
    (pointer $name:literal) => {{
        extern "C" fn missing() -> *mut c_void {
            fail($name);
            ptr::null_mut()
        }
        Item::Data(missing as *const c_void)
    }};
    (booleans $name:literal) => {
        Item::Booleans
    };
    (data $value:expr) => {
        Item::Data($value)
    };
    (class $name:literal) => {
        Item::Class($name)
    };
    (type_of $name:literal) => {
        Item::TypeOf($name)
    };
    (scalar $name:literal) => {
        Item::Scalar($name)
    };
    (dtype $name:literal) => {
        Item::DType($name)
    };
    (metaclass $name:literal) => {
        Item::Metaclass($name)
    };
    (static_class $ty:expr) => {
        Item::Static(&$ty)
    };
}

macro_rules! table {
    ($name:ident[$length:literal]: $($index:literal => $kind:ident $value:expr;)*) => {
        #[rustfmt::skip]
        static $name: [Item; $length] = {
            let mut table = [Item::Unused; $length];
            $(table[$index] = item!($kind $value);)*
            table
        };
    };
}

/// A new capsule with the addresses of `items`. Types that `module` does not have yet are null.
fn capsule<'py>(module: &Bound<'py, PyModule>, items: &[Item]) -> PyResult<Object<'py>> {
    let py = module.py();
    let typeinfo = module.getattr("typeinfo")?;
    let info = |name: &str| -> PyResult<Option<Object<'py>>> {
        match typeinfo.cast::<PyDict>() {
            Ok(dict) => dict.get_item(name),
            Err(_) => Ok(None),
        }
    };
    let address = |object: Object<'py>| -> *const c_void {
        match object.cast_into::<PyType>() {
            // The table owns a reference: it can be used for as long as the process runs.
            Ok(ty) => ty.into_ptr() as *const c_void,
            Err(_) => ptr::null(),
        }
    };
    let mut table = Vec::with_capacity(items.len());
    for item in items {
        table.push(match *item {
            Item::Unused => ptr::null(),
            Item::Data(value) => value,
            Item::Booleans => layout::booleans(py)?.cast_const().cast(),
            Item::Static(ty) => address(ty.get(py)?.into_any()),
            Item::Class(name) => address(module.getattr(name)?),
            Item::TypeOf(name) => address(module.getattr(name)?.get_type().into_any()),
            Item::Scalar(name) => match info(name)? {
                Some(dtype) => address(dtype.getattr("type")?),
                None => ptr::null(),
            },
            Item::DType(name) => match info(name)? {
                Some(dtype) => address(dtype.get_type().into_any()),
                None => ptr::null(),
            },
            Item::Metaclass(name) => match info(name)? {
                Some(dtype) => address(dtype.get_type().get_type().into_any()),
                None => ptr::null(),
            },
        });
    }
    unnamed_capsule(py, Box::leak(table.into_boxed_slice()).as_ptr().cast())
}

/// A capsule without a name for something that lives forever.
pub fn unnamed_capsule(py: Python<'_>, pointer: *const c_void) -> PyResult<Object<'_>> {
    // SAFETY: the pointer is not null, and nothing has to be freed.
    unsafe {
        let capsule = ffi::PyCapsule_New(pointer.cast_mut(), ptr::null(), None);
        Bound::from_owned_ptr_or_err(py, capsule)
    }
}

/// Add both capsules to `_multiarray_umath`, whose types must be there already.
pub fn add_capsules(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.setattr("_ARRAY_API", capsule(module, &MULTIARRAY)?)?;
    module.setattr("_UFUNC_API", capsule(module, &UFUNC)?)
}

table! { MULTIARRAY[379]:
    0 => data get_abi_version as *const c_void;
    2 => class "ndarray";
    3 => class "dtype";
    5 => class "flatiter";
    6 => class "broadcast";
    7 => data (&raw const USER_TYPES).cast();
    8 => scalar "NPY_BOOL";
    9 => booleans "_PyArrayScalar_BoolValues";
    10 => class "generic";
    11 => class "number";
    12 => class "integer";
    13 => class "signedinteger";
    14 => class "unsignedinteger";
    15 => class "inexact";
    16 => class "floating";
    17 => class "complexfloating";
    18 => class "flexible";
    19 => class "character";
    20 => scalar "NPY_BYTE";
    21 => scalar "NPY_SHORT";
    22 => scalar "NPY_INT";
    23 => scalar "NPY_LONG";
    24 => scalar "NPY_LONGLONG";
    25 => scalar "NPY_UBYTE";
    26 => scalar "NPY_USHORT";
    27 => scalar "NPY_UINT";
    28 => scalar "NPY_ULONG";
    29 => scalar "NPY_ULONGLONG";
    30 => scalar "NPY_FLOAT";
    31 => scalar "NPY_DOUBLE";
    32 => scalar "NPY_LONGDOUBLE";
    33 => scalar "NPY_CFLOAT";
    34 => scalar "NPY_CDOUBLE";
    35 => scalar "NPY_CLONGDOUBLE";
    36 => scalar "NPY_OBJECT";
    37 => scalar "NPY_STRING";
    38 => scalar "NPY_UNICODE";
    39 => scalar "NPY_VOID";
    42 => int "PyArray_INCREF";
    43 => int "PyArray_XDECREF";
    44 => pointer "PyArray_SetStringFunction";
    45 => pointer "PyArray_DescrFromType";
    46 => pointer "PyArray_TypeObjectFromType";
    47 => pointer "PyArray_Zero";
    48 => pointer "PyArray_One";
    49 => pointer "PyArray_CastToType";
    50 => int "PyArray_CopyInto";
    51 => int "PyArray_CopyAnyInto";
    52 => int "PyArray_CanCastSafely";
    53 => pointer "PyArray_CanCastTo";
    54 => int "PyArray_ObjectType";
    55 => pointer "PyArray_DescrFromObject";
    56 => pointer "PyArray_ConvertToCommonType";
    57 => pointer "PyArray_DescrFromScalar";
    58 => pointer "PyArray_DescrFromTypeObject";
    59 => int "PyArray_Size";
    60 => pointer "PyArray_Scalar";
    61 => pointer "PyArray_FromScalar";
    62 => pointer "PyArray_ScalarAsCtype";
    63 => int "PyArray_CastScalarToCtype";
    64 => int "PyArray_CastScalarDirect";
    65 => int "PyArray_Pack";
    69 => pointer "PyArray_FromAny";
    70 => pointer "PyArray_EnsureArray";
    71 => pointer "PyArray_EnsureAnyArray";
    72 => pointer "PyArray_FromFile";
    73 => pointer "PyArray_FromString";
    74 => pointer "PyArray_FromBuffer";
    75 => pointer "PyArray_FromIter";
    76 => pointer "PyArray_Return";
    77 => pointer "PyArray_GetField";
    78 => int "PyArray_SetField";
    79 => pointer "PyArray_Byteswap";
    80 => pointer "PyArray_Resize";
    84 => int "PyArray_CopyObject";
    85 => pointer "PyArray_NewCopy";
    86 => pointer "PyArray_ToList";
    87 => pointer "PyArray_ToString";
    88 => int "PyArray_ToFile";
    89 => int "PyArray_Dump";
    90 => pointer "PyArray_Dumps";
    91 => int "PyArray_ValidType";
    92 => pointer "PyArray_UpdateFlags";
    93 => pointer "PyArray_New";
    94 => pointer "PyArray_NewFromDescr";
    95 => pointer "PyArray_DescrNew";
    96 => pointer "PyArray_DescrNewFromType";
    97 => pointer "PyArray_GetPriority";
    98 => pointer "PyArray_IterNew";
    99 => pointer "PyArray_MultiIterNew";
    100 => int "PyArray_PyIntAsInt";
    101 => int "PyArray_PyIntAsIntp";
    102 => int "PyArray_Broadcast";
    104 => int "PyArray_FillWithScalar";
    105 => pointer "PyArray_CheckStrides";
    106 => pointer "PyArray_DescrNewByteorder";
    107 => pointer "PyArray_IterAllButAxis";
    108 => pointer "PyArray_CheckFromAny";
    109 => pointer "PyArray_FromArray";
    110 => pointer "PyArray_FromInterface";
    111 => pointer "PyArray_FromStructInterface";
    112 => pointer "PyArray_FromArrayAttr";
    113 => int "PyArray_ScalarKind";
    114 => int "PyArray_CanCoerceScalar";
    116 => pointer "PyArray_CanCastScalar";
    118 => int "PyArray_RemoveSmallest";
    119 => int "PyArray_ElementStrides";
    120 => pointer "PyArray_Item_INCREF";
    121 => pointer "PyArray_Item_XDECREF";
    123 => pointer "PyArray_Transpose";
    124 => pointer "PyArray_TakeFrom";
    125 => pointer "PyArray_PutTo";
    126 => pointer "PyArray_PutMask";
    127 => pointer "PyArray_Repeat";
    128 => pointer "PyArray_Choose";
    129 => int "PyArray_Sort";
    130 => pointer "PyArray_ArgSort";
    131 => pointer "PyArray_SearchSorted";
    132 => pointer "PyArray_ArgMax";
    133 => pointer "PyArray_ArgMin";
    134 => pointer "PyArray_Reshape";
    135 => pointer "PyArray_Newshape";
    136 => pointer "PyArray_Squeeze";
    137 => pointer "PyArray_View";
    138 => pointer "PyArray_SwapAxes";
    139 => pointer "PyArray_Max";
    140 => pointer "PyArray_Min";
    141 => pointer "PyArray_Ptp";
    142 => pointer "PyArray_Mean";
    143 => pointer "PyArray_Trace";
    144 => pointer "PyArray_Diagonal";
    145 => pointer "PyArray_Clip";
    146 => pointer "PyArray_Conjugate";
    147 => pointer "PyArray_Nonzero";
    148 => pointer "PyArray_Std";
    149 => pointer "PyArray_Sum";
    150 => pointer "PyArray_CumSum";
    151 => pointer "PyArray_Prod";
    152 => pointer "PyArray_CumProd";
    153 => pointer "PyArray_All";
    154 => pointer "PyArray_Any";
    155 => pointer "PyArray_Compress";
    156 => pointer "PyArray_Flatten";
    157 => pointer "PyArray_Ravel";
    158 => int "PyArray_MultiplyList";
    159 => int "PyArray_MultiplyIntList";
    160 => pointer "PyArray_GetPtr";
    161 => int "PyArray_CompareLists";
    162 => int "PyArray_AsCArray";
    165 => int "PyArray_Free";
    166 => int "PyArray_Converter";
    167 => int "PyArray_IntpFromSequence";
    168 => pointer "PyArray_Concatenate";
    169 => pointer "PyArray_InnerProduct";
    170 => pointer "PyArray_MatrixProduct";
    172 => pointer "PyArray_Correlate";
    174 => int "PyArray_DescrConverter";
    175 => int "PyArray_DescrConverter2";
    176 => int "PyArray_IntpConverter";
    177 => int "PyArray_BufferConverter";
    178 => int "PyArray_AxisConverter";
    179 => int "PyArray_BoolConverter";
    180 => int "PyArray_ByteorderConverter";
    181 => int "PyArray_OrderConverter";
    182 => pointer "PyArray_EquivTypes";
    183 => pointer "PyArray_Zeros";
    184 => pointer "PyArray_Empty";
    185 => pointer "PyArray_Where";
    186 => pointer "PyArray_Arange";
    187 => pointer "PyArray_ArangeObj";
    188 => int "PyArray_SortkindConverter";
    189 => pointer "PyArray_LexSort";
    190 => pointer "PyArray_Round";
    191 => pointer "PyArray_EquivTypenums";
    192 => int "PyArray_RegisterDataType";
    193 => int "PyArray_RegisterCastFunc";
    194 => int "PyArray_RegisterCanCast";
    195 => pointer "PyArray_InitArrFuncs";
    196 => pointer "PyArray_IntTupleFromIntp";
    198 => int "PyArray_ClipmodeConverter";
    199 => int "PyArray_OutputConverter";
    200 => pointer "PyArray_BroadcastToShape";
    203 => int "PyArray_DescrAlignConverter";
    204 => int "PyArray_DescrAlignConverter2";
    205 => int "PyArray_SearchsideConverter";
    206 => pointer "PyArray_CheckAxis";
    207 => int "PyArray_OverflowMultiplyList";
    209 => pointer "PyArray_MultiIterFromObjects";
    210 => data get_endianness as *const c_void;
    211 => data get_feature_version as *const c_void;
    212 => pointer "PyArray_Correlate2";
    213 => pointer "PyArray_NeighborhoodIterNew";
    214 => data &raw const PY_TIME_INTEGER as *const c_void;
    215 => scalar "NPY_DATETIME";
    216 => scalar "NPY_TIMEDELTA";
    217 => scalar "NPY_HALF";
    218 => class "nditer";
    223 => int "NpyIter_GetTransferFlags";
    224 => pointer "NpyIter_New";
    225 => pointer "NpyIter_MultiNew";
    226 => pointer "NpyIter_AdvancedNew";
    227 => pointer "NpyIter_Copy";
    228 => int "NpyIter_Deallocate";
    229 => pointer "NpyIter_HasDelayedBufAlloc";
    230 => pointer "NpyIter_HasExternalLoop";
    231 => int "NpyIter_EnableExternalLoop";
    232 => pointer "NpyIter_GetInnerStrideArray";
    233 => pointer "NpyIter_GetInnerLoopSizePtr";
    234 => int "NpyIter_Reset";
    235 => int "NpyIter_ResetBasePointers";
    236 => int "NpyIter_ResetToIterIndexRange";
    237 => int "NpyIter_GetNDim";
    238 => int "NpyIter_GetNOp";
    239 => pointer "NpyIter_GetIterNext";
    240 => int "NpyIter_GetIterSize";
    241 => pointer "NpyIter_GetIterIndexRange";
    242 => int "NpyIter_GetIterIndex";
    243 => int "NpyIter_GotoIterIndex";
    244 => pointer "NpyIter_HasMultiIndex";
    245 => int "NpyIter_GetShape";
    246 => pointer "NpyIter_GetGetMultiIndex";
    247 => int "NpyIter_GotoMultiIndex";
    248 => int "NpyIter_RemoveMultiIndex";
    249 => pointer "NpyIter_HasIndex";
    250 => pointer "NpyIter_IsBuffered";
    251 => pointer "NpyIter_IsGrowInner";
    252 => int "NpyIter_GetBufferSize";
    253 => pointer "NpyIter_GetIndexPtr";
    254 => int "NpyIter_GotoIndex";
    255 => pointer "NpyIter_GetDataPtrArray";
    256 => pointer "NpyIter_GetDescrArray";
    257 => pointer "NpyIter_GetOperandArray";
    258 => pointer "NpyIter_GetIterView";
    259 => pointer "NpyIter_GetReadFlags";
    260 => pointer "NpyIter_GetWriteFlags";
    261 => pointer "NpyIter_DebugPrint";
    262 => pointer "NpyIter_IterationNeedsAPI";
    263 => pointer "NpyIter_GetInnerFixedStrideArray";
    264 => int "NpyIter_RemoveAxis";
    265 => pointer "NpyIter_GetAxisStrideArray";
    266 => pointer "NpyIter_RequiresBuffering";
    267 => pointer "NpyIter_GetInitialDataPtrArray";
    268 => int "NpyIter_CreateCompatibleStrides";
    269 => int "PyArray_CastingConverter";
    270 => int "PyArray_CountNonzero";
    271 => pointer "PyArray_PromoteTypes";
    272 => pointer "PyArray_MinScalarType";
    273 => pointer "PyArray_ResultType";
    274 => pointer "PyArray_CanCastArrayTo";
    275 => pointer "PyArray_CanCastTypeTo";
    276 => pointer "PyArray_EinsteinSum";
    277 => pointer "PyArray_NewLikeArray";
    279 => int "PyArray_ConvertClipmodeSequence";
    280 => pointer "PyArray_MatrixProduct2";
    281 => pointer "NpyIter_IsFirstVisit";
    282 => int "PyArray_SetBaseObject";
    283 => pointer "PyArray_CreateSortedStridePerm";
    284 => pointer "PyArray_RemoveAxesInPlace";
    285 => pointer "PyArray_DebugPrint";
    286 => int "PyArray_FailUnlessWriteable";
    287 => int "PyArray_SetUpdateIfCopyBase";
    288 => pointer "PyDataMem_NEW";
    289 => pointer "PyDataMem_FREE";
    290 => pointer "PyDataMem_RENEW";
    292 => data (&raw const DEFAULT_CASTING).cast();
    296 => int "PyArray_Partition";
    297 => pointer "PyArray_ArgPartition";
    298 => int "PyArray_SelectkindConverter";
    299 => pointer "PyDataMem_NEW_ZEROED";
    300 => int "PyArray_CheckAnyScalarExact";
    302 => int "PyArray_ResolveWritebackIfCopy";
    303 => int "PyArray_SetWritebackIfCopyBase";
    304 => pointer "PyDataMem_SetHandler";
    305 => pointer "PyDataMem_GetHandler";
    306 => data functions::DEFAULT_HANDLER.as_ptr() as *const c_void;
    307 => int "NpyDatetime_ConvertDatetime64ToDatetimeStruct";
    308 => int "NpyDatetime_ConvertDatetimeStructToDatetime64";
    309 => int "NpyDatetime_ConvertPyDateTimeToDatetimeStruct";
    310 => int "NpyDatetime_GetDatetimeISO8601StrLen";
    311 => int "NpyDatetime_MakeISO8601Datetime";
    312 => int "NpyDatetime_ParseISO8601Datetime";
    313 => int "NpyString_load";
    314 => int "NpyString_pack";
    315 => int "NpyString_pack_null";
    316 => pointer "NpyString_acquire_allocator";
    317 => pointer "NpyString_acquire_allocators";
    318 => pointer "NpyString_release_allocator";
    319 => pointer "NpyString_release_allocators";
    320 => metaclass "NPY_BOOL";
    321 => dtype "NPY_BOOL";
    322 => dtype "NPY_BYTE";
    323 => dtype "NPY_UBYTE";
    324 => dtype "NPY_SHORT";
    325 => dtype "NPY_USHORT";
    326 => dtype "NPY_INT";
    327 => dtype "NPY_UINT";
    328 => dtype "NPY_LONG";
    329 => dtype "NPY_ULONG";
    330 => dtype "NPY_LONGLONG";
    331 => dtype "NPY_ULONGLONG";
    332 => dtype "int8";
    333 => dtype "uint8";
    334 => dtype "int16";
    335 => dtype "uint16";
    336 => dtype "int32";
    337 => dtype "uint32";
    338 => dtype "int64";
    339 => dtype "uint64";
    340 => dtype "intp";
    341 => dtype "uintp";
    342 => dtype "NPY_HALF";
    343 => dtype "NPY_FLOAT";
    344 => dtype "NPY_DOUBLE";
    345 => dtype "NPY_LONGDOUBLE";
    346 => dtype "NPY_CFLOAT";
    347 => dtype "NPY_CDOUBLE";
    348 => dtype "NPY_CLONGDOUBLE";
    349 => dtype "NPY_STRING";
    350 => dtype "NPY_UNICODE";
    351 => dtype "NPY_DATETIME";
    352 => dtype "NPY_TIMEDELTA";
    353 => dtype "NPY_OBJECT";
    354 => dtype "NPY_VOID";
    355 => static_class classes::PY_LONG;
    356 => static_class classes::PY_FLOAT;
    357 => static_class classes::PY_COMPLEX;
    358 => static_class classes::INT64;
    359 => class "StringDType";
    361 => pointer "PyArray_GetDefaultDescr";
    362 => int "PyArrayInitDTypeMeta_FromSpec";
    363 => pointer "PyArray_CommonDType";
    364 => pointer "PyArray_PromoteDTypeSequence";
    365 => pointer "_PyDataType_GetArrFuncs";
    366 => static_class classes::INTEGER_ABSTRACT;
    367 => static_class classes::FLOAT_ABSTRACT;
    368 => static_class classes::COMPLEX_ABSTRACT;
    369 => pointer "_PyArray_GET_ITEM_DATA";
    370 => pointer "_PyArrayIter_GET_ITEM_DATA";
    371 => pointer "_PyArray_LegacyDescr_GET_ITEM_DATA";
    372 => pointer "_PyDataType_GET_ITEM_DATA";
    373 => pointer "_PyArrayMultiIter_GET_ITEM_DATA";
    374 => pointer "_PyArrayNeighborhoodIter_GET_ITEM_DATA";
    375 => pointer "_PyDatetimeScalarObject_GetMetadata";
    376 => pointer "_PyTimedeltaScalarObject_GetMetadata";
    377 => pointer "_PyDatetimeScalarObject_GetValue";
    378 => pointer "_PyTimedeltaScalarObject_GetValue";
}

table! { UFUNC[49]:
    0 => type_of "add";
    1 => pointer "PyUFunc_FromFuncAndData";
    2 => int "PyUFunc_RegisterLoopForType";
    4 => pointer "PyUFunc_f_f_As_d_d";
    5 => pointer "PyUFunc_d_d";
    6 => pointer "PyUFunc_f_f";
    7 => pointer "PyUFunc_g_g";
    8 => pointer "PyUFunc_F_F_As_D_D";
    9 => pointer "PyUFunc_F_F";
    10 => pointer "PyUFunc_D_D";
    11 => pointer "PyUFunc_G_G";
    12 => pointer "PyUFunc_O_O";
    13 => pointer "PyUFunc_ff_f_As_dd_d";
    14 => pointer "PyUFunc_ff_f";
    15 => pointer "PyUFunc_dd_d";
    16 => pointer "PyUFunc_gg_g";
    17 => pointer "PyUFunc_FF_F_As_DD_D";
    18 => pointer "PyUFunc_DD_D";
    19 => pointer "PyUFunc_FF_F";
    20 => pointer "PyUFunc_GG_G";
    21 => pointer "PyUFunc_OO_O";
    22 => pointer "PyUFunc_O_O_method";
    23 => pointer "PyUFunc_OO_O_method";
    24 => pointer "PyUFunc_On_Om";
    27 => pointer "PyUFunc_clearfperr";
    28 => int "PyUFunc_getfperr";
    30 => int "PyUFunc_ReplaceLoopBySignature";
    31 => pointer "PyUFunc_FromFuncAndDataAndSignature";
    33 => pointer "PyUFunc_e_e";
    34 => pointer "PyUFunc_e_e_As_f_f";
    35 => pointer "PyUFunc_e_e_As_d_d";
    36 => pointer "PyUFunc_ee_e";
    37 => pointer "PyUFunc_ee_e_As_ff_f";
    38 => pointer "PyUFunc_ee_e_As_dd_d";
    39 => int "PyUFunc_DefaultTypeResolver";
    40 => int "PyUFunc_ValidateCasting";
    41 => int "PyUFunc_RegisterLoopForDescr";
    42 => pointer "PyUFunc_FromFuncAndDataAndSignatureAndIdentity";
    43 => int "PyUFunc_AddLoopFromSpec";
    44 => int "PyUFunc_AddPromoter";
    45 => int "PyUFunc_AddWrappingLoop";
    46 => int "PyUFunc_GiveFloatingpointErrors";
    47 => int "PyUFunc_AddLoopsFromSpecs";
    48 => pointer "_PyUFuncObject_GET_ITEM_DATA";
}
