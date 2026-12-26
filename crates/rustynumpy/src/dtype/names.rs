//! Other names of the usual dtypes. Most are those of the types of C.

use crate::DType;
use rustynumpy_core::TypeNum;
use rustynumpy_core::math::{c64, c128, f16};
use std::ffi::{c_long, c_ulong};

constants_and_types! {
    byte = Byte, i8, "another name of `np.int8`";
    ubyte = UByte, u8, "another name of `np.uint8`";
    short = Short, i16, "another name of `np.int16`";
    ushort = UShort, u16, "another name of `np.uint16`";
    intc = Int, i32, "`int` of C, another name of `np.int32`";
    uintc = UInt, u32, "`unsigned int` of C, another name of `np.uint32`";
    int_ = INTP, i64, "another name of `np.int64`, the default for integers";
    uint = UINTP, u64, "another name of `np.uint64`";
    long = Long, c_long, "`long` of C, another name of `np.int64`, or of `np.int32` on Windows";
    ulong = ULong, c_ulong, "`unsigned long` of C, another name of `np.uint64`, or of `np.uint32` on Windows";
    longlong = LongLong, i64, "integers with 64 bits that are not `np.int64`, but equal to it";
    ulonglong = ULongLong, u64, "integers with 64 bits that are not `np.uint64`, but equal to it";
    half = Half, f16, "another name of `np.float16`";
    single = Float, f32, "another name of `np.float32`";
    double = Double, f64, "another name of `np.float64`";
    csingle = CFloat, c64, "another name of `np.complex64`";
    cdouble = CDouble, c128, "another name of `np.complex128`";
}
