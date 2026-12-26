//! Dtypes defined outside of this crate.
//!
//! NumPy lets C extensions register dtypes, and its test suite does so with a
//! `rational` and a scaled float dtype. A dtype is described by one leaked
//! [`UserDType`] object; everything in this crate that switches on the type
//! number asks that object when the number is [`TypeNum::User`].

use std::any::Any;
use std::fmt;
use std::sync::{Arc, RwLock};

use super::{ByteOrder, DType, DTypeClass, DTypeExt, ExtKind, TypeNum};
use crate::cast::{CastInfo, CastLoop, CastOpts};
use crate::dtype_ops::{CompareFn, DTypeOps};
use crate::error::{Error, Result};
use crate::object;
use crate::ufunc::LoopFn;

/// Parameters of one instance of a user dtype.
pub type UserParams = Arc<dyn Any + Send + Sync>;

/// Continue the sequence that the first two of `n` elements start, for `np.arange`.
///
/// # Safety
/// `p` must point to `n > 2` elements without gaps, two of which are initialised.
pub type FillFn = unsafe fn(dtype: &DType, p: *mut u8, n: usize) -> Result<()>;

/// Sums of products of two aligned vectors of a class, for `np.dot` and its relatives.
#[derive(Clone, Copy)]
pub struct DotKernels {
    /// `(n),(n)->()`
    pub dot: LoopFn,
    /// `(m,n),(n,p)->(m,p)`: `dot` of all rows with all columns.
    pub matrix: LoopFn,
}

/// Behaviour of a registered dtype class.
pub trait UserDType: Send + Sync + 'static {
    /// Qualified name of the Python class, for messages.
    fn class_name(&self) -> &str;
    /// `dtype.name`
    fn name(&self, dtype: &DType) -> String;
    /// `repr(dtype)`, or `None` for NumPy's usual form (`dtype(name)`).
    fn repr(&self, dtype: &DType) -> Option<String> {
        let _ = dtype;
        None
    }
    /// `dtype.kind`
    fn kind(&self) -> char;
    /// `dtype.char`
    fn char(&self) -> char;
    fn itemsize(&self) -> usize;
    fn alignment(&self) -> usize;
    /// Registered with the old C API, so that it has a type number and takes
    /// part in the old loop search.
    fn is_legacy(&self) -> bool {
        true
    }
    fn is_parametric(&self) -> bool {
        false
    }
    /// `type(dtype)._is_numeric`
    fn is_numeric(&self) -> bool {
        false
    }
    /// Instance used when only the class is given.
    fn default_dtype(&self, class: UserClass) -> DType {
        class.dtype(None)
    }
    /// Are two instances of this class the same dtype?
    fn is_equivalent(&self, a: &DType, b: &DType) -> bool {
        let _ = (a, b);
        true
    }

    /// Like [`cast::cast_info`](crate::cast::cast_info), where one side is of
    /// this class. Only `to`'s class is known if `given` is `None`.
    fn cast_info(
        &self,
        from: &DType,
        to: DTypeClass,
        given: Option<&DType>,
    ) -> Result<Option<CastInfo>>;
    /// Like [`cast::get_cast`](crate::cast::get_cast), where one side is of this
    /// class.
    fn cast_loop(&self, from: &DType, to: &DType, opts: CastOpts) -> Result<CastLoop>;
    /// Common dtype with one of another class, or `None` to let that class
    /// decide.
    fn promote(&self, own: &DType, other: &DType) -> Result<Option<DType>>;
    /// Sorting, `nonzero` and `argmax` support.
    fn ops(&self) -> &DTypeOps;
    /// `a.byteswap()`, if the class has it: the size of the numbers (2, 4 or 8) that an element
    /// consists of and whose bytes are reversed, or 0 to leave the elements as they are.
    fn swap_unit(&self) -> Option<usize> {
        None
    }
    /// Order for `np.sort` and `np.argsort` of whole elements alone, for classes that have loops
    /// for them, but no `compare` in [`UserDType::ops`]: nothing else can order their elements.
    fn sort_loop(&self) -> Option<CompareFn> {
        None
    }
    /// `np.dot`, `np.inner`, `np.vdot`, `np.correlate` and `np.convolve`, if the class has them.
    fn dot(&self) -> Option<DotKernels> {
        None
    }
    /// `np.arange`, if the class has it.
    fn fill(&self) -> Option<FillFn> {
        None
    }

    /// `str` of an element. By default that of the object the runtime makes of it.
    ///
    /// # Safety
    /// `ptr` must point to an initialised element of `dtype`.
    unsafe fn element_str(&self, dtype: &DType, ptr: *const u8) -> Result<String> {
        let runtime = object::runtime();
        // SAFETY: guaranteed by the caller.
        runtime.str(&unsafe { runtime.load(dtype, ptr)? })
    }
    /// `repr` of an element, by default like [`UserDType::element_str`].
    ///
    /// # Safety
    /// `ptr` must point to an initialised element of `dtype`.
    unsafe fn element_repr(&self, dtype: &DType, ptr: *const u8) -> Result<String> {
        let runtime = object::runtime();
        // SAFETY: guaranteed by the caller.
        runtime.repr(&unsafe { runtime.load(dtype, ptr)? })
    }
}

/// Handle to a registered dtype class.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct UserClass(u16);

static REGISTRY: RwLock<Vec<&'static dyn UserDType>> = RwLock::new(Vec::new());

/// Number of the first user dtype (`NPY_USERDEF`).
const FIRST: i32 = 256;

impl UserClass {
    /// Register a class for the rest of the program's life.
    pub fn register(class: &'static dyn UserDType) -> Result<UserClass> {
        let mut all = REGISTRY.write().unwrap_or_else(|e| e.into_inner());
        let index = u16::try_from(all.len())
            .map_err(|_| Error::value("cannot register that many user-defined dtypes"))?;
        all.push(class);
        Ok(UserClass(index))
    }

    pub fn get(self) -> &'static dyn UserDType {
        REGISTRY.read().unwrap_or_else(|e| e.into_inner())[self.0 as usize]
    }

    /// Position in the order of registration.
    pub(crate) fn index(self) -> u16 {
        self.0
    }

    /// `dtype.num`: 256 and up for old style classes, else -1.
    pub fn number(self) -> i32 {
        if self.get().is_legacy() { FIRST + self.0 as i32 } else { -1 }
    }

    /// Inverse of [`UserClass::number`].
    pub fn from_number(num: i32) -> Option<UserClass> {
        let index = num.checked_sub(FIRST).and_then(|i| u16::try_from(i).ok())?;
        let len = REGISTRY.read().unwrap_or_else(|e| e.into_inner()).len();
        let class = ((index as usize) < len).then_some(UserClass(index))?;
        class.get().is_legacy().then_some(class)
    }

    /// Instance of this class.
    pub fn dtype(self, params: Option<UserParams>) -> DType {
        let class = self.get();
        DType {
            num: TypeNum::User,
            // Byte swapped elements exist only in the old API.
            byteorder: if class.is_legacy() { ByteOrder::Native } else { ByteOrder::NotApplicable },
            itemsize: class.itemsize(),
            alignment: class.alignment() as u32,
            ext: Some(Arc::new(DTypeExt {
                kind: ExtKind::User { class: self, params },
                ..DTypeExt::default()
            })),
            ..DType::VOID0
        }
    }
}

impl fmt::Debug for UserClass {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "UserClass({})", self.get().class_name())
    }
}
