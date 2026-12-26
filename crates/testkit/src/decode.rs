//! Reads what `tools/golden/golden.py` wrote: values, arrays and the memory behind them.

use std::cell::{OnceCell, RefCell};

use num_bigint::BigInt;
use rustynumpy_core::args::{MAXDIMS, Strides, checked_nbytes};
use rustynumpy_core::dtype::TypeNum;
use rustynumpy_core::storage::Storage;
use rustynumpy_core::{DType, NdArray, Order, c128};
use serde_json::Value as Json;

use crate::adapt;
use crate::elements::{Elements, object_slots, offsets};
use crate::raw::base64;
use crate::value::Value;

/// Contents of a memory block.
#[derive(Clone, PartialEq)]
pub struct Snapshot {
    /// All bytes; object pointers are replaced by zeros, and `StringDType` elements are
    /// left out.
    pub bytes: Vec<u8>,
    /// `repr` of the objects, in memory order.
    pub objects: Vec<String>,
    pub strings: Vec<Option<Vec<u32>>>,
}

/// Memory shared by the array arguments of one call.
pub struct Block {
    storage: Storage,
    /// Bytes in front of the recorded memory, which reproduce its alignment.
    lead: usize,
    len: usize,
    /// Element type if the block holds references.
    items: Option<DType>,
    /// The array that owns the memory, if it is an argument itself.
    owner: Option<NdArray>,
    /// Contents before the call.
    pub initial: Snapshot,
}

/// The memory blocks of one case, created when first used.
pub struct Memory {
    records: Vec<Json>,
    blocks: Vec<OnceCell<Block>>,
    /// Errors are reported again on every use.
    errors: RefCell<Vec<Option<String>>>,
}

fn bad(json: &Json) -> String {
    let text = json.to_string();
    let short: String = text.chars().take(200).collect();
    format!("invalid golden value {short}")
}

fn usizes(json: &Json) -> Result<Vec<usize>, String> {
    let items = json.as_array().ok_or_else(|| bad(json))?;
    items.iter().map(|v| v.as_u64().map(|v| v as usize).ok_or_else(|| bad(json))).collect()
}

fn isizes(json: &Json) -> Result<Vec<isize>, String> {
    let items = json.as_array().ok_or_else(|| bad(json))?;
    items.iter().map(|v| v.as_i64().map(|v| v as isize).ok_or_else(|| bad(json))).collect()
}

/// C strides as NumPy gives them to a new array: all zero if it has no elements.
pub fn default_strides(shape: &[usize], itemsize: usize) -> Vec<isize> {
    if shape.contains(&0) {
        return vec![0; shape.len()];
    }
    rustynumpy_core::args::c_strides(shape, itemsize).to_vec()
}

fn bytes_of(json: Option<&Json>, len: usize) -> Result<Vec<u8>, String> {
    let Some(json) = json else { return Ok(vec![0; len]) };
    Ok(base64(json.as_str().ok_or_else(|| bad(json))?))
}

/// Decode a string: JSON text or a list of code points.
pub fn decode_str(json: &Json) -> Result<Vec<u32>, String> {
    if let Some(s) = json.as_str() {
        return Ok(s.chars().map(|c| c as u32).collect());
    }
    let points = json.get("u").and_then(Json::as_array).ok_or_else(|| bad(json))?;
    points.iter().map(|p| p.as_u64().map(|p| p as u32).ok_or_else(|| bad(json))).collect()
}

/// [`decode_str`] for text that is only compared and shown.
pub fn decode_text(json: &Json) -> Result<String, String> {
    if let Some(s) = json.as_str() {
        return Ok(s.to_owned());
    }
    let points = decode_str(json)?;
    // Surrogates cannot be part of a Rust string: escape them as Python's repr does.
    Ok(points
        .iter()
        .map(|&c| char::from_u32(c).map_or(format!("\\u{c:04x}"), |c| c.to_string()))
        .collect())
}

fn decode_strings(json: &Json) -> Result<Vec<Option<Vec<u32>>>, String> {
    let items = json.as_array().ok_or_else(|| bad(json))?;
    items.iter().map(|s| if s.is_null() { Ok(None) } else { decode_str(s).map(Some) }).collect()
}

fn decode_reprs(json: Option<&Json>) -> Result<Vec<String>, String> {
    let Some(json) = json else { return Ok(Vec::new()) };
    let items = json.as_array().ok_or_else(|| bad(json))?;
    items.iter().map(|r| Ok(adapt::unescaped(&decode_text(r)?))).collect()
}

/// A new array with exactly these strides, if some memory order leads to them.
fn own_array(dtype: &DType, shape: &[usize], strides: &[isize]) -> Result<Option<NdArray>, String> {
    if shape.len() != strides.len() {
        return Err("an array needs one stride per axis".to_owned());
    }
    let made = [
        NdArray::zeros_order(shape, dtype, Order::C),
        NdArray::zeros_order(shape, dtype, Order::F),
        // SAFETY: `Block::decode` writes all bytes; references start out as null.
        unsafe { NdArray::uninit_k_order(shape, dtype, &[strides]) },
    ];
    for a in made {
        let a = a.map_err(|e| e.to_string())?;
        if a.strides() == strides {
            return Ok(Some(a));
        }
    }
    Ok(None)
}

impl Block {
    fn decode(json: &Json) -> Result<Block, String> {
        if cfg!(target_endian = "big") {
            return Err("golden arrays need a little-endian machine".to_owned());
        }
        let items = match json.get("d") {
            Some(d) => {
                Some((adapt::decode_dtype(d)?, json["n"].as_u64().ok_or_else(|| bad(json))?))
            }
            None => None,
        };
        let owner = match json.get("own") {
            None => None,
            Some(own) => {
                let (dtype, shape) = (adapt::decode_dtype(&own[0])?, usizes(&own[1])?);
                // Both descriptions have to agree on where the references are.
                let fits = match &items {
                    Some((d, n)) => {
                        adapt::same_dtype(d, &dtype)
                            && shape.iter().try_fold(1, |p: u64, &n| p.checked_mul(n as u64))
                                == Some(*n)
                    }
                    None => !dtype.is_refcounted(),
                };
                if !fits {
                    return Err(bad(json));
                }
                own_array(&dtype, &shape, &isizes(&own[2])?)?
            }
        };
        let lead = json.get("mis").and_then(Json::as_u64).unwrap_or(0) as usize;
        if lead >= 16 || lead != 0 && items.is_some() {
            return Err(bad(json));
        }
        let (storage, bytes) = if let Some((dtype, n)) = &items {
            let owned = match &owner {
                Some(a) => a.clone(),
                None => NdArray::zeros(*n as usize, dtype).map_err(|e| e.to_string())?,
            };
            let bytes = bytes_of(json.get("x"), *n as usize * dtype.itemsize())?;
            (owned.storage().clone(), bytes)
        } else {
            let bytes = bytes_of(json.get("x"), 0)?;
            let storage = match owner.as_ref().filter(|_| lead == 0) {
                Some(a) => a.storage().clone(),
                None => Storage::zeroed(lead + bytes.len()).ok_or("out of memory")?,
            };
            (storage, bytes)
        };
        if storage.nbytes() != lead + bytes.len() {
            return Err(bad(json));
        }
        let mut block = Block {
            len: bytes.len(),
            storage,
            lead,
            items: items.as_ref().map(|(dtype, _)| dtype.clone()),
            owner,
            initial: Snapshot { bytes: Vec::new(), objects: Vec::new(), strings: Vec::new() },
        };
        let is_vstring = block.items.as_ref().is_some_and(|d| d.num() == TypeNum::VString);
        if !is_vstring {
            // SAFETY: the block has exactly this size. Object slots are zero in `bytes`,
            // which is what they hold.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), block.base(), bytes.len()) };
        }
        if let Some(dtype) = &block.items {
            if is_vstring {
                let strings = decode_strings(&json["strs"])?;
                if strings.len() * dtype.itemsize() != block.len {
                    return Err(bad(json));
                }
                for (i, s) in strings.iter().enumerate() {
                    // SAFETY: one zeroed element per string, inside of the block.
                    unsafe {
                        let slot = block.base().add(i * dtype.itemsize());
                        adapt::store_string(slot, s.as_deref())?;
                    }
                }
            } else {
                let values = json["objs"].as_array().ok_or_else(|| bad(json))?;
                let slots = block.slots();
                if values.len() != slots.len() {
                    return Err(bad(json));
                }
                for (value, slot) in values.iter().zip(slots) {
                    let value = Memory::new(&[]).value(value)?;
                    // SAFETY: `slots` lists the object slots, all null, of this block.
                    unsafe { adapt::store_object(block.base().add(slot), &value)? };
                }
            }
        }
        block.initial = block.snapshot()?;
        Ok(block)
    }

    fn base(&self) -> *mut u8 {
        self.storage.as_ptr().wrapping_add(self.lead)
    }

    /// Offsets of all object pointers in the block.
    pub fn slots(&self) -> Vec<usize> {
        let Some(dtype) = self.items.as_ref().filter(|d| d.itemsize() > 0) else {
            return Vec::new();
        };
        let slots = object_slots(dtype);
        let starts = (0..self.len).step_by(dtype.itemsize());
        starts.flat_map(|start| slots.iter().map(move |s| start + s)).collect()
    }

    /// Current contents.
    pub fn snapshot(&self) -> Result<Snapshot, String> {
        let mut out = Snapshot { bytes: Vec::new(), objects: Vec::new(), strings: Vec::new() };
        if let Some(dtype) = self.items.as_ref().filter(|d| d.num() == TypeNum::VString) {
            for start in (0..self.len).step_by(dtype.itemsize()) {
                // SAFETY: `start` is the offset of an element of the block.
                out.strings.push(unsafe { adapt::load_string(self.base().add(start)) });
            }
            return Ok(out);
        }
        out.bytes.resize(self.len, 0);
        // SAFETY: the bytes belong to the storage, which `self` keeps alive.
        unsafe { self.base().copy_to_nonoverlapping(out.bytes.as_mut_ptr(), self.len) };
        for slot in self.slots() {
            // SAFETY: `slot` is the offset of an object pointer in the block.
            out.objects.push(unsafe { adapt::object_repr(self.base().add(slot))? });
            out.bytes[slot..slot + 8].fill(0);
        }
        Ok(out)
    }

    /// Recorded contents after the call.
    pub fn decode_after(&self, json: &Json) -> Result<Snapshot, String> {
        Ok(Snapshot {
            bytes: match json.get("strs") {
                Some(_) => Vec::new(),
                None => bytes_of(json.get("x"), self.len)?,
            },
            objects: decode_reprs(json.get("objs"))?,
            strings: json.get("strs").map_or(Ok(Vec::new()), decode_strings)?,
        })
    }

    /// Does the block contain all elements of `a`, with references exactly where the
    /// dtype of `a` has them?
    fn can_hold(&self, a: &ArrayRecord) -> bool {
        let itemsize = a.dtype.itemsize();
        if a.shape.len() != a.strides.len()
            || a.shape.len() > MAXDIMS
            || checked_nbytes(&a.shape, itemsize).is_err()
        {
            return false;
        }
        if a.shape.contains(&0) || itemsize == 0 {
            return true; // NumPy lets views without elements start anywhere
        }
        let (mut first, mut end) = (a.offset as i128, a.offset as i128 + itemsize as i128);
        for (&n, &s) in a.shape.iter().zip(&a.strides) {
            let reach = (n as i128 - 1) * s as i128;
            first += reach.min(0);
            end += reach.max(0);
        }
        if first < 0 || end > self.len as i128 {
            return false;
        }
        let Some(items) = &self.items else { return !a.dtype.is_refcounted() };
        // Two starts of elements in the same place of an item see the same references.
        let unit = items.itemsize();
        let mut starts: Vec<usize> =
            offsets(&a.shape, &a.strides).iter().map(|&o| (o + a.offset) as usize % unit).collect();
        starts.sort_unstable();
        starts.dedup();
        if items.num() == TypeNum::VString {
            return a.dtype.num() == TypeNum::VString && starts == [0];
        }
        let sorted = |mut slots: Vec<usize>| {
            slots.sort_unstable();
            slots
        };
        let (have, want) = (object_slots(items), sorted(object_slots(&a.dtype)));
        a.dtype.num() != TypeNum::VString
            && itemsize <= unit
            && starts.iter().all(|start| {
                // An element may reach into the next item.
                let seen = have.iter().flat_map(|&s| [s, s + unit]);
                let seen = seen.filter(|&s| s + 8 > *start && s < start + itemsize);
                sorted(seen.map(|s| s.wrapping_sub(*start)).collect()) == want
            })
    }

    /// Offset of `a` in this block if it lives there.
    pub fn offset_of(&self, a: &NdArray) -> Option<isize> {
        let offset = (a.data_ptr() as isize).wrapping_sub(self.base() as isize);
        (0..self.len as isize).contains(&offset).then_some(offset)
    }

    /// Elements that an array at these offsets would have if the block held `contents`.
    pub fn view(
        &self,
        contents: &Snapshot,
        dtype: &DType,
        shape: &[usize],
        offsets: &[isize],
    ) -> Elements {
        let mut out = Elements::empty(dtype, shape);
        let slots = object_slots(dtype);
        let all = if slots.is_empty() { Vec::new() } else { self.slots() };
        for &offset in offsets {
            let offset = offset as usize;
            if dtype.num() == TypeNum::VString {
                out.strings.push(contents.strings[offset / dtype.itemsize()].clone());
                continue;
            }
            out.bytes.extend_from_slice(&contents.bytes[offset..offset + dtype.itemsize()]);
            for slot in &slots {
                let index = all.binary_search(&(offset + slot)).expect("an object slot");
                out.objects.push(contents.objects[index].clone());
            }
        }
        out
    }
}

/// An array argument as recorded.
pub struct ArrayRecord {
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub strides: Vec<isize>,
    pub writeable: bool,
    /// Number of the block, and the offset of the first element in it.
    pub block: usize,
    pub offset: isize,
    own: bool,
}

impl ArrayRecord {
    /// `json` is the inner object of `{"a": ..}`; `None` for arrays outside of blocks.
    pub fn decode(json: &Json) -> Result<Option<ArrayRecord>, String> {
        let Some(block) = json.get("buf") else { return Ok(None) };
        let dtype = adapt::decode_dtype(&json["d"])?;
        let shape = usizes(&json["sh"])?;
        let strides = match json.get("st") {
            Some(st) => isizes(st)?,
            None => default_strides(&shape, dtype.itemsize()),
        };
        Ok(Some(ArrayRecord {
            strides,
            writeable: json.get("ro").is_none(),
            block: block.as_u64().ok_or_else(|| bad(json))? as usize,
            offset: json.get("off").and_then(Json::as_i64).unwrap_or(0) as isize,
            own: json.get("own").is_some(),
            dtype,
            shape,
        }))
    }
}

/// Contents of an array that is stored with its elements: a result, a scalar or an array
/// inside of an object array. Objects are given by their `repr`.
pub fn decode_elements(json: &Json) -> Result<Elements, String> {
    let dtype = adapt::decode_dtype(&json["d"])?;
    let shape = usizes(&json["sh"])?;
    let nbytes = checked_nbytes(&shape, dtype.itemsize()).map_err(|e| e.to_string())?;
    let mut out = Elements::empty(&dtype, &shape);
    if dtype.num() == TypeNum::VString {
        out.strings = decode_strings(&json["strs"])?;
        return if out.strings.len() == out.count() { Ok(out) } else { Err(bad(json)) };
    }
    out.bytes = bytes_of(json.get("x"), nbytes)?;
    out.objects = decode_reprs(json.get("objs"))?;
    if out.bytes.len() != nbytes || out.objects.len() != out.count() * object_slots(&dtype).len() {
        return Err(bad(json));
    }
    Ok(out)
}

impl Memory {
    pub fn new(records: &[Json]) -> Memory {
        Memory {
            records: records.to_vec(),
            blocks: records.iter().map(|_| OnceCell::new()).collect(),
            errors: RefCell::new(vec![None; records.len()]),
        }
    }

    pub fn len(&self) -> usize {
        self.records.len()
    }

    /// The block, if some argument that lives in it has been decoded.
    pub fn used(&self, i: usize) -> Option<&Block> {
        self.blocks[i].get()
    }

    pub fn block(&self, i: usize) -> Result<&Block, String> {
        let cell = self.blocks.get(i).ok_or_else(|| format!("there is no memory block {i}"))?;
        if let Some(block) = cell.get() {
            return Ok(block);
        }
        if let Some(e) = &self.errors.borrow()[i] {
            return Err(e.clone());
        }
        match Block::decode(&self.records[i]) {
            Ok(block) => Ok(cell.get_or_init(|| block)),
            Err(e) => {
                self.errors.borrow_mut()[i] = Some(e.clone());
                Err(e)
            }
        }
    }

    /// Where `a` lives: block number and offset.
    pub fn find(&self, a: &NdArray) -> Option<(usize, isize)> {
        if a.nbytes() == 0 {
            return None;
        }
        (0..self.len()).find_map(|i| Some((i, self.used(i)?.offset_of(a)?)))
    }

    /// Array argument; all arrays of one block share its memory.
    fn array(&self, json: &Json) -> Result<NdArray, String> {
        let Some(a) = ArrayRecord::decode(json)? else { return detached(json) };
        let block = self.block(a.block)?;
        if let Some(owner) = block.owner.as_ref().filter(|_| a.own) {
            let mut out = owner.clone();
            out.set_writeable(a.writeable).map_err(|e| e.to_string())?;
            return Ok(out);
        }
        if !block.can_hold(&a) {
            return Err(format!("array outside of its memory block: {}", bad(json)));
        }
        // SAFETY: just checked that all elements are inside of the block, and that
        // references are seen as what they are. Numbers accept all bytes.
        Ok(unsafe {
            NdArray::from_raw_parts(
                block.storage.clone(),
                block.base().wrapping_offset(a.offset),
                a.dtype,
                a.shape.into(),
                Strides::from_vec(a.strides),
                a.writeable,
            )
        })
    }

    /// Decode any argument.
    pub fn value(&self, json: &Json) -> Result<Value, String> {
        let list = |items: &Json| -> Result<Vec<Value>, String> {
            items.as_array().ok_or_else(|| bad(json))?.iter().map(|v| self.value(v)).collect()
        };
        let object = match json {
            Json::Null => return Ok(Value::None),
            Json::Bool(b) => return Ok(Value::Bool(*b)),
            Json::Number(n) => {
                let int = n.as_i64().map(BigInt::from).or_else(|| n.as_u64().map(BigInt::from));
                return int.map(Value::Int).ok_or_else(|| bad(json));
            }
            Json::String(_) => return decode_str(json).map(Value::Str),
            Json::Array(_) => return list(json).map(Value::List),
            Json::Object(object) => object,
        };
        let has = |key: &str| object.get(key);
        let text = |v: &Json| v.as_str().map(str::to_owned).ok_or_else(|| bad(json));
        Ok(if let Some(a) = has("a") {
            let array = self.array(a)?;
            if a.get("scalar").is_some() { Value::NpScalar(array) } else { Value::Array(array) }
        } else if let Some(f) = has("f") {
            Value::Float(float(f)?)
        } else if let Some(c) = has("c") {
            Value::Complex(c128::new(float(&c[0])?, float(&c[1])?))
        } else if let Some(i) = has("i") {
            Value::Int(text(i)?.parse().map_err(|_| bad(json))?)
        } else if has("u").is_some() {
            Value::Str(decode_str(json)?)
        } else if let Some(b) = has("b") {
            Value::Bytes(base64(&text(b)?))
        } else if let Some(t) = has("t") {
            let items = list(t)?;
            match has("name") {
                None => Value::Tuple(items),
                Some(name) => {
                    let fields = json["fields"].as_array().ok_or_else(|| bad(json))?;
                    let names = fields.iter().map(text).collect::<Result<Vec<_>, _>>()?;
                    Value::Named {
                        name: text(name)?,
                        fields: names.into_iter().zip(items).collect(),
                    }
                }
            }
        } else if let Some(m) = has("m") {
            let items = m.as_array().ok_or_else(|| bad(json))?;
            let pairs = items.iter().map(|kv| Ok((self.value(&kv[0])?, self.value(&kv[1])?)));
            Value::Dict(pairs.collect::<Result<_, String>>()?)
        } else if let Some(s) = has("s") {
            Value::Slice(Box::new([self.value(&s[0])?, self.value(&s[1])?, self.value(&s[2])?]))
        } else if let Some(k) = has("k") {
            match k.as_str() {
                Some("ellipsis") => Value::Ellipsis,
                Some("novalue") => Value::NoValue,
                _ => return Err(bad(json)),
            }
        } else if let Some(d) = has("dtype") {
            Value::DType(adapt::decode_dtype(d)?)
        } else if let Some(t) = has("type") {
            let char = has("char").and_then(Json::as_str).and_then(|c| c.chars().next());
            Value::Type { name: text(t)?, char }
        } else if let Some(u) = has("ufunc") {
            Value::UFunc(text(u)?)
        } else if let Some(d) = has("date") {
            Value::Date(ints(d)?)
        } else if let Some(d) = has("datetime") {
            Value::DateTime(ints(d)?)
        } else if let Some(d) = has("timedelta") {
            Value::TimeDelta(ints(d)?)
        } else {
            return Err(bad(json));
        })
    }
}

fn float(json: &Json) -> Result<f64, String> {
    let bits = json.as_str().and_then(|s| u64::from_str_radix(s, 16).ok());
    bits.map(f64::from_bits).ok_or_else(|| bad(json))
}

fn ints<const N: usize>(json: &Json) -> Result<[i64; N], String> {
    let items: Option<Vec<i64>> =
        json.as_array().and_then(|v| v.iter().map(Json::as_i64).collect());
    items.and_then(|v| v.try_into().ok()).ok_or_else(|| bad(json))
}

/// A scalar or an array that shares no memory with others.
fn detached(json: &Json) -> Result<NdArray, String> {
    let dtype = adapt::decode_dtype(&json["d"])?;
    let shape = usizes(&json["sh"])?;
    // Decoded like a memory block that has only this array.
    let mut record = json.clone();
    record["own"] =
        serde_json::json!([json["d"], json["sh"], default_strides(&shape, dtype.itemsize())]);
    if dtype.is_refcounted() {
        record["n"] = shape.iter().product::<usize>().into();
    } else if let Some(fields) = record.as_object_mut() {
        fields.remove("d");
    }
    let block = Block::decode(&record)?;
    block.owner.ok_or_else(|| format!("cannot reproduce the layout of {}", bad(json)))
}
