//! Loads, stores and shuffles on Python sequences. Python conversions
//! can mutate their input, so copy references first and write back
//! through the sequence protocol only after the operation is complete.

use super::{Call, Kind, Op as O, Register};
use crate::prelude::*;
use pyo3::exceptions::{PyTypeError, PyValueError};

fn minimum(n: usize, given: usize) -> PyResult<()> {
    if given < n {
        return Err(PyValueError::new_err(format!(
            "minimum acceptable size of the required sequence is {n}, given({given})"
        )));
    }
    Ok(())
}

impl<'py> Call<'_, 'py> {
    fn convert(&self, items: &[Obj<'py>], n: usize) -> PyResult<Vec<u64>> {
        minimum(n, items.len())?;
        items.iter().map(|item| self.kind.parse(item)).collect()
    }

    fn sequence(&self, n: usize) -> PyResult<Vec<u64>> {
        let iter = self.args[0].try_iter().map_err(|e| {
            if e.is_instance_of::<PyTypeError>(self.py) {
                PyTypeError::new_err("expected a sequence")
            } else {
                e
            }
        })?;
        let items = iter.collect::<PyResult<Vec<_>>>()?;
        self.convert(&items, n)
    }

    fn write_back(&self, values: &[u64]) -> PyResult<Obj<'py>> {
        let obj = self.args[0].as_ptr();
        // SAFETY: args holds an owned reference for the entire operation.
        if unsafe { ffi::PySequence_Check(obj) } == 0 {
            let number = if matches!(self.kind, Kind::F32 | Kind::F64) {
                "float"
            } else {
                "int"
            };
            return Err(PyTypeError::new_err(format!(
                "a sequence object is required to fill [{number}]"
            )));
        }
        for (i, &value) in values.iter().enumerate() {
            let item = self.kind.scalar(self.py, value)?;
            // SAFETY: both arguments are live and the sequence checks its
            // current bounds again for each assignment.
            if unsafe { ffi::PySequence_SetItem(obj, i as isize, item.as_ptr()) } < 0 {
                return Err(PyErr::fetch(self.py));
            }
        }
        Ok(self.py.None().into_bound(self.py))
    }

    pub(super) fn set(&self) -> PyResult<Obj<'py>> {
        let values = self.convert(self.args, self.lanes())?;
        let start = usize::from(self.op == O::setf);
        self.wrap(self.make(|i| values.get(start + i).copied().unwrap_or(values[0])))
    }

    pub(super) fn lookup(&self) -> PyResult<Obj<'py>> {
        self.check(2)?;
        let (n, kind) = if self.op == O::lut32 {
            (32, Kind::U32)
        } else {
            (16, Kind::U64)
        };
        let table = self.sequence(n)?;
        let indices = self.target.read(&self.args[1], kind)?;
        self.wrap(self.make(|i| table[indices.get(kind, i) as usize & (n - 1)]))
    }

    fn interleaved(&self) -> PyResult<Obj<'py>> {
        let store = self.op == O::storex2;
        self.check(1 + usize::from(store))?;
        let mut values = self.sequence(2 * self.lanes())?;
        if !store {
            return self.pair(
                self.make(|i| values[2 * i]),
                self.make(|i| values[2 * i + 1]),
            );
        }
        let k = self.kind;
        let pair = self.args[1]
            .cast::<PyTuple>()
            .ok()
            .filter(|args| args.len() == 2)
            .ok_or_else(|| {
                PyTypeError::new_err(format!(
                    "a tuple of 2 vector type npyv_{} is required",
                    k.suffix()
                ))
            })?;
        let a = self.target.read(&pair.as_slice()[0], k)?;
        let b = self.target.read(&pair.as_slice()[1], k)?;
        for i in 0..self.lanes() {
            values[2 * i] = a.get(k, i);
            values[2 * i + 1] = b.get(k, i);
        }
        self.write_back(&values)
    }

    pub(super) fn memory(&self) -> PyResult<Obj<'py>> {
        let op = self.op;
        if matches!(op, O::loadx2 | O::storex2) {
            return self.interleaved();
        }
        let k = self.kind;
        let n = self.lanes();
        let store = matches!(
            op,
            O::store
                | O::storea
                | O::stores
                | O::storel
                | O::storeh
                | O::store_till
                | O::store2_till
                | O::storen
                | O::storen_till
                | O::storen2
                | O::storen2_till
        );
        let strided = matches!(
            op,
            O::loadn
                | O::loadn_till
                | O::loadn_tillz
                | O::loadn2
                | O::loadn2_till
                | O::loadn2_tillz
                | O::storen
                | O::storen_till
                | O::storen2
                | O::storen2_till
        );
        let paired = matches!(
            op,
            O::load2_till
                | O::load2_tillz
                | O::loadn2
                | O::loadn2_till
                | O::loadn2_tillz
                | O::store2_till
                | O::storen2
                | O::storen2_till
        );
        let partial = matches!(
            op,
            O::load_till
                | O::load_tillz
                | O::load2_till
                | O::load2_tillz
                | O::loadn_till
                | O::loadn_tillz
                | O::loadn2_till
                | O::loadn2_tillz
                | O::store_till
                | O::store2_till
                | O::storen_till
                | O::storen2_till
        );
        let filled = matches!(
            op,
            O::load_till | O::load2_till | O::loadn_till | O::loadn2_till
        );
        let scale = 1 + usize::from(paired);
        let count_arg = 1 + usize::from(strided);
        let data_arg = count_arg + usize::from(partial);
        self.check(data_arg + usize::from(store) + usize::from(filled) * scale)?;
        let mut values = self.sequence(n)?;
        let stride = if strided {
            Kind::S64.parse(&self.args[1])? as i64
        } else {
            scale as i64
        };
        let count = if partial {
            let count = Kind::U32.parse(&self.args[count_arg])? as usize;
            count.min(n / scale) * scale
        } else if matches!(op, O::loadl | O::storel | O::storeh) {
            n / 2
        } else {
            n
        };
        let mut fill = [0u64; 2];
        if filled {
            for (i, item) in fill[..scale].iter_mut().enumerate() {
                *item = k.parse(&self.args[data_arg + i])?;
            }
        }
        let vector = if store {
            self.read(data_arg)?
        } else {
            Register::ZERO
        };
        let len = values.len();
        if strided {
            let required = u128::from(stride.unsigned_abs()) * (n as u128);
            if required > len as u128 {
                let name = self.name;
                return Err(PyValueError::new_err(format!(
                    "{name}(), according to provided stride {stride}, the minimum acceptable size of the required sequence is {required}, given({len})"
                )));
            }
        }
        // One stride advances a whole pair for the ...2 intrinsics.
        let index = |i: usize| {
            let offset = (i / scale) * stride.unsigned_abs() as usize;
            let base = if stride < 0 {
                len - scale - offset
            } else {
                offset
            };
            base + i % scale
        };
        if store {
            let first = if op == O::storeh { n / 2 } else { 0 };
            for i in 0..count {
                values[index(i)] = vector.get(k, first + i);
            }
            self.write_back(&values)
        } else {
            self.wrap(self.make(|i| {
                if i < count {
                    values[index(i)]
                } else {
                    fill[i % scale]
                }
            }))
        }
    }

    pub(super) fn permute(&self) -> PyResult<Obj<'py>> {
        let k = self.kind;
        let block = 16 / k.bytes();
        if self.op == O::rev64 {
            self.check(1)?;
            let a = self.read(0)?;
            return self.wrap(self.make(|i| a.get(k, i ^ (block / 2 - 1))));
        }
        self.check(1 + block)?;
        let a = self.read(0)?;
        let mut indices = [0; 4];
        for (dest, src) in indices.iter_mut().zip(&self.args[1..]) {
            *dest = Kind::U8.parse(src)? as usize;
        }
        // There are four instruction variants for two 64-bit lanes.
        // An unknown combination selects (0, 0). The 32-bit wrapper
        // chooses each of its four indices independently.
        if block == 2 && indices[..2].iter().any(|&j| j >= 2) {
            indices = [0; 4];
        }
        self.wrap(self.make(|i| {
            let j = indices[i % block];
            a.get(k, i - i % block + if j < block { j } else { 0 })
        }))
    }

    pub(super) fn reorder(&self) -> PyResult<Obj<'py>> {
        self.check(2)?;
        let registers = [self.read(0)?, self.read(1)?];
        let k = self.kind;
        let n = self.lanes();
        let half = n / 2;
        let part = |p: usize| {
            self.make(|i| {
                let j = p * n + i;
                match self.op {
                    O::zip => registers[j % 2].get(k, j / 2),
                    O::unzip => registers[i / half].get(k, (2 * i) % n + p),
                    _ => registers[i / half].get(k, p * half + i % half),
                }
            })
        };
        match self.op {
            O::combinel => self.wrap(part(0)),
            O::combineh => self.wrap(part(1)),
            _ => self.pair(part(0), part(1)),
        }
    }
}
