//! A description of the iterator's state for debugging (`NpyIter_DebugPrint` in
//! `nditer_api.c`).

use super::NdIter;
use super::buffers::Buffers;
use super::state::{ItFlags, OpItFlags, State, axis_words};
use crate::transfer::Transfer;
use std::fmt::{Display, Write};
use std::sync::Arc;

/// A pointer as C's `%p` prints it.
struct Address(usize);

impl Address {
    fn of<T>(object: &T) -> Address {
        Address(std::ptr::from_ref(object).addr())
    }

    fn of_transfer(transfer: &Option<Arc<dyn Transfer>>) -> Address {
        Address(
            transfer
                .as_ref()
                .map_or(0, |transfer| Arc::as_ptr(transfer).addr()),
        )
    }
}

impl Display for Address {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.0 == 0 {
            f.write_str("(nil)")
        } else {
            write!(f, "{:#x}", self.0)
        }
    }
}

const FLAG_NAMES: [(ItFlags, &str); 12] = [
    (ItFlags::IDENTPERM, "IDENTPERM"),
    (ItFlags::NEGPERM, "NEGPERM"),
    (ItFlags::HASINDEX, "HASINDEX"),
    (ItFlags::HASMULTIINDEX, "HASMULTIINDEX"),
    (ItFlags::FORCEDORDER, "FORCEDORDER"),
    (ItFlags::EXLOOP, "EXLOOP"),
    (ItFlags::RANGE, "RANGE"),
    (ItFlags::BUFFER, "BUFFER"),
    (ItFlags::GROWINNER, "GROWINNER"),
    (ItFlags::ONEITERATION, "ONEITERATION"),
    (ItFlags::DELAYBUF, "DELAYBUF"),
    (ItFlags::REDUCE, "REDUCE"),
];

const OP_FLAG_NAMES: [(OpItFlags, &str); 9] = [
    (OpItFlags::READ, "READ"),
    (OpItFlags::WRITE, "WRITE"),
    (OpItFlags::CAST, "CAST"),
    (OpItFlags::BUFNEVER, "BUFNEVER"),
    (OpItFlags::REDUCE, "REDUCE"),
    (OpItFlags::VIRTUAL, "VIRTUAL"),
    (OpItFlags::WRITEMASKED, "WRITEMASKED"),
    (OpItFlags::BUF_SINGLESTRIDE, "BUF_SINGLESTRIDE"),
    (OpItFlags::CONTIG, "CONTIG"),
];

/// Every item followed by a space.
fn spaced<T: Display>(items: impl IntoIterator<Item = T>) -> String {
    items.into_iter().fold(String::new(), |mut line, item| {
        let _ = write!(line, "{item} ");
        line
    })
}

impl NdIter {
    /// Describes the iterator in the format of `NpyIter_DebugPrint`, which
    /// `np.nditer.debug_print` writes to the standard output of the process. The
    /// sizes of structures are those of this implementation.
    pub fn debug_string(&self) -> String {
        let mut out = String::new();
        // Writing into a string does not fail.
        let _ = self.state.write_debug(&mut out);
        out
    }
}

impl State {
    fn write_debug(&self, out: &mut String) -> std::fmt::Result {
        let itflags = self.itflags;
        let flag_names = FLAG_NAMES
            .iter()
            .filter(|(flag, _)| itflags.contains(*flag))
            .map(|(_, name)| name);
        writeln!(out, "\n------ BEGIN ITERATOR DUMP ------")?;
        writeln!(out, "| Iterator Address: {}", Address::of(self))?;
        writeln!(out, "| ItFlags: {}", spaced(flag_names))?;
        writeln!(out, "| NDim: {}", self.ndim)?;
        writeln!(out, "| NOp: {}", self.nop)?;
        if let Some(maskop) = self.maskop {
            writeln!(out, "| MaskOp: {maskop}")?;
        }
        // NumPy prints most numbers as C ints.
        writeln!(out, "| IterSize: {}", self.itersize as i32)?;
        writeln!(out, "| IterStart: {}", self.iterstart as i32)?;
        writeln!(out, "| IterEnd: {}", self.iterend as i32)?;
        writeln!(out, "| IterIndex: {}", self.iterindex as i32)?;
        writeln!(out, "| Iterator SizeOf: {}", size_of::<State>())?;
        writeln!(
            out,
            "| BufferData SizeOf: {}",
            self.buffers.as_ref().map_or(0, |_| size_of::<Buffers>())
        )?;
        writeln!(
            out,
            "| AxisData SizeOf: {}",
            axis_words(self.nop) * size_of::<isize>()
        )?;
        writeln!(out, "|")?;

        writeln!(out, "| Perm: {}", spaced(&self.perm))?;
        writeln!(
            out,
            "| DTypes: {}",
            spaced(self.dtypes.iter().map(Address::of))
        )?;
        writeln!(
            out,
            "| DTypes: {}",
            spaced(self.dtypes.iter().map(|dtype| format!("{dtype:?}")))
        )?;
        let nop = self.nop;
        let pointers = |ptrs: &[*mut u8]| spaced(ptrs[..nop].iter().map(|ptr| Address(ptr.addr())));
        let ints = |values: &[isize]| spaced(values[..nop].iter().map(|&value| value as i32));
        writeln!(out, "| InitDataPtrs: {}", pointers(&self.reset_ptrs))?;
        writeln!(out, "| BaseOffsets: {}", ints(&self.base_offsets))?;
        writeln!(out, "| Ptrs: {}", pointers(&self.data_ptrs))?;
        if itflags.intersects(ItFlags::EXLOOP | ItFlags::BUFFER) {
            writeln!(out, "| User/buffer ptrs: {}", pointers(self.user_ptrs()))?;
        }
        if itflags.contains(ItFlags::HASINDEX) {
            writeln!(out, "| InitIndex: {}", self.reset_ptrs[nop].addr() as i32)?;
        }
        writeln!(
            out,
            "| Operands: {}",
            spaced(self.arrays().map(Address::of))
        )?;
        writeln!(
            out,
            "| Operand DTypes: {}",
            spaced(self.arrays().map(|array| format!("{:?}", array.dtype)))
        )?;
        writeln!(out, "| OpItFlags:")?;
        for (iop, itflags) in self.op_itflags.iter().enumerate() {
            let names = OP_FLAG_NAMES
                .iter()
                .filter(|(flag, _)| itflags.contains(*flag))
                .map(|(_, name)| name);
            writeln!(out, "|   Flags[{iop}]: {}", spaced(names))?;
        }
        writeln!(out, "|")?;

        if let Some(buffers) = &self.buffers {
            let is_reduction = itflags.contains(ItFlags::REDUCE);
            writeln!(out, "| BufferData:")?;
            writeln!(out, "|   BufferSize: {}", buffers.capacity as i32)?;
            writeln!(out, "|   Size: {}", buffers.size as i32)?;
            writeln!(out, "|   BufIterEnd: {}", buffers.iterend as i32)?;
            writeln!(out, "|   BUFFER CoreSize: {}", buffers.core_size as i32)?;
            if is_reduction {
                writeln!(out, "|   REDUCE Pos: {}", buffers.reduce_pos as i32)?;
                writeln!(out, "|   REDUCE OuterSize: {}", buffers.outer_size as i32)?;
                writeln!(out, "|   REDUCE OuterDim: {}", buffers.outer_axis)?;
            }
            writeln!(out, "|   Strides: {}", ints(&buffers.strides))?;
            if itflags.contains(ItFlags::EXLOOP) {
                writeln!(out, "|   Fixed Strides: {}", ints(&buffers.strides))?;
            }
            let ops = &buffers.ops;
            if is_reduction {
                let strides = spaced(ops.iter().map(|op| op.outer_stride as i32));
                writeln!(out, "|   REDUCE Outer Strides: {strides}")?;
                let ptrs = spaced(ops.iter().map(|op| Address(op.outer_ptr.addr())));
                writeln!(out, "|   REDUCE Outer Ptrs: {ptrs}")?;
            }
            // A transfer is a single object here, without separate data.
            let nothing = spaced(ops.iter().map(|_| Address(0)));
            let read = spaced(ops.iter().map(|op| Address::of_transfer(&op.read)));
            writeln!(out, "|   ReadTransferFn: {read}")?;
            writeln!(out, "|   ReadTransferData: {nothing}")?;
            let write = spaced(ops.iter().map(|op| Address::of_transfer(&op.write)));
            writeln!(out, "|   WriteTransferFn: {write}")?;
            writeln!(out, "|   WriteTransferData: {nothing}")?;
            let memory = spaced(ops.iter().map(|op| Address(op.buffer().addr())));
            writeln!(out, "|   Buffers: {memory}")?;
            writeln!(out, "|")?;
        }

        for axis in 0..self.ndim {
            writeln!(out, "| AxisData[{axis}]:")?;
            writeln!(out, "|   Shape: {}", self.axes.shape(axis) as i32)?;
            writeln!(out, "|   Index: {}", self.axes.index(axis) as i32)?;
            writeln!(out, "|   Strides: {}", ints(self.axes.strides(axis)))?;
            if itflags.contains(ItFlags::HASINDEX) {
                writeln!(
                    out,
                    "|   Index Stride: {}",
                    self.axes.strides(axis)[nop] as i32
                )?;
                writeln!(
                    out,
                    "|   Index Value: {}",
                    self.data_ptrs[nop].addr() as i32
                )?;
            }
        }
        writeln!(out, "------- END ITERATOR DUMP -------")
    }
}
