//! The text of `nditer.debug_print` (`NpyIter_DebugPrint` in `nditer_api.c`).

use std::fmt::{Display, Write};

use super::core::Core;
use super::flags::{ItFlags, OpItFlags};

/// Sizes of NumPy's `NpyIter_InternalOnly`, of the row for the permutation, and of a
/// `NpyIter_TransferInfo` on 64-bit platforms. The iterator here has no such blocks.
const HEADER: usize = 48;
const PERM: usize = 64;
const TRANSFER_INFO: usize = 184;

/// An address like `%p` prints it.
fn addr(p: usize) -> String {
    if p == 0 { "(nil)".to_owned() } else { format!("{p:#x}") }
}

/// Items with a space after each of them.
fn list<T: Display>(items: impl IntoIterator<Item = T>) -> String {
    items.into_iter().fold(String::new(), |mut out, item| {
        let _ = write!(out, "{item} ");
        out
    })
}

const FLAGS: [(ItFlags, &str); 12] = [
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

const OP_FLAGS: [(OpItFlags, &str); 9] = [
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

/// Describe an iterator that is at address `address`. NumPy prints numbers as C `int`s.
pub(super) fn dump(core: &Core, address: usize) -> String {
    let mut out = String::new();
    // Writing to a string cannot fail.
    let _ = write(&mut out, core, address);
    out
}

fn write(out: &mut String, core: &Core, address: usize) -> std::fmt::Result {
    let (ndim, nop) = (core.ndim, core.nop());
    let pointers = |p: &[*mut u8]| list(p[..nop].iter().map(|p| addr(p.addr())));
    let numbers = |n: &[isize]| list(n[..nop].iter().map(|&n| n as i32));
    let has = |flag| core.flags.contains(flag);

    writeln!(out, "\n------ BEGIN ITERATOR DUMP ------")?;
    writeln!(out, "| Iterator Address: {}", addr(address))?;
    let names = FLAGS.iter().filter(|(flag, _)| has(*flag)).map(|(_, name)| name);
    writeln!(out, "| ItFlags: {}", list(names))?;
    writeln!(out, "| NDim: {ndim}")?;
    writeln!(out, "| NOp: {nop}")?;
    if let Some(mask) = core.mask {
        writeln!(out, "| MaskOp: {mask}")?;
    }
    writeln!(out, "| IterSize: {}", core.size as i32)?;
    writeln!(out, "| IterStart: {}", core.start as i32)?;
    writeln!(out, "| IterEnd: {}", core.end as i32)?;
    writeln!(out, "| IterIndex: {}", core.index as i32)?;
    let buffer_size =
        if has(ItFlags::BUFFER) { 8 * (8 + 4 * nop) + TRANSFER_INFO * nop } else { 0 };
    let axis_size = 8 * (3 + nop);
    let rows = 8 * (2 * nop + 4 * (nop + 1)) + (2 * nop).next_multiple_of(8);
    let size = HEADER + PERM + rows + buffer_size + axis_size * ndim.max(1);
    writeln!(out, "| Iterator SizeOf: {size}")?;
    writeln!(out, "| BufferData SizeOf: {buffer_size}")?;
    writeln!(out, "| AxisData SizeOf: {axis_size}")?;
    writeln!(out, "|")?;

    writeln!(out, "| Perm: {}", list(&core.perm))?;
    let dtypes = || core.ops.iter().map(|op| op.dtype());
    writeln!(out, "| DTypes: {}", list(dtypes().map(|d| addr(std::ptr::from_ref(d).addr()))))?;
    writeln!(out, "| DTypes: {}", list(dtypes().map(|d| format!("{d:?}"))))?;
    writeln!(out, "| InitDataPtrs: {}", pointers(&core.reset_ptrs))?;
    writeln!(out, "| BaseOffsets: {}", numbers(&core.base_offsets))?;
    writeln!(out, "| Ptrs: {}", pointers(&core.ptrs))?;
    if has(ItFlags::EXLOOP) || has(ItFlags::BUFFER) {
        writeln!(out, "| User/buffer ptrs: {}", pointers(&core.user_ptrs))?;
    }
    if has(ItFlags::HASINDEX) {
        writeln!(out, "| InitIndex: {}", core.reset_ptrs[nop].addr() as i32)?;
    }
    let arrays = || core.ops.iter().map(|op| op.array());
    writeln!(out, "| Operands: {}", list(arrays().map(|a| addr(std::ptr::from_ref(a).addr()))))?;
    writeln!(out, "| Operand DTypes: {}", list(arrays().map(|a| format!("{:?}", a.dtype()))))?;
    writeln!(out, "| OpItFlags:")?;
    for (i, op) in core.ops.iter().enumerate() {
        let names = OP_FLAGS.iter().filter(|(flag, _)| op.flags.contains(*flag));
        writeln!(out, "|   Flags[{i}]: {}", list(names.map(|(_, name)| name)))?;
    }
    writeln!(out, "|")?;

    if let Some(b) = &core.buffers {
        writeln!(out, "| BufferData:")?;
        writeln!(out, "|   BufferSize: {}", b.capacity as i32)?;
        writeln!(out, "|   Size: {}", b.size as i32)?;
        writeln!(out, "|   BufIterEnd: {}", b.end as i32)?;
        writeln!(out, "|   BUFFER CoreSize: {}", b.core_size as i32)?;
        if has(ItFlags::REDUCE) {
            writeln!(out, "|   REDUCE Pos: {}", b.reduce_pos as i32)?;
            writeln!(out, "|   REDUCE OuterSize: {}", b.outer_size as i32)?;
            writeln!(out, "|   REDUCE OuterDim: {}", b.outer_dim)?;
        }
        writeln!(out, "|   Strides: {}", numbers(&b.strides))?;
        if has(ItFlags::EXLOOP) {
            writeln!(out, "|   Fixed Strides: {}", numbers(&b.strides))?;
        }
        if has(ItFlags::REDUCE) {
            writeln!(out, "|   REDUCE Outer Strides: {}", numbers(&b.outer_strides))?;
            writeln!(out, "|   REDUCE Outer Ptrs: {}", pointers(&b.outer_ptrs))?;
        }
        // A conversion here is an object, not a function and its data.
        let casts = |write: bool| {
            list(b.ops.iter().map(|op| {
                let cast = if write { &op.write } else { &op.read };
                addr(cast.as_ref().map_or(0, |c| std::ptr::from_ref(c).addr()))
            }))
        };
        let nothing = list(vec!["(nil)"; nop]);
        writeln!(out, "|   ReadTransferFn: {}", casts(false))?;
        writeln!(out, "|   ReadTransferData: {nothing}")?;
        writeln!(out, "|   WriteTransferFn: {}", casts(true))?;
        writeln!(out, "|   WriteTransferData: {nothing}")?;
        let buffers = b.ops.iter().map(|op| op.storage.as_ref().map_or(0, |s| s.as_ptr().addr()));
        writeln!(out, "|   Buffers: {}", list(buffers.map(addr)))?;
        writeln!(out, "|")?;
    }

    for (d, axis) in core.axes[..ndim].iter().enumerate() {
        writeln!(out, "| AxisData[{d}]:")?;
        writeln!(out, "|   Shape: {}", axis.len as i32)?;
        writeln!(out, "|   Index: {}", axis.index as i32)?;
        writeln!(out, "|   Strides: {}", numbers(core.axis_strides(d)))?;
        if has(ItFlags::HASINDEX) {
            writeln!(out, "|   Index Stride: {}", core.stride(d, nop) as i32)?;
            writeln!(out, "|   Index Value: {}", core.ptrs[nop].addr() as i32)?;
        }
    }
    writeln!(out, "------- END ITERATOR DUMP -------")
}
