//! Iterators that are moved at random. What they have to do follows from their
//! contract here, not from NumPy, which uses the wrong memory in some of the cases.

use super::*;
use crate::overlap::offset_bounds;
use std::ops::Range;

/// A sequence of numbers that looks random (SplitMix64).
struct Random(u64);

impl Random {
    fn below(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) % n as u64) as usize
    }

    fn chance(&mut self, percent: usize) -> bool {
        self.below(100) < percent
    }

    fn pick<T: Clone>(&mut self, items: &[T]) -> T {
        items[self.below(items.len())].clone()
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Numbers,
    /// Strings that are cast to years since 1970. A few of them are no numbers.
    Years,
    /// Says which elements of the other operands may be written.
    Mask,
}

/// An operand and what its elements should be.
struct Operand {
    kind: Kind,
    writes: bool,
    /// Two arrays with the same layout, of which the operand can be a part, and
    /// their elements. NaN stands for those that cannot be cast.
    bases: [Allocated; 2],
    contents: [Vec<f64>; 2],
    /// The part of the first one.
    array: RawArray,
}

impl Operand {
    /// An operand that can be broadcast to `shape`.
    fn random(random: &mut Random, kind: Kind, shape: &[isize]) -> Operand {
        let ndim = shape.len();
        let shape: Vec<isize> = shape
            .iter()
            .map(|&n| if random.chance(25) { 1 } else { n })
            .collect();
        // Some axes take every other element only.
        let steps: Vec<isize> = shape.iter().map(|_| random.pick(&[1, 1, 1, 2])).collect();
        // Axis `axes[i]` of the base becomes axis `i`.
        let mut axes: Vec<usize> = (0..ndim).collect();
        if random.chance(40) {
            for i in (1..ndim).rev() {
                axes.swap(i, random.below(i + 1));
            }
        }
        let mut base_shape = vec![0; ndim];
        for i in 0..ndim {
            base_shape[axes[i]] = shape[i] * steps[i];
        }
        let dtype = match kind {
            Kind::Numbers => random.pick(&["i2", "i4", ">i4", "i8", "f4", ">f8", "f8"]),
            Kind::Years => "S4",
            Kind::Mask => "?",
        };
        let contents = [(); 2].map(|()| {
            let element = |_| match kind {
                Kind::Numbers => random.below(1000) as f64,
                Kind::Years if random.chance(3) => f64::NAN,
                Kind::Years => random.below(1000) as f64,
                Kind::Mask => random.below(2) as f64,
            };
            (0..product(&base_shape)).map(element).collect()
        });
        let bases = contents.each_ref().map(|contents: &Vec<f64>| {
            let base = zeros(&base_shape, dtype);
            for (i, &value) in contents.iter().enumerate() {
                let data = base.data.wrapping_add(i * base.itemsize());
                let element = RawArray::new(data, &[], &[], base.dtype.clone(), true);
                match kind {
                    Kind::Years if value.is_nan() => copy_text(&element, "x"),
                    Kind::Years => copy_text(&element, &format!("{}", 1970 + value as i64)),
                    _ => store(&element, value),
                }
            }
            base
        });
        let mut array = bases[0].transpose(&axes);
        for axis in 0..ndim {
            array = slice(&array, axis, 0, shape[axis], steps[axis]);
            if random.chance(20) {
                array = reverse(&array, axis);
            }
        }
        while array.shape.first() == Some(&1) && random.chance(50) {
            let (shape, strides) = (&array.shape[1..], &array.strides[1..]);
            array = RawArray::new(array.data, shape, strides, array.dtype.clone(), true);
        }
        Operand {
            kind,
            writes: kind == Kind::Numbers && random.chance(40),
            bases,
            contents,
            array,
        }
    }

    fn access(&self) -> OpFlags {
        if self.writes { RW } else { R }
    }
}

fn copy_text(element: &RawArray, text: &str) {
    // SAFETY: the element has room for four bytes.
    unsafe { element.data.copy_from(text.as_ptr(), text.len()) };
}

fn store(element: &RawArray, mut value: f64) {
    let data = std::ptr::from_mut(&mut value).cast();
    let value = RawArray::contiguous(data, &[], DType::of::<f64>(), false);
    // SAFETY: the caller has made sure that the element is there.
    unsafe { assign_array(element, &value, None, Casting::Unsafe).unwrap() };
}

/// One step of the iteration.
struct Position {
    multi_index: Dims,
    /// The flat index in C order and in Fortran order.
    flat_index: [isize; 2],
    /// The element of each operand, as the position in its base.
    elements: Vec<usize>,
}

/// Finds out what is visited in which order from an iterator that does nothing
/// special.
fn find_positions(operands: &[Operand], order: Order) -> Vec<Position> {
    let ops: Vec<_> = operands.iter().map(|o| op(&o.array, o.access())).collect();
    let flags = IterFlags::REDUCE_OK | IterFlags::MULTI_INDEX;
    let mut it = build(&ops, flags, order, IterOptions::default()).unwrap();
    let shape = it.shape();
    walk(&mut it, |it| {
        let multi_index = it.multi_index().unwrap();
        let axes = || shape.iter().zip(&multi_index);
        let flat = |sum: isize, (n, i): (&isize, &isize)| sum * n + i;
        let element = |(ptr, operand): (&*mut u8, &Operand)| {
            let base = &operand.bases[0];
            (ptr.addr() - base.data.addr()) / base.itemsize()
        };
        Position {
            flat_index: [axes().fold(0, flat), axes().rev().fold(0, flat)],
            multi_index,
            elements: it.data_ptrs().iter().zip(operands).map(element).collect(),
        }
    })
}

/// The memory of an array.
fn memory(array: &RawArray) -> Range<usize> {
    let (low, high) = offset_bounds(&array.shape, &array.strides, array.itemsize());
    let start = array.data.addr();
    start.wrapping_add_signed(low)..start.wrapping_add_signed(high)
}

/// The buffer of an operand, if it has one.
fn buffer(it: &NdIter, i: usize) -> Range<usize> {
    let buffers = it.state.buffers.as_ref();
    let memory = buffers.and_then(|buffers| buffers.ops[i].memory.as_ref());
    memory.map_or(0..0, |memory| {
        let start = memory.as_ptr().addr();
        start..start + memory.size()
    })
}

/// The elements at the current position, as arrays without dimensions. Checks that
/// they are in the memory of the operand or its buffer.
fn current(it: &NdIter, operands: &[Operand], i: usize) -> Vec<RawArray> {
    let (n, stride) = match it.has_external_loop() {
        true => (it.inner_size(), it.inner_strides()[i]),
        false => (1, 0),
    };
    let own = match it.operand_kind(i) {
        OperandKind::Original => operands[i].bases.each_ref().map(|base| memory(base)),
        _ => [memory(it.operand(i).unwrap()), 0..0],
    };
    let places = [buffer(it, i), own[0].clone(), own[1].clone()];
    let dtype = &it.dtypes()[i];
    let element = |k: isize| {
        let data = it.data_ptrs()[i].wrapping_offset(k * stride);
        let last = data.addr() + dtype.itemsize() - 1;
        let is_inside =
            |memory: &Range<usize>| memory.contains(&data.addr()) && memory.contains(&last);
        assert!(places.iter().any(is_inside), "wrong memory");
        RawArray::new(data, &[], &[], dtype.clone(), true)
    };
    (0..n).map(element).collect()
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Place {
    At(usize),
    /// The range has no elements.
    Nowhere,
    /// The iterator has reached the end of the range. It must be moved before it is
    /// used again.
    End,
    /// A cast has failed.
    Unknown,
}

struct Walk {
    it: NdIter,
    operands: Vec<Operand>,
    positions: Vec<Position>,
    /// Which bases the operands belong to at present.
    base: usize,
    /// Where the iterator should be.
    place: Place,
    has_written: bool,
    /// The order of the flat index, if there is one: 0 for C, 1 for Fortran.
    index_order: usize,
}

impl Walk {
    /// `None` if there would be several values of the mask for the same element.
    fn new(random: &mut Random) -> Option<Walk> {
        let is_buffered = random.chance(75);
        let mode = if is_buffered { random.below(4) } else { 3 };
        let has_mask = random.chance(15);
        let ndim = random.below(4);
        let shape: Vec<isize> = (0..ndim).map(|_| random.pick(&[1, 2, 3, 4, 5])).collect();
        let nop = 1 + random.below(3) + has_mask as usize;
        let mut operands: Vec<_> = (0..nop)
            .map(|i| {
                let kind = match mode {
                    _ if has_mask && i == 0 => Kind::Mask,
                    0 if random.chance(60) => Kind::Years,
                    _ => Kind::Numbers,
                };
                Operand::random(random, kind, &shape)
            })
            .collect();
        if has_mask {
            operands[1] = Operand {
                writes: true,
                ..Operand::random(random, Kind::Numbers, &shape)
            };
        }
        if operands.iter().any(|operand| operand.kind == Kind::Years) {
            // It would be hard to tell what is written in spite of an error.
            if has_mask {
                return None;
            }
            operands
                .iter_mut()
                .for_each(|operand| operand.writes = false);
        }
        let order = random.pick(&[Order::Keep, Order::Keep, Order::C, Order::F]);
        let positions = find_positions(&operands, order);

        let mut flags = IterFlags::REDUCE_OK;
        flags.set(IterFlags::BUFFERED, is_buffered);
        for (flag, percent) in [
            (IterFlags::RANGED, 60),
            (IterFlags::MULTI_INDEX, 30),
            (IterFlags::GROWINNER, 25),
            (IterFlags::DELAY_BUFALLOC, 20),
        ] {
            flags.set(flag, random.chance(percent));
        }
        let none = IterFlags::NONE;
        flags |= random.pick(&[none, none, none, IterFlags::C_INDEX, IterFlags::F_INDEX]);
        let is_tracking = IterFlags::MULTI_INDEX | IterFlags::C_INDEX | IterFlags::F_INDEX;
        if !flags.intersects(is_tracking)
            && (is_buffered || !flags.contains(IterFlags::RANGED))
            && random.chance(40)
        {
            flags |= IterFlags::EXTERNAL_LOOP;
        }
        let make_op = |operand: &Operand| {
            let mut op = op(&operand.array, operand.access());
            if has_mask && operand.writes {
                op.flags |= OpFlags::WRITEMASKED;
            }
            if is_buffered && random.chance(20) {
                op.flags |= random.pick(&[OpFlags::CONTIG, OpFlags::NBO]);
            }
            let makes_copies = !is_buffered && random.chance(30);
            if makes_copies {
                op.flags |= if operand.writes {
                    OpFlags::UPDATEIFCOPY
                } else {
                    OpFlags::COPY
                };
            }
            match operand.kind {
                Kind::Mask => op.flags |= OpFlags::ARRAYMASK,
                Kind::Years => op.dtype = Some(dt("M8[Y]")),
                Kind::Numbers if is_buffered || makes_copies => {
                    let dtypes = [None, None, Some("f8"), Some("i8"), Some("i4"), Some(">f4")];
                    op.dtype = random.pick(&dtypes).map(dt);
                }
                Kind::Numbers => {}
            }
            op
        };
        let ops: Vec<_> = operands.iter().map(make_op).collect();
        let options = with_buffer(random.pick(&[1, 2, 3, 4, 5, 7, 16, 0]));
        // SAFETY: the operands stay until the end.
        let it = unsafe { NdIter::new(&ops, flags, order, Casting::Unsafe, options) };
        let it = match it {
            Ok(it) => it,
            Err(error) if is_cast_error(&error) => return None,
            Err(error) => {
                assert!(has_mask, "{}", error.message());
                return None;
            }
        };
        Some(Walk {
            it,
            operands,
            positions,
            base: 0,
            place: Place::At(0),
            has_written: false,
            index_order: flags.contains(IterFlags::F_INDEX) as usize,
        })
    }

    fn has_range(&self) -> bool {
        self.it.state.itflags.contains(ItFlags::RANGE)
    }

    /// What something returned that is only possible in some cases, and puts the
    /// iterator to a place, or to the start of the range.
    fn moved(&mut self, result: Result<()>, is_possible: bool, place: Option<Place>) {
        match result {
            Ok(()) => {
                assert!(is_possible);
                let (start, end) = self.it.iter_index_range();
                let first = match start < end {
                    true => Place::At(start as usize),
                    false => Place::Nowhere,
                };
                self.place = place.unwrap_or(first);
            }
            Err(error) if is_cast_error(&error) => self.place = Place::Unknown,
            Err(error) => assert!(!is_possible, "{}", error.message()),
        }
    }

    /// Does something with the iterator, and says what.
    fn step(&mut self, random: &mut Random) -> String {
        let to = random.below(self.positions.len());
        match random.below(17) {
            0..=5 => self.advance(),
            6 => {
                let result = self.it.reset();
                self.moved(result, true, None);
                "reset".to_owned()
            }
            7 | 8 => self.go_to(random, to),
            9 => {
                let start = random.below(self.positions.len() + 1);
                let end = start + random.below(self.positions.len() + 1 - start);
                let result = self
                    .it
                    .reset_to_iter_index_range(start as isize, end as isize);
                self.moved(result, self.has_range(), None);
                format!("reset_to_iter_index_range({start}, {end})")
            }
            10 => {
                let result = self.it.remove_multi_index();
                self.moved(result, true, None);
                "remove_multi_index()".to_owned()
            }
            11 | 12 => {
                let is_possible = !self.it.has_multi_index()
                    && !self.it.has_index()
                    && (self.it.is_buffered() || !self.has_range() || !self.it.has_external_loop());
                let result = self.it.enable_external_loop();
                self.moved(result, is_possible, None);
                "enable_external_loop()".to_owned()
            }
            13 => self.remove_axis(random),
            14 => self.replace_bases(),
            _ => self.copy(),
        }
    }

    /// Moves to a position, which is described in one of three ways.
    fn go_to(&mut self, random: &mut Random, to: usize) -> String {
        let it = &mut self.it;
        let (start, end) = it.iter_index_range();
        let is_possible = !it.has_external_loop() && (start..end).contains(&(to as isize));
        let position = &self.positions[to];
        let (result, is_possible, call) = match random.below(3) {
            0 => (
                it.goto_iter_index(to as isize),
                is_possible,
                format!("goto_iter_index({to})"),
            ),
            1 => (
                it.goto_multi_index(&position.multi_index),
                is_possible && it.has_multi_index() && !it.is_buffered(),
                format!("goto_multi_index({:?})", position.multi_index),
            ),
            _ => (
                it.goto_index(position.flat_index[self.index_order]),
                is_possible && it.has_index() && !it.is_buffered(),
                format!("goto_index({})", position.flat_index[self.index_order]),
            ),
        };
        if is_possible || result.is_ok() {
            self.moved(result, is_possible, Some(Place::At(to)));
        }
        call
    }

    fn advance(&mut self) -> String {
        if self.it.has_delayed_buffers() || self.it.check_iterable().is_err() {
            assert!(self.it.iternext().is_err());
            return "iternext()".to_owned();
        }
        let (_, end) = self.it.iter_index_range();
        let next = match self.place {
            Place::At(position) if self.it.has_external_loop() => {
                position + self.it.inner_size() as usize
            }
            Place::At(position) => position + 1,
            // Something may come now, or nothing.
            Place::Unknown => 0,
            Place::Nowhere | Place::End => return "nothing".to_owned(),
        };
        if let Place::At(position) = self.place {
            assert!(position < next && next <= end as usize);
        }
        match self.it.iternext() {
            Ok(is_more) => {
                if let Place::At(_) = self.place {
                    assert_eq!(is_more, next < end as usize);
                    self.place = Place::At(next);
                }
                if !is_more {
                    self.place = Place::End;
                }
            }
            Err(error) => {
                assert!(is_cast_error(&error), "{}", error.message());
                self.place = Place::Unknown;
            }
        }
        "iternext()".to_owned()
    }

    fn remove_axis(&mut self, random: &mut Random) -> String {
        let ndim = self.positions[0].multi_index.len();
        let axis = random.below(ndim + 1);
        let is_possible = axis < ndim
            && self.it.has_multi_index()
            && !self.it.has_index()
            && !self.it.is_buffered();
        let result = self.it.remove_axis(axis);
        self.moved(result, is_possible, None);
        if is_possible {
            self.positions
                .retain(|position| position.multi_index[axis] == 0);
            for position in &mut self.positions {
                position.multi_index.remove(axis);
            }
        }
        format!("remove_axis({axis})")
    }

    /// Goes on with the other base of every operand.
    fn replace_bases(&mut self) -> String {
        let kinds = (0..self.operands.len()).map(|i| self.it.operand_kind(i));
        if kinds.into_iter().all(|kind| kind == OperandKind::Original) {
            self.base = 1 - self.base;
            let pointer = |operand: &Operand| {
                let offset = operand.array.data.addr() - operand.bases[0].data.addr();
                operand.bases[self.base].data.wrapping_add(offset)
            };
            let pointers: Vec<_> = self.operands.iter().map(pointer).collect();
            // SAFETY: the bases have the same layout.
            let result = unsafe { self.it.reset_base_pointers(&pointers) };
            self.moved(result, true, None);
        }
        format!("reset_base_pointers({})", self.base)
    }

    fn copy(&mut self) -> String {
        // The end is no place to go on from, and temporary copies of operands would
        // be shared.
        let has_write_back = (0..self.it.nop()).any(|i| self.it.has_write_back(i));
        if self.place != Place::End && !has_write_back {
            match self.it.try_clone() {
                Ok(copy) if !self.has_written && self.place != Place::Unknown => self.it = copy,
                Ok(copy) if !copy.has_delayed_buffers() => {
                    // It does not know what is in the buffers of the original only.
                    for i in 0..copy.nop() {
                        current(&copy, &self.operands, i);
                    }
                }
                Ok(_) => {}
                Err(error) => assert!(is_cast_error(&error), "{}", error.message()),
            }
        }
        "try_clone()".to_owned()
    }

    /// Whether the elements of an operand at this position are not to be written.
    fn is_masked(&self, i: usize, position: usize) -> bool {
        let mask = &self.operands[0];
        mask.kind == Kind::Mask
            && self.operands[i].writes
            && mask.contents[self.base][self.positions[position].elements[0]] == 0.0
    }

    fn check(&self) {
        if self.it.has_delayed_buffers() || self.place == Place::End {
            return;
        }
        let elements: Vec<_> = (0..self.operands.len())
            .map(|i| current(&self.it, &self.operands, i))
            .collect();
        self.check_views();
        let Place::At(at) = self.place else {
            return;
        };
        assert_eq!(self.it.iter_index(), at as isize);
        if !self.it.is_buffered() {
            let position = &self.positions[at];
            if self.it.has_multi_index() {
                assert_eq!(self.it.multi_index().unwrap(), position.multi_index);
            }
            if let Some(index) = self.it.index() {
                assert_eq!(index, position.flat_index[self.index_order]);
            }
        }
        for (i, (elements, operand)) in elements.iter().zip(&self.operands).enumerate() {
            for (k, element) in elements.iter().enumerate() {
                let expected = operand.contents[self.base][self.positions[at + k].elements[i]];
                if !self.is_masked(i, at + k) {
                    assert_eq!(read(element), [expected], "operand {i}, element {k}");
                }
            }
            if self.it.has_external_loop() && operand.writes {
                let element = |position: &Position| position.elements[i];
                let now = element(&self.positions[at]);
                let was_there = self.positions[..at].iter().any(|p| element(p) == now);
                assert_eq!(self.it.is_first_visit(i), !was_there, "operand {i}");
            }
        }
    }

    /// Without buffers there are arrays with all elements in the order of iteration.
    fn check_views(&self) {
        if self.it.is_buffered() || self.positions.len() > 30 {
            return;
        }
        for (i, operand) in self.operands.iter().enumerate() {
            let contents = &operand.contents[self.base];
            let expected: Vec<_> = self
                .positions
                .iter()
                .map(|position| contents[position.elements[i]])
                .collect();
            assert_eq!(read(&self.it.iter_view(i).unwrap()), expected, "view {i}");
        }
    }

    /// Writes to the current elements.
    fn write(&mut self, random: &mut Random) {
        let Place::At(at) = self.place else {
            return;
        };
        if self.it.has_delayed_buffers() {
            return;
        }
        for i in 0..self.operands.len() {
            if !self.operands[i].writes || random.chance(50) {
                continue;
            }
            self.has_written = true;
            let elements = current(&self.it, &self.operands, i);
            for (k, element) in elements.iter().enumerate() {
                let value = random.below(1000) as f64;
                if !self.is_masked(i, at + k) {
                    let position = self.positions[at + k].elements[i];
                    self.operands[i].contents[self.base][position] = value;
                } else if !buffer(&self.it, i).contains(&element.data.addr()) {
                    // Only buffers are written back according to the mask.
                    continue;
                }
                store(element, value);
            }
        }
    }
}

fn is_cast_error(error: &Error) -> bool {
    error.message() == "Error parsing datetime string \"x\" at position 0"
}

#[test]
fn elements_at_every_position() {
    let mut random = Random(1);
    for round in 0..5000 {
        let Some(mut walk) = Walk::new(&mut random) else {
            continue;
        };
        let mut steps = Vec::new();
        for _ in 0..random.below(25) {
            let checked = std::panic::AssertUnwindSafe(|| {
                walk.check();
                walk.write(&mut random);
                walk.step(&mut random)
            });
            match std::panic::catch_unwind(checked) {
                Ok(step) => steps.push(step),
                Err(_) => {
                    let state = walk.it.debug_string();
                    panic!("round {round}, place {:?}: {steps:?}\n{state}", walk.place)
                }
            }
        }
        walk.it.close().unwrap();
        for operand in walk.operands {
            if operand.kind == Kind::Numbers {
                for (base, contents) in operand.bases.iter().zip(operand.contents) {
                    assert_eq!(read(base), contents, "round {round}: {steps:?}");
                }
            }
        }
    }
}

/// NumPy 2.5.3 hands out memory behind the array or the buffer here.
#[test]
fn external_loops_stay_in_the_range() {
    let a = arange(&[6], "i8");
    let mut it = iter(&[op(&a, R)], IterFlags::RANGED);
    it.reset_to_iter_index_range(2, 5).unwrap();
    it.enable_external_loop().unwrap();
    assert_eq!(chunks(&mut it), [[2., 3., 4.]]);

    let flags = IterFlags::RANGED | IterFlags::BUFFERED;
    let ops = [op_as(&a, R, "f8")];
    let mut it = build(&ops, flags, Order::Keep, with_buffer(4)).unwrap();
    it.goto_iter_index(2).unwrap();
    it.reset_to_iter_index_range(2, 6).unwrap();
    it.enable_external_loop().unwrap();
    assert_eq!(chunks(&mut it), [[2., 3., 4., 5.]]);
}

/// NumPy 2.5.3 goes on with 4 and 5 after 3 here.
#[test]
fn merged_axes_keep_the_position() {
    let a = arange(&[2, 8], "i8");
    let corner = RawArray::new(a.data, &[2, 2, 2], &[64, 16, 8], a.dtype.clone(), false);
    let flags = IterFlags::RANGED | IterFlags::MULTI_INDEX;
    let mut it = iter(&[op(&corner, R)], flags);
    it.reset_to_iter_index_range(2, 8).unwrap();
    it.remove_multi_index().unwrap();
    assert_eq!(chunks(&mut it).concat(), [2., 3., 8., 9., 10., 11.]);
}
