//! The loops for StringDType and its storage.

use std::collections::HashSet;

use rnp_text::strings::loops::OperandKind;
use rnp_text::vstring::loops::{OutputRule, VStringLoopSpec, loop_specs};
use rnp_text::vstring::storage::{flags, lock_all};
use rnp_text::vstring::{Allocator, AllocatorGuard, NullKind, NullPolicy, PackedString};

use crate::fixtures::{self, Call, LAYOUTS, Layout, Operand, assert_error};

const ELEMENT: usize = size_of::<PackedString>();

/// An operand with StringDType.
struct Strings {
    operand: Operand,
    allocator: Allocator,
    len: usize,
}

impl Strings {
    fn new(len: usize, layout: Layout) -> Self {
        let mut operand = Operand::new(len, ELEMENT, layout);
        for i in 0..len {
            operand.element(i).fill(0);
        }
        Strings {
            operand,
            allocator: Allocator::new(),
            len,
        }
    }

    /// Calls `f` with the locked allocator and element `i`.
    fn with<R>(
        &mut self,
        i: usize,
        f: impl FnOnce(&mut AllocatorGuard<'_>, &mut PackedString) -> R,
    ) -> R {
        let element = self.operand.element(i).as_mut_ptr();
        // SAFETY: the element is aligned and valid, and the operand is borrowed.
        f(&mut self.allocator.lock(), unsafe {
            PackedString::from_mut_ptr(element)
        })
    }

    fn set(&mut self, i: usize, token: &str) {
        self.with(i, |guard, element| {
            if token == "-" {
                guard.pack_null(element).unwrap();
            } else {
                guard
                    .pack(element, fixtures::text(token).as_bytes())
                    .unwrap();
            }
        });
    }

    fn get(&mut self, i: usize) -> Option<String> {
        self.with(i, |guard, element| {
            let text = guard.load(element).unwrap()?;
            Some(std::str::from_utf8(text).unwrap().to_string())
        })
    }
}

impl Drop for Strings {
    fn drop(&mut self) {
        for i in 0..self.len {
            self.with(i, |guard, element| guard.free(element).unwrap());
        }
    }
}

enum Argument {
    Strings(Strings),
    Other(Operand),
}

impl Argument {
    fn operand(&mut self) -> &mut Operand {
        match self {
            Argument::Strings(strings) => &mut strings.operand,
            Argument::Other(operand) => operand,
        }
    }

    fn allocator(&self) -> Option<&Allocator> {
        match self {
            Argument::Strings(strings) => Some(&strings.allocator),
            Argument::Other(_) => None,
        }
    }
}

fn kind(kind: OperandKind) -> char {
    match kind {
        OperandKind::VString => 'T',
        OperandKind::Int64 => 'l',
        OperandKind::UInt64 => 'L',
        OperandKind::Intp => 'p',
        OperandKind::Bool => '?',
        other => panic!("{other:?} is not used by StringDType"),
    }
}

/// The null handling for the kind of `na_object` in a fixture.
fn policy<'a>(name: &str, default: &'a str) -> NullPolicy<'a> {
    match name {
        "unset" => NullPolicy::UNSET,
        "nan" => NullPolicy::NAN_LIKE,
        "other" => NullPolicy::OTHER,
        _ => NullPolicy::string(default.as_bytes()),
    }
}

/// How to choose the output of a call.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Output {
    New,
    /// The output has other strings before the call.
    Used,
    /// The output is this input.
    InPlace(usize),
}

fn run(spec: &VStringLoopSpec<Allocator>, call: &Call, layout: Layout, output: Output) {
    let kinds = call.kinds();
    let nin = call.inputs.len();
    let n = call.rows.len();
    let default = match call.info[0] {
        "unset" | "nan" | "other" => String::new(),
        string => fixtures::text(string),
    };
    let nulls = policy(call.info[0], &default);
    let in_place = match output {
        Output::InPlace(input) => Some(input),
        _ => None,
    };

    let mut arguments: Vec<Argument> = kinds
        .iter()
        .map(|kind| match kind {
            'T' => Argument::Strings(Strings::new(n, layout)),
            '?' => Argument::Other(Operand::new(n, 1, layout)),
            _ => Argument::Other(Operand::new(n, 8, layout)),
        })
        .collect();
    for (i, row) in call.rows.iter().enumerate() {
        for (argument, token) in arguments.iter_mut().zip(row).take(nin) {
            match argument {
                Argument::Strings(strings) => strings.set(i, token),
                Argument::Other(operand) => operand.set_int(i, token),
            }
        }
        for argument in &mut arguments[nin..] {
            if let Argument::Strings(strings) = argument
                && output == Output::Used
            {
                let old = ["-", "'x'", "'more_than_fifteen_bytes'"];
                strings.set(i, old[i % old.len()]);
            }
        }
    }

    let mut args: Vec<*mut u8> = arguments
        .iter_mut()
        .map(|argument| argument.operand().as_mut_ptr())
        .collect();
    let steps: Vec<isize> = arguments.iter_mut().map(|a| a.operand().step()).collect();
    let mut allocators: Vec<_> = arguments.iter().map(Argument::allocator).collect();
    if let Some(input) = in_place {
        args[nin] = args[input];
        allocators[nin] = allocators[input];
    }
    let result = {
        let guards = lock_all(&allocators);
        // SAFETY: the operands have the types of the loop and `n` elements, and
        // their allocators are locked.
        unsafe { (spec.inner_loop)(&args, &[n as isize], &steps, &guards.storage(), nulls) }
    };

    let context = format!("{} {} {layout:?} {output:?}", call.ufunc, call.info[0]);
    match (result, call.error) {
        (Err(error), Some(expected)) => return assert_error(&error, expected),
        (result, expected) => assert_eq!((result, expected), (Ok(()), None), "{context}"),
    }
    for (i, row) in call.rows.iter().enumerate() {
        for (k, token) in row.iter().enumerate().skip(nin) {
            let from = if k == nin { in_place.unwrap_or(k) } else { k };
            match &mut arguments[from] {
                Argument::Strings(strings) => {
                    let expected = (*token != "-").then(|| fixtures::text(token));
                    let mut actual = strings.get(i);
                    if nulls.kind() == NullKind::String {
                        // NumPy returns the `na_object`.
                        actual = actual.or(Some(default.clone()));
                    }
                    assert_eq!(actual, expected, "{context} {row:?}");
                }
                Argument::Other(operand) => {
                    assert_eq!(operand.token(i), *token, "{context} {row:?}");
                }
            }
        }
    }
}

#[test]
fn loops() {
    let specs = loop_specs::<Allocator>();
    let mut tested = HashSet::new();
    let mut in_place = 0;
    for call in fixtures::calls(include_str!("../data/vstrings.txt")) {
        let same = |spec: &VStringLoopSpec<Allocator>| {
            spec.ufunc == call.ufunc
                && spec.nin == call.inputs.len()
                && spec.operands.iter().map(|&k| kind(k)).eq(call.kinds())
        };
        let i = specs.iter().position(same).unwrap();
        tested.insert(i);
        let spec = &specs[i];
        for layout in LAYOUTS {
            run(spec, &call, layout, Output::New);
        }
        if spec.outputs == OutputRule::New {
            run(spec, &call, Layout::Gaps, Output::Used);
            for (input, _) in call.inputs.match_indices('T') {
                run(spec, &call, Layout::Gaps, Output::InPlace(input));
                in_place += 1;
            }
        }
    }
    assert_eq!(tested.len(), specs.len());
    assert!(in_place > 100);
}

#[test]
fn names_and_outputs() {
    for spec in loop_specs::<Allocator>() {
        assert_eq!(spec.method(), format!("string_{}", spec.ufunc));
        assert_eq!(spec.check_out(false), Ok(()));
        let strings = spec.operands[spec.nin..].contains(&OperandKind::VString);
        assert_eq!(strings, spec.outputs != OutputRule::NoStrings);
        match spec.check_out(true) {
            Ok(()) => assert_ne!(spec.outputs, OutputRule::NewWithoutOut),
            Err(error) => assert_error(
                &error,
                &format!(
                    "TypeError: The StringDType 'string_{}' ufunc does not currently support \
                     the 'out' keyword",
                    spec.ufunc
                ),
            ),
        }
    }
}

/// The bytes of an element, without the pointer of a string on the heap.
fn bits(element: &PackedString) -> String {
    // SAFETY: an element has only initialised bytes.
    let mut bytes = unsafe { std::ptr::from_ref(element).cast::<[u8; ELEMENT]>().read() };
    let heap = flags::INITIALIZED | flags::OUTSIDE_ARENA | flags::LONG;
    if bytes[ELEMENT - 1] & flags::MASK == heap && !element.is_empty() {
        bytes[..ELEMENT / 2].fill(0);
    }
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// The elements have the same bits as NumPy's after the same operations.
#[test]
#[cfg(all(target_endian = "little", target_pointer_width = "64"))]
fn storage() {
    let mut arrays: [Strings; 2] = std::array::from_fn(|_| Strings::new(0, Layout::Contiguous));
    for line in include_str!("../data/storage.txt").lines() {
        if let Some(len) = line.strip_prefix("new ") {
            let len = len.parse().unwrap();
            arrays = std::array::from_fn(|_| Strings::new(len, Layout::Contiguous));
            continue;
        }
        let (operation, expected) = line.split_once(" > ").unwrap();
        let (array, operation) = operation.split_once(' ').unwrap();
        let (array, other) = {
            let [a, b] = &mut arrays;
            if array == "a" { (a, b) } else { (b, a) }
        };
        let tokens: Vec<&str> = operation.split(' ').collect();
        let i: usize = tokens[1].parse().unwrap();
        let actual = match tokens[0] {
            "pack" => {
                let text = fixtures::text(tokens[2]).repeat(tokens[3].parse().unwrap());
                array.with(i, |guard, element| {
                    guard.pack(element, text.as_bytes()).unwrap();
                    assert_eq!(guard.load(element), Ok(Some(text.as_bytes())));
                    bits(element)
                })
            }
            "null" => array.with(i, |guard, element| {
                guard.pack_null(element).unwrap();
                assert_eq!(guard.load(element), Ok(None));
                bits(element)
            }),
            "copy" => array.with(i, |guard, element| {
                other.with(i, |other_guard, copy| {
                    other_guard.dup_from(guard, element, copy).unwrap();
                    assert_eq!(other_guard.load(copy), guard.load(element));
                    bits(copy)
                })
            }),
            "dup" => {
                let j: usize = tokens[2].parse().unwrap();
                assert_ne!(i, j);
                let target = array.operand.element(j).as_mut_ptr();
                // SAFETY: a valid element, and not the one that is copied.
                let copy = unsafe { PackedString::from_mut_ptr(target) };
                array.with(i, |guard, element| {
                    guard.dup(element, copy).unwrap();
                    assert_eq!(guard.load(copy), guard.load(element));
                });
                bits(copy)
            }
            other => panic!("unknown operation {other}"),
        };
        assert_eq!(actual, expected, "{line}");
    }
}
