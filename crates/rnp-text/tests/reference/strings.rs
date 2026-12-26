//! The loops for fixed-width strings.

use std::collections::HashSet;

use rnp_text::strings::loops::{LoopSpec, OperandKind, SizeRule, loop_specs};

use crate::fixtures::{self, Call, LAYOUTS, Layout, Operand, assert_error};

const FILE: &str = include_str!("../data/strings.txt");

fn kind(kind: OperandKind) -> char {
    match kind {
        OperandKind::Bytes => 'S',
        OperandKind::Unicode => 'U',
        OperandKind::VString => 'T',
        OperandKind::Int64 => 'l',
        OperandKind::UInt64 => 'L',
        OperandKind::Intp => 'p',
        OperandKind::Bool => '?',
    }
}

/// Position of the loop for the given operands.
fn find_spec(specs: &[LoopSpec], ufunc: &str, inputs: &str, outputs: &str) -> usize {
    let same = |spec: &LoopSpec| {
        let (i, o) = spec.operands.split_at(spec.nin);
        spec.ufunc == ufunc
            && i.iter().map(|&k| kind(k)).eq(inputs.chars())
            && o.iter().map(|&k| kind(k)).eq(outputs.chars())
    };
    specs
        .iter()
        .position(same)
        .unwrap_or_else(|| panic!("no loop {ufunc} {inputs}>{outputs}"))
}

fn unit_size(kind: char) -> usize {
    match kind {
        'S' | '?' => 1,
        'U' => 4,
        _ => 8,
    }
}

fn set_string(operand: &mut Operand, i: usize, kind: char, chars: &[u32]) {
    let element = operand.element(i);
    element.fill(0);
    for (bytes, &c) in element.chunks_exact_mut(unit_size(kind)).zip(chars) {
        match kind {
            'S' => bytes[0] = u8::try_from(c).unwrap(),
            _ => bytes.copy_from_slice(&c.to_ne_bytes()),
        }
    }
}

/// All characters of an element, including the padding.
fn get_string(operand: &mut Operand, i: usize, kind: char) -> Vec<u32> {
    let element = operand.element(i);
    match kind {
        'S' => element.iter().map(|&c| u32::from(c)).collect(),
        _ => element
            .as_chunks()
            .0
            .iter()
            .map(|&c| u32::from_ne_bytes(c))
            .collect(),
    }
}

/// Runs a call.  If `in_place` is given, that output is the same array as an
/// input.
fn run(spec: &LoopSpec, call: &Call, layout: Layout, in_place: Option<(usize, usize)>) {
    let kinds = call.kinds();
    let nin = call.inputs.len();
    let n = call.rows.len();
    let mut lengths: Vec<usize> = call.info.iter().map(|t| t.parse().unwrap()).collect();
    if let Some((output, input)) = in_place {
        let length = lengths[output].max(lengths[input]);
        (lengths[output], lengths[input]) = (length, length);
    }
    let mut operands: Vec<Operand> = kinds
        .iter()
        .zip(&lengths)
        .map(|(&kind, &length)| Operand::new(n, unit_size(kind) * length.max(1), layout))
        .collect();
    for (i, row) in call.rows.iter().enumerate() {
        for (k, token) in row.iter().enumerate().take(nin) {
            match kinds[k] {
                'S' | 'U' => {
                    set_string(&mut operands[k], i, kinds[k], &fixtures::string(token));
                }
                _ => operands[k].set_int(i, token),
            }
        }
    }

    let mut args: Vec<*mut u8> = operands.iter_mut().map(Operand::as_mut_ptr).collect();
    let steps: Vec<isize> = operands.iter().map(Operand::step).collect();
    let elsizes: Vec<usize> = operands.iter().map(Operand::size).collect();
    if let Some((output, input)) = in_place {
        args[output] = args[input];
    }
    // SAFETY: the operands have the types of the loop and `n` elements.
    let result = unsafe { (spec.inner_loop)(&args, &[n as isize], &steps, &elsizes) };

    let context = format!(
        "{} {}>{} {layout:?} {in_place:?}",
        call.ufunc, call.inputs, call.outputs
    );
    match (result, call.error) {
        (Err(error), Some(expected)) => return assert_error(&error, expected),
        (result, expected) => assert_eq!((result, expected), (Ok(()), None), "{context}"),
    }
    for (i, row) in call.rows.iter().enumerate() {
        for k in nin..kinds.len() {
            let from = match in_place {
                Some((output, input)) if output == k => input,
                _ => k,
            };
            let operand = &mut operands[from];
            match kinds[k] {
                'S' | 'U' => {
                    let mut expected = fixtures::string(row[k]);
                    expected.resize(lengths[k], 0);
                    let actual = get_string(operand, i, kinds[k]);
                    assert_eq!(actual, expected, "{context} {row:?}");
                }
                _ => assert_eq!(operand.token(i), row[k], "{context} {row:?}"),
            }
        }
    }
}

#[test]
fn loops() {
    let specs = loop_specs();
    let mut tested = HashSet::new();
    for call in fixtures::calls(FILE) {
        let i = find_spec(&specs, call.ufunc, call.inputs, call.outputs);
        tested.insert(i);
        for layout in LAYOUTS {
            run(&specs[i], &call, layout, None);
        }
    }
    assert_eq!(tested.len(), specs.len());
}

#[test]
fn in_place_loops() {
    let specs = loop_specs();
    let mut calls = 0;
    for call in fixtures::calls(FILE) {
        if call.error.is_some() {
            continue;
        }
        let i = find_spec(&specs, call.ufunc, call.inputs, call.outputs);
        let kinds = call.kinds();
        let nin = call.inputs.len();
        for output in (nin..kinds.len()).filter(|&k| matches!(kinds[k], 'S' | 'U')) {
            for input in (0..nin).filter(|&k| kinds[k] == kinds[output]) {
                run(&specs[i], &call, Layout::Gaps, Some((output, input)));
                calls += 1;
            }
        }
    }
    assert!(calls > 100);
}

#[test]
fn sizes_of_results() {
    let specs = loop_specs();
    let mut tested = HashSet::new();
    for line in FILE.lines().filter_map(|line| line.strip_prefix("% ")) {
        let (call, result) = match line.split_once(" > ") {
            Some((call, sizes)) => (call, Ok(sizes)),
            None => {
                let (call, error) = line.split_once(" ! ").unwrap();
                (call, Err(error))
            }
        };
        let mut tokens = call.split(' ');
        let ufunc = tokens.next().unwrap();
        let (inputs, outputs) = tokens.next().unwrap().split_once('>').unwrap();
        let spec = find_spec(&specs, ufunc, inputs, outputs);
        tested.insert(spec);
        let spec = &specs[spec];
        let unit = unit_size(outputs.chars().next().unwrap());
        let sizes = tokens.map(|token| match token.parse::<usize>().unwrap() {
            0 => None,
            // The fill character may have the other string type, but its size
            // does not matter.
            length => Some(length * unit),
        });
        let actual = spec.resolve_elsizes(&sizes.collect::<Vec<_>>());
        match (actual, result) {
            (Ok(actual), Ok(expected)) => {
                let expected = expected
                    .split(' ')
                    .map(|t| unit * t.parse::<usize>().unwrap());
                assert!(actual[spec.nin..].iter().copied().eq(expected), "{line}");
            }
            (Err(error), Err(expected)) => assert_error(&error, expected),
            (actual, expected) => panic!("{line}: {actual:?} instead of {expected:?}"),
        }
    }
    let with_strings = specs.iter().filter(|spec| spec.sizes != SizeRule::Inputs);
    assert_eq!(tested.len(), with_strings.count());
}
