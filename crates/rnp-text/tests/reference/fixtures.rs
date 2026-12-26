//! Parsing the files in `tests/data`, and memory for operands.

use rnp_text::Error;

/// Undoes the escaping of characters.
pub fn unescape(text: &str) -> Vec<u32> {
    let mut chars = text.chars();
    let mut result = Vec::new();
    while let Some(c) = chars.next() {
        if c != '\\' {
            result.push(u32::from(c));
            continue;
        }
        let digits = match chars.next() {
            Some('x') => 2,
            Some('u') => 4,
            Some('U') => 8,
            other => panic!("bad escape {other:?} in {text}"),
        };
        let code: String = chars.by_ref().take(digits).collect();
        result.push(u32::from_str_radix(&code, 16).unwrap());
    }
    result
}

/// The characters of a string token.
pub fn string(token: &str) -> Vec<u32> {
    let inner = token.strip_prefix('\'').and_then(|t| t.strip_suffix('\''));
    unescape(inner.unwrap_or_else(|| panic!("not a string: {token}")))
}

/// The characters of a string token as a `String`.
pub fn text(token: &str) -> String {
    string(token)
        .into_iter()
        .map(|c| char::from_u32(c).unwrap())
        .collect()
}

/// A single character, or `None` for `-`.
pub fn optional_char(token: &str) -> Option<u32> {
    (token != "-").then(|| match string(token)[..] {
        [c] => c,
        _ => panic!("not a character: {token}"),
    })
}

/// Checks an error against the text after `!`.
#[track_caller]
pub fn assert_error(error: &Error, expected: &str) {
    let mut actual = error.to_string();
    let mut cause = error.cause();
    while let Some(error) = cause {
        actual = format!("{actual} <- {error}");
        cause = error.cause();
    }
    let expected: String = unescape(expected)
        .into_iter()
        .map(|c| char::from_u32(c).unwrap())
        .collect();
    assert_eq!(actual, expected);
}

/// A call of a ufunc: the lines from `@` to the next one.
pub struct Call<'a> {
    pub ufunc: &'a str,
    pub inputs: &'a str,
    pub outputs: &'a str,
    /// What follows the operands in the first line.
    pub info: Vec<&'a str>,
    /// The inputs of each element, followed by the outputs if there is no
    /// error.
    pub rows: Vec<Vec<&'a str>>,
    pub error: Option<&'a str>,
}

impl Call<'_> {
    /// The types of all operands.
    pub fn kinds(&self) -> Vec<char> {
        self.inputs.chars().chain(self.outputs.chars()).collect()
    }
}

/// All calls in a file.
pub fn calls(file: &str) -> Vec<Call<'_>> {
    let mut calls: Vec<Call> = Vec::new();
    for line in file.lines().filter(|line| !line.starts_with('%')) {
        if let Some(header) = line.strip_prefix("@ ") {
            let mut tokens = header.split(' ');
            let ufunc = tokens.next().unwrap();
            let (inputs, outputs) = tokens.next().unwrap().split_once('>').unwrap();
            calls.push(Call {
                ufunc,
                inputs,
                outputs,
                info: tokens.collect(),
                rows: Vec::new(),
                error: None,
            });
        } else if let Some(error) = line.strip_prefix("! ") {
            calls.last_mut().unwrap().error = Some(error);
        } else {
            let row: Vec<_> = line.split(' ').filter(|&token| token != ">").collect();
            calls.last_mut().unwrap().rows.push(row);
        }
    }
    calls
}

/// How the elements of an operand are placed in memory.
#[derive(Debug, Clone, Copy)]
pub enum Layout {
    Contiguous,
    /// With unused memory between the elements.
    Gaps,
    /// The same, with a negative stride.
    Reversed,
}

pub const LAYOUTS: [Layout; 3] = [Layout::Contiguous, Layout::Gaps, Layout::Reversed];

/// The memory of an operand.
pub struct Operand {
    memory: Vec<u64>,
    first: isize,
    step: isize,
    size: usize,
}

impl Operand {
    /// Memory for `len` elements of `size` bytes.  The step is a multiple of
    /// `size`, or of 16 if there are gaps, so that all elements are aligned.
    pub fn new(len: usize, size: usize, layout: Layout) -> Self {
        let gap = (size + 1).next_multiple_of(16) as isize;
        let step = match layout {
            Layout::Contiguous => size as isize,
            Layout::Gaps => gap,
            Layout::Reversed => -gap,
        };
        let last = (len as isize - 1).max(0) * step;
        let bytes = last.unsigned_abs() + size;
        Operand {
            // Whatever the loops do not write has to be recognisable.
            memory: vec![0xAAAA_AAAA_AAAA_AAAA; bytes.div_ceil(8) + 1],
            first: -last.min(0),
            step,
            size,
        }
    }

    pub fn step(&self) -> isize {
        self.step
    }

    pub fn size(&self) -> usize {
        self.size
    }

    /// Pointer to the first element.
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        // SAFETY: this element is within the memory.
        unsafe { self.memory.as_mut_ptr().cast::<u8>().offset(self.first) }
    }

    /// The bytes of element `i`.
    pub fn element(&mut self, i: usize) -> &mut [u8] {
        let first = self.as_mut_ptr();
        // SAFETY: the element is within the memory, which is borrowed.
        unsafe { std::slice::from_raw_parts_mut(first.offset(i as isize * self.step), self.size) }
    }

    pub fn set<const N: usize>(&mut self, i: usize, bytes: [u8; N]) {
        self.element(i).copy_from_slice(&bytes);
    }

    pub fn get<const N: usize>(&mut self, i: usize) -> [u8; N] {
        self.element(i).try_into().unwrap()
    }

    /// Writes the value of an integer token.
    pub fn set_int(&mut self, i: usize, token: &str) {
        match token.parse::<i64>() {
            Ok(value) => self.set(i, value.to_ne_bytes()),
            Err(_) => self.set(i, token.parse::<u64>().unwrap().to_ne_bytes()),
        }
    }

    /// The value as the token for a boolean or an integer.
    pub fn token(&mut self, i: usize) -> String {
        match self.size {
            1 => match self.get(i) {
                [0] => "F".to_string(),
                [1] => "T".to_string(),
                other => panic!("not a bool: {other:?}"),
            },
            _ => i64::from_ne_bytes(self.get(i)).to_string(),
        }
    }
}
