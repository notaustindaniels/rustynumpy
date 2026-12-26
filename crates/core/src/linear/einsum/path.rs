//! The order in which `einsum` combines its operands (`einsum_path` of `_core/einsumfunc.py`).

use num_bigint::BigInt;

use super::{Optimize, Subscript, Subscripts};
use crate::args::fmt_tuple;
use crate::array::NdArray;
use crate::error::{Error, Result};
use crate::operand::WeakScalar;
use crate::pyint::PyInt;
use crate::pytext::{FormatArg, format_spec};
use crate::{bail, err};

/// The letters that number `i` stands for.
pub(super) const LETTERS: &[u8; 52] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";

/// A set of ASCII characters.
type Set = u128;

fn set_of(term: &str) -> Set {
    term.bytes().fold(0, |set, c| set | 1 << c)
}

fn members(set: Set) -> impl Iterator<Item = u8> {
    (0..128u8).filter(move |c| set >> c & 1 != 0)
}

/// Lengths of the axes by letter.
struct Lengths([Option<usize>; 128]);

impl Lengths {
    fn get(&self, c: u8) -> usize {
        self.0[c as usize].expect("all letters appear in the inputs")
    }
    /// `_compute_size_by_dict`
    fn size(&self, letters: impl Iterator<Item = u8>) -> BigInt {
        letters.map(|c| self.get(c)).product()
    }
    /// Number of operations of one step (`_flop_count`).
    fn cost(&self, letters: Set, sums: bool, terms: usize) -> BigInt {
        let factor = terms.saturating_sub(1).max(1) + sums as usize;
        self.size(members(letters)) * factor
    }
}

/// Outcome of combining some terms (`_find_contraction`).
struct Combined {
    result: Set,
    /// The terms left, the result last.
    remaining: Vec<Set>,
    removed: Set,
    all: Set,
}

fn combine(positions: impl Fn(usize) -> bool, terms: &[Set], output: Set) -> Combined {
    let (mut all, mut kept) = (0, output);
    let mut remaining = Vec::with_capacity(terms.len());
    for (i, &term) in terms.iter().enumerate() {
        if positions(i) {
            all |= term;
        } else {
            remaining.push(term);
            kept |= term;
        }
    }
    let result = kept & all;
    remaining.push(result);
    Combined { result, remaining, removed: all & !result, all }
}

fn pairs(n: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..n).flat_map(move |i| (i + 1..n).map(move |j| (i, j)))
}

fn everything(n: usize) -> Vec<isize> {
    (0..n as isize).collect()
}

fn as_steps(pairs: &[(usize, usize)]) -> Vec<Vec<isize>> {
    pairs.iter().map(|&(x, y)| vec![x as isize, y as isize]).collect()
}

/// The cheapest of all orders (`_optimal_path`).
fn optimal_path(terms: &[Set], output: Set, lengths: &Lengths, limit: &BigInt) -> Vec<Vec<isize>> {
    struct Partial {
        cost: BigInt,
        path: Vec<(usize, usize)>,
        remaining: Vec<Set>,
    }
    fn cheapest(all: &[Partial]) -> Vec<Vec<isize>> {
        as_steps(&all.iter().min_by(|a, b| a.cost.cmp(&b.cost)).expect("there is a path").path)
    }

    let mut full = vec![Partial { cost: 0.into(), path: vec![], remaining: terms.to_vec() }];
    for left in (2..=terms.len()).rev() {
        let mut next = vec![];
        for current in &full {
            for (x, y) in pairs(left) {
                let found = combine(|i| i == x || i == y, &current.remaining, output);
                if lengths.size(members(found.result)) > *limit {
                    continue;
                }
                let cost = &current.cost + lengths.cost(found.all, found.removed != 0, 2);
                let mut path = Vec::with_capacity(terms.len());
                path.extend(&current.path);
                path.push((x, y));
                next.push(Partial { cost, path, remaining: found.remaining });
            }
        }
        if next.is_empty() {
            let mut path = cheapest(&full);
            path.push(everything(left));
            return path;
        }
        full = next;
    }
    cheapest(&full)
}

/// A pair that could be combined next.
struct Candidate {
    /// Negative if elements are saved, and the number of operations.
    cost: (BigInt, BigInt),
    pair: (usize, usize),
    remaining: Vec<Set>,
}

/// Always the pair that saves most elements (`_greedy_path`).
fn greedy_path(terms: &[Set], output: Set, lengths: &Lengths, limit: &BigInt) -> Vec<Vec<isize>> {
    let n = terms.len();
    if n <= 2 {
        return vec![everything(n)];
    }
    let naive = combine(|_| true, terms, output);
    let naive_cost = lengths.cost(naive.all, naive.removed != 0, n);

    let mut terms = terms.to_vec();
    let mut known: Vec<Candidate> = vec![];
    let mut path: Vec<Vec<isize>> = vec![];
    let mut path_cost = BigInt::from(0);
    let mut new_pairs: Vec<(usize, usize)> = pairs(n).collect();
    for _ in 1..n {
        // `_parse_possible_contraction`
        let candidate = |terms: &[Set], pair: (usize, usize)| {
            let (x, y) = pair;
            let found = combine(|i| i == x || i == y, terms, output);
            let size = lengths.size(members(found.result));
            if size > *limit {
                return None;
            }
            let old = lengths.size(members(terms[x])) + lengths.size(members(terms[y]));
            let cost = lengths.cost(found.all, found.removed != 0, 2);
            if &path_cost + &cost > naive_cost {
                return None;
            }
            Some(Candidate { cost: (size - old, cost), pair, remaining: found.remaining })
        };
        // Outer products only if there is nothing else.
        let inner = new_pairs.iter().filter(|(x, y)| terms[*x] & terms[*y] != 0);
        known.extend(inner.filter_map(|&pair| candidate(&terms, pair)));
        if known.is_empty() {
            known.extend(pairs(terms.len()).filter_map(|pair| candidate(&terms, pair)));
            if known.is_empty() {
                path.push(everything(terms.len()));
                break;
            }
        }
        let best = (0..known.len()).min_by(|a, b| known[*a].cost.cmp(&known[*b].cost));
        let best = known.remove(best.expect("there is a candidate"));
        let (bx, by) = best.pair;

        // `_update_other_results`: the others lose the two terms and get the new one.
        let new = *best.remaining.last().expect("there is a result");
        known.retain_mut(|other| {
            let (x, y) = other.pair;
            if [x, y].iter().any(|i| *i == bx || *i == by) {
                return false;
            }
            for i in [by, bx] {
                other.remaining.remove(i - (i > x) as usize - (i > y) as usize);
            }
            other.remaining.insert(other.remaining.len() - 1, new);
            let moved = |i: usize| i - (i > bx) as usize - (i > by) as usize;
            other.pair = (moved(x), moved(y));
            true
        });

        path.push(vec![bx as isize, by as isize]);
        path_cost += best.cost.1;
        terms = best.remaining;
        let last = terms.len() - 1;
        new_pairs = (0..last).map(|i| (i, last)).collect();
    }
    path
}

/// The two sides of `->`, with a letter for every axis.
struct Equation {
    inputs: String,
    output: String,
}

/// `Character ... is not a valid symbol.`
fn check_symbols(text: &str) -> Result<()> {
    match text.chars().find(|c| !c.is_ascii_alphabetic() && !".,->".contains(*c)) {
        Some(c) => bail!(Value, "Character {c} is not a valid symbol."),
        None => Ok(()),
    }
}

/// Letters that appear once, in alphabetical order.
fn single_letters(terms: &str) -> impl Iterator<Item = char> {
    LETTERS.iter().map(|c| *c as char).filter(move |c| terms.matches(*c).take(2).count() == 1)
}

/// The last `n` characters, or all if there are fewer.
fn tail(text: &str, n: usize) -> &str {
    &text[text.len().saturating_sub(n)..]
}

/// Text of the subscripts, before `...` is replaced.
fn plain_text(subscripts: &Subscripts) -> Result<String> {
    let not_lists =
        || Error::type_("For this input type lists must contain either int or Ellipsis");
    match subscripts {
        Subscripts::Text(text) => {
            let text = text.replace(' ', "");
            check_symbols(&text)?;
            Ok(text)
        }
        // Python takes this for the first operand, and the operand after it for subscripts.
        Subscripts::Bytes(_) => Err(not_lists()),
        Subscripts::Lists { inputs, output } => {
            let term = |list: &Vec<Subscript>| {
                let mut term = String::new();
                for subscript in list {
                    match subscript {
                        Subscript::Ellipsis => term += "...",
                        Subscript::Index(i) => {
                            // Negative numbers count from the end.
                            let at = if *i < 0 { i + LETTERS.len() as i64 } else { *i };
                            let letter = usize::try_from(at).ok().and_then(|at| LETTERS.get(at));
                            let Some(letter) = letter else {
                                bail!(Index, "string index out of range");
                            };
                            term.push(*letter as char);
                        }
                    }
                }
                Ok(term)
            };
            let terms: Vec<String> = inputs.iter().map(term).collect::<Result<_>>()?;
            let mut text = terms.join(",");
            if let Some(output) = output {
                text = text + "->" + &term(output)?;
            }
            Ok(text)
        }
    }
}

/// Give all axes a letter and find the output (`_parse_einsum_input`).
fn parse(subscripts: &Subscripts, operands: &[NdArray]) -> Result<Equation> {
    let mut text = plain_text(subscripts)?;
    let count = |c: &str| text.matches(c).count();
    if (count("-") > 0 || count(">") > 0) && (count("-") > 1 || count(">") > 1 || count("->") != 1)
    {
        bail!(Value, "Subscripts can only contain one '->'.");
    }

    if text.contains('.') {
        // NumPy takes these letters in an order that differs from run to run.
        let unused: String =
            LETTERS.iter().map(|c| *c as char).filter(|c| !text.contains(*c)).collect();
        let (inputs, output) = match text.split_once("->") {
            Some((inputs, output)) => (inputs, Some(output)),
            None => (&text[..], None),
        };
        let mut longest = 0;
        let mut terms = vec![];
        for (i, term) in inputs.split(',').enumerate() {
            if !term.contains('.') {
                terms.push(term.to_owned());
                continue;
            }
            if term.matches('.').count() != 3 || !term.contains("...") {
                bail!(Value, "Invalid Ellipses.");
            }
            let Some(operand) = operands.get(i) else {
                bail!(Index, "list index out of range");
            };
            let missing = match operand.ndim() {
                0 => Some(0),
                ndim => ndim.checked_sub(term.len() - 3),
            };
            let Some(missing) = missing else {
                bail!(Value, "Ellipses lengths do not match.");
            };
            longest = longest.max(missing);
            terms.push(term.replace("...", tail(&unused, missing)));
        }
        let terms = terms.join(",");
        let unlabeled = tail(&unused, longest);
        let output = match output {
            Some(output) => output.replace("...", unlabeled),
            None => {
                let labeled = single_letters(&terms).filter(|c| !unlabeled.contains(*c));
                unlabeled.chars().chain(labeled).collect()
            }
        };
        text = terms + "->" + &output;
    }
    let (inputs, output) = match text.split_once("->") {
        Some((inputs, output)) => (inputs.to_owned(), output.to_owned()),
        None => {
            let output = single_letters(&text).collect();
            (text, output)
        }
    };

    for c in output.chars() {
        if output.matches(c).count() != 1 {
            bail!(Value, "Output character {c} appeared more than once in the output.");
        }
        if !inputs.contains(c) {
            bail!(Value, "Output character {c} did not appear in the input");
        }
    }
    if inputs.split(',').count() != operands.len() {
        bail!(Value, "Number of einsum subscripts must be equal to the number of operands.");
    }
    Ok(Equation { inputs, output })
}

fn lengths_of(equation: &Equation, terms: &[String], operands: &[NdArray]) -> Result<Lengths> {
    let mut lengths = Lengths([None; 128]);
    for (i, (term, operand)) in terms.iter().zip(operands).enumerate() {
        if operand.ndim() != term.len() {
            // The message has a character of the text where a term was meant.
            let Some(c) = equation.inputs.chars().nth(i) else {
                bail!(Index, "string index out of range");
            };
            bail!(
                Value,
                "Einstein sum subscript {c} does not contain the correct number of indices for \
                 operand {i}."
            );
        }
        for (c, &n) in term.chars().zip(operand.shape()) {
            let known = &mut lengths.0[c as usize];
            match *known {
                None | Some(1) => *known = Some(n),
                Some(known) if n != 1 && n != known => bail!(
                    Value,
                    "Size of label '{c}' for operand {i} ({known}) does not match previous terms \
                     ({n})."
                ),
                _ => {}
            }
        }
    }
    // A comma is in the text of the inputs, but no axis has this name.
    if equation.output.contains(',') {
        bail!(Key, "','");
    }
    Ok(lengths)
}

/// `int(limit)`
fn as_limit(limit: &WeakScalar) -> Result<BigInt> {
    use num_traits::FromPrimitive;
    match limit {
        WeakScalar::Int(limit) => Ok(limit.to_bigint()),
        WeakScalar::Float(limit) if limit.is_nan() => {
            bail!(Value, "cannot convert float NaN to integer")
        }
        WeakScalar::Float(limit) => BigInt::from_f64(*limit)
            .ok_or_else(|| Error::overflow("cannot convert float infinity to integer")),
        WeakScalar::Complex(_) => bail!(Type, "Did not understand the path"),
    }
}

/// `list.pop(i)`
pub(super) fn pop<T>(list: &mut Vec<T>, i: isize) -> Result<T> {
    if list.is_empty() {
        bail!(Index, "pop from empty list");
    }
    let at = if i < 0 { i.checked_add_unsigned(list.len()) } else { Some(i) };
    match at.and_then(|at| usize::try_from(at).ok()).filter(|at| *at < list.len()) {
        Some(at) => Ok(list.remove(at)),
        None => bail!(Index, "pop index out of range"),
    }
}

/// One step: the operands it takes, from last to first, and what to do with them.
pub(super) struct Contraction {
    pub positions: Vec<isize>,
    pub equation: String,
}

pub(super) struct Plan {
    pub contractions: Vec<Contraction>,
    pub path: Vec<Vec<isize>>,
    pub report: String,
}

/// Decide about all steps. `report`: also write the report.
pub(super) fn plan(
    subscripts: &Subscripts,
    operands: &[NdArray],
    optimize: &Optimize,
    report: bool,
) -> Result<Plan> {
    let limit = match optimize {
        Optimize::Strategy { memory_limit: Some(limit), .. } => Some(as_limit(limit)?),
        _ => None,
    };
    let equation = parse(subscripts, operands)?;
    let output = &equation.output;
    let mut terms: Vec<String> = equation.inputs.split(',').map(str::to_owned).collect();
    let n = terms.len();
    let mut sets: Vec<Set> = terms.iter().map(|term| set_of(term)).collect();
    let output_set = set_of(output);
    let letters = sets.iter().fold(0, |all, set| all | set);
    let lengths = lengths_of(&equation, &terms, operands)?;

    let limit = limit.unwrap_or_else(|| {
        let sizes = terms.iter().chain([output]).map(|term| lengths.size(term.bytes()));
        sizes.max().unwrap_or_default()
    });
    let path = match optimize {
        Optimize::Path(path) => path.clone(),
        Optimize::False => vec![everything(n)],
        _ if n <= 2 || letters == output_set => vec![everything(n)],
        Optimize::Strategy { name, .. } => match &name[..] {
            "greedy" => greedy_path(&sets, output_set, &lengths, &limit),
            "optimal" => optimal_path(&sets, output_set, &lengths, &limit),
            name => {
                let name = crate::dtype::repr_str(name);
                bail!(Key, "('Path name %s not found', {name})")
            }
        },
    };

    let mut contractions = vec![];
    let (mut costs, mut scales, mut sizes) = (vec![], vec![], vec![]);
    let mut rows = String::new();
    for (i, positions) in path.iter().enumerate() {
        let mut positions = positions.clone();
        positions.sort_unstable_by(|a, b| b.cmp(a));
        let found = combine(|i| positions.contains(&(i as isize)), &sets, output_set);
        sets = found.remaining;
        if report {
            costs.push(lengths.cost(found.all, found.removed != 0, positions.len()));
            scales.push(found.all.count_ones());
            sizes.push(lengths.size(members(found.result)));
        }
        let taken: Vec<String> =
            positions.iter().map(|p| pop(&mut terms, *p)).collect::<Result<_>>()?;
        let result = if i + 1 == path.len() {
            output.clone()
        } else {
            // Long axes last.
            let mut kept: Vec<(usize, u8)> =
                members(found.result).map(|c| (lengths.get(c), c)).collect();
            kept.sort_unstable();
            kept.into_iter().map(|(_, c)| c as char).collect()
        };
        let equation = taken.join(",") + "->" + &result;
        terms.push(result);
        if report {
            let remaining = terms.join(",") + "->" + output;
            rows += &format!("\n{:4}    {equation:>24} {remaining:>40}", scales[i]);
        }
        contractions.push(Contraction { positions, equation });
    }
    if terms.len() != 1 {
        bail!(
            Runtime,
            "Invalid einsum_path is specified: {} more operands has to be contracted.",
            terms.len() as isize - 1
        );
    }
    let mut plan = Plan { contractions, path, report: String::new() };
    if !report {
        return Ok(plan);
    }

    let sums = equation.inputs.split(',').map(|t| set_of(t).count_ones()).sum::<u32>()
        > letters.count_ones();
    let naive = lengths.cost(letters, sums, n);
    let optimized = costs.iter().sum::<BigInt>() + 1;
    let empty = || Error::value("max() iterable argument is empty");
    let speedup = ratio(&naive, &optimized)?;
    let largest = sizes.iter().max().ok_or_else(empty)?;
    let scaling = scales.iter().max().ok_or_else(empty)?;
    let line = "-".repeat(74);
    plan.report = format!(
        "  Complete contraction:  {}->{output}\n         Naive scaling:  {}\n     \
         Optimized scaling:  {scaling}\n      Naive FLOP count:  {}\n  Optimized FLOP count:  \
         {}\n   Theoretical speedup:  {speedup:.3}\n  Largest intermediate:  {} elements\n{line}\n\
         {:>6} {:>24} {:>40}\n{line}{rows}",
        equation.inputs,
        letters.count_ones(),
        scientific(&naive)?,
        scientific(&optimized)?,
        scientific(largest)?,
        "scaling",
        "current",
        "remaining",
    );
    Ok(plan)
}

/// `f"{n:.3e}"`
fn scientific(n: &BigInt) -> Result<String> {
    let x = PyInt::from(n.clone()).to_f64()?;
    format_spec(&FormatArg::Float(x), ".3e")
}

/// `a / b` for positive numbers.
fn ratio(a: &BigInt, b: &BigInt) -> Result<f64> {
    // Enough digits for one rounding to `f64`; what is cut off counts as an odd last bit.
    let shift = (b.bits() + 66).saturating_sub(a.bits());
    let shifted = a << shift;
    let mut quotient: BigInt = &shifted / b;
    if &quotient * b != shifted {
        quotient |= BigInt::from(1);
    }
    let q = PyInt::from(quotient)
        .to_f64()
        .map_err(|_| Error::overflow("integer division result too large for a float"))?;
    Ok(q * 2f64.powi(-i32::try_from(shift).unwrap_or(i32::MAX)))
}

/// Error for a term that has not as many letters as the array has axes.
pub(super) fn term_error(term: &str, shape: &[usize]) -> Error {
    err!(Value, "Term '{term}' does not match shape {}.", fmt_tuple(shape))
}
