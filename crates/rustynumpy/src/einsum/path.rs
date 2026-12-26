//! In which order to multiply the operands (`einsum_path`).

use super::subscripts::{Letters, Sizes, Terms};
use super::{Optimize, Size, Strategy, invalid};
use crate::ArrayView;
use rustynumpy_core::{Error, ErrorKind, Result};
use std::fmt::Write;

/// The steps of a calculation.
pub(super) struct Plan {
    /// The numbers of the operands for each step, as `einsum_path` returns them.
    pub path: Vec<Vec<usize>>,
    pub steps: Vec<Step>,
    terms: Terms,
    sizes: Sizes,
}

/// The product of some of the operands, which are removed. The result comes after the others.
pub(super) struct Step {
    /// Each number counts what is left after those before it have been removed.
    pub operands: Vec<usize>,
    pub subscripts: String,
    /// The operands after this step.
    remaining: Vec<String>,
    letters: Letters,
    cost: Size,
    size: Size,
}

impl Plan {
    /// Finds the best order for all strategies but the default one, which is the same as `false`.
    pub fn new(subscripts: &str, operands: &[ArrayView<'_>], optimize: &Optimize) -> Result<Plan> {
        let terms = Terms::parse(subscripts, operands)?;
        let sizes = Sizes::new(&terms.inputs, operands)?;
        let path = find_path(&terms, &sizes, &optimize.0)?;
        let steps = steps(&path, &terms, &sizes)?;
        Ok(Plan {
            path,
            steps,
            terms,
            sizes,
        })
    }

    /// The text that `einsum_path` returns.
    pub fn describe(&self) -> Result<String> {
        let Terms { inputs, output } = &self.terms;
        let sets = inputs.iter().map(|term| Letters::of(term));
        let letters = sets.clone().fold(Letters::default(), Letters::or);
        let is_inner = sets.map(Letters::len).sum::<usize>() > letters.len();
        let naive_cost = cost(letters, is_inner, inputs.len(), &self.sizes);
        let costs = self.steps.iter().map(|step| step.cost);
        let best_cost = costs.fold(1, Size::saturating_add);
        let scalings = self.steps.iter().map(|step| step.letters.len());
        let scaling = scalings.max();
        let scaling = scaling.ok_or_else(|| invalid("max() iterable argument is empty"))?;
        let largest = self.steps.iter().map(|step| step.size).max();

        let line = "-".repeat(74);
        let mut text = format!(
            "  Complete contraction:  {inputs}->{output}
         Naive scaling:  {naive_scaling}
     Optimized scaling:  {scaling}
      Naive FLOP count:  {naive}
  Optimized FLOP count:  {best}
   Theoretical speedup:  {speedup:.3}
  Largest intermediate:  {largest} elements
{line}
{0:>6} {1:>24} {2:>40}
{line}",
            "scaling",
            "current",
            "remaining",
            inputs = inputs.join(","),
            naive_scaling = letters.len(),
            naive = scientific(naive_cost),
            best = scientific(best_cost),
            speedup = naive_cost as f64 / best_cost as f64,
            largest = scientific(largest.unwrap_or(0)),
        );
        for step in &self.steps {
            let remaining = format!("{}->{output}", step.remaining.join(","));
            write!(
                text,
                "\n{:4}    {:>24} {remaining:>40}",
                step.letters.len(),
                step.subscripts
            )
            .expect("writing to a string does not fail");
        }
        Ok(text)
    }
}

/// `f"{number:.3e}"`
fn scientific(number: Size) -> String {
    let text = format!("{:.3e}", number as f64);
    let (mantissa, exponent) = text.split_once('e').expect("there is always an exponent");
    format!("{mantissa}e+{exponent:0>2}")
}

fn find_path(terms: &Terms, sizes: &Sizes, strategy: &Strategy) -> Result<Vec<Vec<usize>>> {
    let n = terms.inputs.len();
    let all_at_once = vec![(0..n).collect()];
    let (name, memory_limit) = match strategy {
        Strategy::Path(path) => return Ok(path.clone()),
        Strategy::Default | Strategy::AllAtOnce => return Ok(all_at_once),
        Strategy::Named { name, memory_limit } => (&name[..], *memory_limit),
    };
    let inputs: Vec<Letters> = terms.inputs.iter().map(|term| Letters::of(term)).collect();
    let output = Letters::of(&terms.output);
    if n <= 2 || inputs.iter().copied().fold(Letters::default(), Letters::or) == output {
        return Ok(all_at_once);
    }
    let search = Search {
        output,
        sizes,
        memory_limit: memory_limit.unwrap_or_else(|| {
            let terms = terms.inputs.iter().chain([&terms.output]);
            let sizes = terms.map(|term| sizes.product(term.chars()));
            sizes.max().expect("there is at least the output")
        }),
    };
    match name {
        "greedy" => Ok(search.greedy(inputs)),
        "optimal" => Ok(search.optimal(inputs)),
        _ => Err(Error::new(
            ErrorKind::Key,
            format!("Path name {name} not found"),
        )),
    }
}

/// How many operations a step takes (`_flop_count`).
fn cost(letters: Letters, is_inner: bool, operands: usize, sizes: &Sizes) -> Size {
    let factor = operands.saturating_sub(1).max(1) + usize::from(is_inner);
    sizes.product(letters.iter()).saturating_mul(factor as Size)
}

/// What a step does to the operands (`_find_contraction`).
struct Contraction {
    result: Letters,
    /// The other operands, and the result.
    remaining: Vec<Letters>,
    /// All axes of the operands of this step.
    letters: Letters,
    cost: Size,
}

impl Contraction {
    fn new(positions: &[usize], inputs: &[Letters], output: Letters, sizes: &Sizes) -> Self {
        let mut letters = Letters::default();
        let mut needed = output;
        let mut remaining = Vec::with_capacity(inputs.len());
        for (i, &input) in inputs.iter().enumerate() {
            if positions.contains(&i) {
                letters = letters.or(input);
            } else {
                remaining.push(input);
                needed = needed.or(input);
            }
        }
        let result = needed.and(letters);
        remaining.push(result);
        let is_inner = !letters.without(result).is_empty();
        Contraction {
            result,
            remaining,
            letters,
            cost: cost(letters, is_inner, positions.len(), sizes),
        }
    }
}

fn steps(path: &[Vec<usize>], terms: &Terms, sizes: &Sizes) -> Result<Vec<Step>> {
    let output = Letters::of(&terms.output);
    let mut inputs = terms.inputs.clone();
    let mut sets: Vec<Letters> = inputs.iter().map(|term| Letters::of(term)).collect();
    let mut steps = Vec::with_capacity(path.len());
    for (i, positions) in path.iter().enumerate() {
        // From right to left, so that the others keep their places.
        let mut operands = positions.clone();
        operands.sort_unstable_by(|a, b| b.cmp(a));
        let contraction = Contraction::new(&operands, &sets, output, sizes);
        let mut taken = Vec::with_capacity(operands.len());
        for &operand in &operands {
            if operand >= inputs.len() {
                return Err(Error::index("pop index out of range"));
            }
            taken.push(inputs.remove(operand));
        }
        let result: String = if i + 1 == path.len() {
            terms.output.clone()
        } else {
            let mut letters: Vec<char> = contraction.result.iter().collect();
            letters.sort_by_key(|&letter| sizes.get(letter));
            letters.into_iter().collect()
        };
        inputs.push(result.clone());
        steps.push(Step {
            operands,
            subscripts: format!("{}->{result}", taken.join(",")),
            remaining: inputs.clone(),
            letters: contraction.letters,
            cost: contraction.cost,
            size: sizes.product(contraction.result.iter()),
        });
        sets = contraction.remaining;
    }
    if inputs.len() != 1 {
        return Err(Error::runtime(format!(
            "Invalid einsum_path is specified: {} more operands has to be contracted.",
            inputs.len() - 1
        )));
    }
    Ok(steps)
}

/// What stays the same while looking for the best order.
struct Search<'a> {
    output: Letters,
    sizes: &'a Sizes,
    memory_limit: Size,
}

/// A pair that could be next.
#[derive(Clone)]
struct Candidate {
    /// How much larger the result is than the operands. The smallest one is the best.
    growth: Size,
    cost: Size,
    pair: [usize; 2],
    remaining: Vec<Letters>,
}

impl Search<'_> {
    fn contraction(&self, positions: &[usize], inputs: &[Letters]) -> Contraction {
        Contraction::new(positions, inputs, self.output, self.sizes)
    }

    /// Whether the result of a step may be that large.
    fn is_allowed(&self, contraction: &Contraction) -> bool {
        self.sizes.product(contraction.result.iter()) <= self.memory_limit
    }

    /// `_optimal_path`: tries everything.
    fn optimal(&self, inputs: Vec<Letters>) -> Vec<Vec<usize>> {
        let n = inputs.len();
        let mut found = vec![(0, Vec::new(), inputs)];
        for left in (2..=n).rev() {
            let mut next = Vec::new();
            for (cost, path, remaining) in &found {
                for pair in pairs(left) {
                    let contraction = self.contraction(&pair, remaining);
                    if self.is_allowed(&contraction) {
                        let cost = contraction.cost.saturating_add(*cost);
                        let path = [&path[..], &[pair.to_vec()]].concat();
                        next.push((cost, path, contraction.remaining));
                    }
                }
            }
            if next.is_empty() {
                // No pair is small enough: the rest in one step.
                let mut path = cheapest(found);
                path.push((0..left).collect());
                return path;
            }
            found = next;
        }
        cheapest(found)
    }

    /// `_greedy_path`: always takes what looks best at the moment.
    fn greedy(&self, mut inputs: Vec<Letters>) -> Vec<Vec<usize>> {
        let n = inputs.len();
        let naive_cost = self.contraction(&(0..n).collect::<Vec<_>>(), &inputs).cost;
        let mut new_pairs: Vec<[usize; 2]> = pairs(n).collect();
        let mut known: Vec<Candidate> = Vec::new();
        let mut path = Vec::new();
        let mut path_cost: Size = 0;
        for _ in 1..n {
            let budget = naive_cost - path_cost;
            let candidate = |&pair: &[usize; 2]| self.candidate(pair, &inputs, budget);
            let have_common_axis = |&&[i, j]: &&[usize; 2]| !inputs[i].and(inputs[j]).is_empty();
            let related = new_pairs.iter().filter(have_common_axis);
            known.extend(related.filter_map(candidate));
            if known.is_empty() {
                // Outer products are the last resort.
                let all: Vec<_> = pairs(inputs.len()).collect();
                known.extend(all.iter().filter_map(candidate));
            }
            let best = known.iter().min_by_key(|known| (known.growth, known.cost));
            let Some(best) = best.cloned() else {
                path.push((0..inputs.len()).collect());
                break;
            };
            known = known
                .into_iter()
                .filter_map(|candidate| candidate.after(&best))
                .collect();
            path.push(best.pair.to_vec());
            path_cost = path_cost.saturating_add(best.cost);
            inputs = best.remaining;
            let last = inputs.len() - 1;
            new_pairs = (0..last).map(|i| [i, last]).collect();
        }
        path
    }

    /// `_parse_possible_contraction`: nothing if it takes too much memory or time.
    fn candidate(&self, pair: [usize; 2], inputs: &[Letters], budget: Size) -> Option<Candidate> {
        let contraction = self.contraction(&pair, inputs);
        if !self.is_allowed(&contraction) || contraction.cost > budget {
            return None;
        }
        let size = |letters: Letters| self.sizes.product(letters.iter());
        let [a, b] = pair.map(|i| size(inputs[i]));
        Some(Candidate {
            growth: size(contraction.result) - a.saturating_add(b),
            cost: contraction.cost,
            pair,
            remaining: contraction.remaining,
        })
    }
}

impl Candidate {
    /// The same pair after the step `best`, if that did not use one of the two
    /// (`_update_other_results`).
    fn after(mut self, best: &Candidate) -> Option<Candidate> {
        let [x, y] = self.pair;
        let [first, second] = best.pair;
        if best.pair.contains(&x) || best.pair.contains(&y) {
            return None;
        }
        let before = |position: usize| usize::from(position > x) + usize::from(position > y);
        self.remaining.remove(second - before(second));
        self.remaining.remove(first - before(first));
        let result = *best.remaining.last().expect("there is always the result");
        self.remaining.insert(self.remaining.len() - 1, result);
        let removed = |place: usize| usize::from(place > first) + usize::from(place > second);
        self.pair = [x - removed(x), y - removed(y)];
        Some(self)
    }
}

/// `itertools.combinations(range(n), 2)`
fn pairs(n: usize) -> impl Iterator<Item = [usize; 2]> {
    (0..n).flat_map(move |i| (i + 1..n).map(move |j| [i, j]))
}

fn cheapest(paths: Vec<(Size, Vec<Vec<usize>>, Vec<Letters>)>) -> Vec<Vec<usize>> {
    let best = paths.into_iter().min_by_key(|(cost, ..)| *cost);
    best.expect("there is always one").1
}
