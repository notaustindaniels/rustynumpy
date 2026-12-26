//! A script of steps with one iterator, as in `tools/golden/nditer_sessions.py`.

use rustynumpy_core::create::{self, CopytoOpts, copyto_with};
use rustynumpy_core::dtype::TypeNum;
use rustynumpy_core::iter::{
    IterFlags, IterOperand, NEW_AXIS, NdIter, NdIterOpts, OpFlags, OpOrigin, nested_iters,
};
use rustynumpy_core::ufunc::UFuncOpts;
use rustynumpy_core::umath::ufuncs;
use rustynumpy_core::{Casting, Index, NdArray, Order, Result};
use rustynumpy_testkit::{Arg, Case, Value};

/// The value, or the error as a tuple.
fn attempt<T: Into<Value>>(f: impl FnOnce() -> Result<T>) -> Value {
    match f() {
        Ok(v) => v.into(),
        Err(e) => ("Err", e.kind().python_name(), e.message().to_string()).into(),
    }
}

fn is_list(arg: &Arg<'_>) -> bool {
    matches!(arg.type_name(), "list" | "tuple")
}

/// Arguments of the constructor.
struct Config {
    opts: NdIterOpts,
    /// Names of the flags, as the script looks at them.
    flags: Vec<String>,
    op_flags: Vec<Vec<String>>,
}

fn config(arg: Arg<'_>, nop: usize) -> Result<Config> {
    let strings = |a: Arg<'_>| a.items().into_iter().map(Arg::str).collect::<Vec<_>>();
    let mut config =
        Config { opts: NdIterOpts::default(), flags: vec![], op_flags: vec![vec![]; nop] };
    let opts = &mut config.opts;
    let (mut flags, mut op_flags) = (Ok(IterFlags::empty()), Ok(vec![]));
    let (mut order, mut casting) = (Ok(()), Ok(()));
    for (name, value) in arg.entries() {
        match name.as_str() {
            "flags" => {
                config.flags = strings(value);
                flags = IterFlags::from_names(&config.flags);
            }
            "op_flags" => {
                let items = value.items();
                let single = items.first().is_some_and(|a| !is_list(a));
                let lists: Vec<Vec<String>> = match single {
                    true => vec![items.into_iter().map(Arg::str).collect(); nop],
                    false => items.into_iter().map(strings).collect(),
                };
                let parsed = lists.iter().map(OpFlags::from_names);
                op_flags = match single {
                    true => parsed.take(1).collect(),
                    false => parsed.collect(),
                };
                config.op_flags = lists;
            }
            "op_dtypes" => {
                opts.op_dtypes = value.items().into_iter().map(Arg::opt_dtype).collect();
            }
            "order" => order = value.str().parse().map(|v| opts.order = v),
            "casting" => casting = value.str().parse().map(|v| opts.casting = v),
            "op_axes" => {
                let axes = |a: Arg<'_>| -> Vec<i32> {
                    let axis = |a: Arg<'_>| a.opt(Arg::i32).unwrap_or(NEW_AXIS);
                    a.items().into_iter().map(axis).collect()
                };
                let lists = value.items().into_iter().map(|a| a.opt(axes));
                opts.op_axes = Some(lists.collect());
            }
            "itershape" => opts.itershape = Some(value.isizes()),
            "buffersize" => opts.buffersize = value.isize(),
            other => panic!("unknown argument {other}"),
        }
    }
    // In the order in which NumPy looks at them.
    opts.flags = flags?;
    order?;
    casting?;
    opts.op_flags = op_flags?;
    Ok(config)
}

/// What to write in each step: operand, kind and source.
struct Write {
    op: usize,
    kind: String,
    source: i64,
}

fn writes(arg: Arg<'_>) -> Vec<Write> {
    let write = |w: Arg<'_>| {
        let [op, kind, source] = w.items().try_into().ok().unwrap();
        Write { op: op.usize(), kind: kind.str(), source: source.i64() }
    };
    arg.items().into_iter().map(write).collect()
}

/// Lengths, offsets and strides of the values.
type Places = Vec<(usize, Option<isize>, Option<isize>)>;

/// Values, positions and indices in the order of the steps.
struct Record {
    values: Vec<(Vec<NdArray>, Places)>,
    index: Vec<isize>,
    multi_index: Vec<Value>,
    iterindex: Vec<isize>,
}

impl Record {
    fn finish(self, end: Value) -> Result<Value> {
        let values = self.values.into_iter().map(|(data, places)| {
            let data = match data.is_empty() {
                true => None,
                false => Some(create::concatenate(&data, 0)?),
            };
            Ok((data, places))
        });
        let values = values.collect::<Result<Vec<_>>>()?;
        Ok((end, values, self.index, self.multi_index, self.iterindex).into())
    }
}

/// First address of the elements and the one after the last.
fn extent(a: &NdArray) -> (usize, usize) {
    let (mut low, mut high) = (a.data_ptr().addr() as isize, a.data_ptr().addr() as isize);
    if a.size() == 0 {
        return (low as usize, low as usize);
    }
    for (&n, &s) in a.shape().iter().zip(a.strides()) {
        let last = (n as isize - 1) * s;
        low += last.min(0);
        high += last.max(0);
    }
    (low as usize, high as usize + a.itemsize())
}

fn offset(v: &NdArray, from: &NdArray) -> isize {
    v.data_ptr().addr().wrapping_sub(from.data_ptr().addr()) as isize
}

struct Session {
    it: NdIter,
    nop: usize,
    index: bool,
}

impl Session {
    fn new(it: NdIter, config: &Config) -> Result<Session> {
        let nop = it.nop()?;
        let has = |flag: &str| config.flags.iter().any(|f| f == flag);
        let index = !has("buffered") && it.has_index()?;
        Ok(Session { nop, index, it })
    }

    fn copy(&self) -> Result<Session> {
        Ok(Session { it: self.it.copy()?, nop: self.nop, index: self.index })
    }

    fn operands(&self) -> Result<Vec<Option<NdArray>>> {
        let origins = self.it.op_origins()?;
        let one = |(a, _origin): (NdArray, OpOrigin)| Some(a);
        Ok(self.it.operands()?.into_iter().zip(origins).map(one).collect())
    }

    fn record(&self) -> Record {
        let values = (0..self.nop).map(|_| Default::default()).collect();
        Record { values, index: vec![], multi_index: vec![], iterindex: vec![] }
    }

    fn observe(&self, record: &mut Record, writes: &[Write], step: usize) -> Result<()> {
        let values = self.it.values()?;
        for ((v, operand), (data, places)) in
            values.iter().zip(self.operands()?).zip(&mut record.values)
        {
            data.push(v.copy_order(Order::C)?.reshape(-1)?);
            let inside = |a: &NdArray| {
                let ((low, high), p) = (extent(a), v.data_ptr().addr());
                ((low <= p && p < high || v.size() == 0) && v.dtype().num() != TypeNum::VString)
                    .then(|| if v.size() == 0 { 0 } else { offset(v, a) })
            };
            let stride = (v.ndim() > 0 && v.size() > 1).then(|| v.strides()[0]);
            places.push((v.size(), operand.as_ref().and_then(inside), stride));
        }
        if self.index {
            record.index.push(self.it.index()?);
        }
        if self.it.has_multi_index()? {
            record.multi_index.push(self.it.multi_index()?[..].into());
        }
        record.iterindex.push(self.it.iterindex()?);
        for w in writes {
            let (target, source) = (&values[w.op], w.source as usize);
            match w.kind.as_str() {
                "set" => target.set_i(Index::Ellipsis, step as i64 % 100 + w.source)?,
                "copy" => {
                    let opts = CopytoOpts { casting: Casting::Unsafe, ..Default::default() };
                    copyto_with(target, &values[source], &opts)?;
                }
                "add" => {
                    let opts = UFuncOpts {
                        out: [Some(target.clone())].into_iter().collect(),
                        casting: Casting::Unsafe,
                        ..Default::default()
                    };
                    ufuncs::ADD.call_with(&[target.into(), (&values[source]).into()], &opts)?;
                }
                other => panic!("unknown kind {other}"),
            }
        }
        Ok(())
    }

    fn walk(&self, limit: usize, writes: &[Write]) -> Result<Value> {
        let mut record = self.record();
        let end = attempt(|| {
            let mut step = 0;
            while !self.it.finished() && step < limit {
                self.observe(&mut record, writes, step)?;
                self.it.iternext()?;
                step += 1;
            }
            Ok(self.it.finished())
        });
        record.finish(end)
    }

    fn info(&self) -> Value {
        let it = &self.it;
        Value::Tuple(vec![
            attempt(|| it.ndim()),
            attempt(|| it.nop()),
            attempt(|| it.shape()),
            attempt(|| it.itersize()),
            attempt(|| it.iterrange()),
            attempt(|| Ok(Value::from(&it.dtypes()?[..]))),
            attempt(|| it.has_index()),
            attempt(|| it.has_multi_index()),
            attempt(|| it.has_delayed_bufalloc()),
            attempt(|| it.iterationneedsapi()),
            it.finished().into(),
            attempt(|| it.iterindex()),
            attempt(|| Ok(Value::from(&it.multi_index()?[..]))),
            match self.index || !it.has_index().unwrap_or(false) {
                true => attempt(|| it.index()),
                false => Value::None,
            },
        ])
    }

    fn layouts(&self) -> Value {
        let operands = attempt(|| {
            let describe = |a: NdArray| {
                let strides = (a.size() > 0).then(|| Value::from(a.strides()));
                (a.dtype(), a.shape(), strides, a.is_writeable()).into()
            };
            let operands = self.operands()?.into_iter();
            Ok(operands.map(|a| a.map(describe)).collect::<Vec<Option<Value>>>())
        });
        let views = attempt(|| {
            let view = |(v, operand): (NdArray, Option<NdArray>)| -> Value {
                let strides =
                    v.shape().iter().zip(v.strides()).map(|(&n, &s)| (n > 1).then_some(s));
                let strides = strides.map(Value::from).collect();
                let some = v.size() > 0;
                let offset = operand.filter(|_| some).map(|a| offset(&v, &a));
                (v.dtype(), v.shape(), some.then_some(Value::Tuple(strides)), offset).into()
            };
            let views = self.it.itviews()?.into_iter().zip(self.operands()?);
            Ok(views.map(view).collect::<Vec<_>>())
        });
        (operands, views).into()
    }

    fn outputs(&self) -> Result<Vec<Option<NdArray>>> {
        let copy = |a: Option<NdArray>| a.map(|a| a.copy_order(Order::K)).transpose();
        self.operands()?.into_iter().map(copy).collect()
    }

    fn step(&self, args: Vec<Arg<'_>>) -> Result<Value> {
        let mut args = args.into_iter();
        let name = args.next().unwrap().str();
        let mut next = || args.next().unwrap();
        let it = &self.it;
        match name.as_str() {
            "walk" => return self.walk(next().usize(), &writes(next())),
            "copy" => {
                let other = self.copy()?;
                let out = other.walk(next().usize(), &writes(next()));
                other.it.close()?;
                return out;
            }
            "info" => return Ok(self.info()),
            "layouts" => return Ok(self.layouts()),
            "debug" => return Ok(comparable(&it.debug_text()?).into()),
            "outputs" => return Ok(self.outputs()?.into()),
            "goto" => it.set_iterindex(next().isize())?,
            "range" => it.set_iterrange(next().isize(), next().isize())?,
            "set_index" => it.set_index(next().isize())?,
            "set_multi_index" => {
                let index: Vec<_> = args.map(Arg::isize).collect();
                it.set_multi_index(&index)?;
            }
            "iternext" => return Ok(it.iternext()?.into()),
            "next" => {
                let Some(values) = it.next_values().transpose()? else { return Ok(Value::None) };
                let values = values.iter().map(|v| v.copy_order(Order::C));
                let values = values.collect::<Result<Vec<_>>>()?;
                return Ok((values, attempt(|| it.iterindex())).into());
            }
            "set_value" => it.set_value(next().isize(), next().operand())?,
            "reset" => it.reset()?,
            "close" => it.close()?,
            "remove_axis" => it.remove_axis(next().isize())?,
            "remove_multi_index" => it.remove_multi_index()?,
            "enable_external_loop" => it.enable_external_loop()?,
            other => panic!("unknown step {other}"),
        }
        Ok(Value::None)
    }
}

/// The text without what cannot be compared, see `debug_text` in the generator.
fn comparable(text: &str) -> String {
    let mut parts = text.split("0x");
    let mut out = parts.next().unwrap_or_default().to_owned();
    for part in parts {
        out.push('P');
        out.push_str(part.trim_start_matches(|c: char| c.is_ascii_hexdigit()));
    }
    let mut names = vec!["TransferData"];
    if out.contains("IterSize: 1\n") {
        names.push("Index Stride");
    }
    if out.contains("IterSize: 0\n") {
        names.push("User/buffer ptrs");
    }
    if out.contains("DELAYBUF") {
        names.extend(["BufIterEnd", "REDUCE Pos", "REDUCE OuterSize", "REDUCE Outer Ptrs"]);
        names.push("User/buffer ptrs");
    }
    let shorten = |line: &str| match line.split_once(':') {
        Some((name, _)) if names.iter().any(|n| name.ends_with(n)) => format!("{name}:"),
        _ => line.to_owned(),
    };
    out.split('\n').map(shorten).collect::<Vec<_>>().join("\n")
}

/// The operands. The generators never use different objects for the same elements.
fn operands(arg: Arg<'_>) -> Vec<IterOperand> {
    let arrays: Vec<_> = arg.items().into_iter().map(Arg::opt_array).collect();
    let layout = |a: &NdArray| (a.data_ptr().addr(), a.shape().to_vec(), a.strides().to_vec());
    let layouts: Vec<_> = arrays.iter().map(|a| a.as_ref().map(layout)).collect();
    let same = |i: usize| 1 + layouts.iter().position(|l| *l == layouts[i]).unwrap();
    let operand = |(i, a): (usize, Option<NdArray>)| {
        a.map(|a| IterOperand::with_identity(a, same(i))).unwrap_or_default()
    };
    arrays.into_iter().enumerate().map(operand).collect()
}

/// Constructor and script.
pub fn session(case: &Case) -> Result<Value> {
    let operands = operands(case.arg(0));
    let script = case.arg(2);
    // Read, even if the constructor fails.
    let _ = script.value();
    let config = config(case.arg(1), operands.len())?;
    let it = NdIter::with(operands, &config.opts)?;
    let session = Session::new(it, &config)?;
    let steps = case.arg(2).items().into_iter();
    let out: Vec<_> = steps.map(|step| attempt(|| session.step(step.items()))).collect();
    drop(session);
    Ok(out.into())
}

/// The steps of the innermost iterator, for all positions of the outer ones.
pub fn nested(case: &Case) -> Result<Value> {
    let operands = operands(case.arg(0));
    let axes: Vec<Vec<isize>> = case.arg(1).items().into_iter().map(Arg::isizes).collect();
    let (limit, writes) = (case.arg(3).usize(), writes(case.arg(4)));
    let config = config(case.arg(2), operands.len())?;
    let its = nested_iters(operands, &axes, &config.opts)?;
    let sessions = its.iter().map(|it| Session::new(it.clone_handle(), &config));
    let s = sessions.collect::<Result<Vec<_>>>()?;
    let last = s.last().unwrap();
    let mut record = last.record();

    fn level(s: &[Session], record: &mut Record, limit: usize, writes: &[Write]) -> Result<()> {
        while !s[0].it.finished() && record.iterindex.len() < limit {
            match s.len() {
                1 => s[0].observe(record, writes, record.iterindex.len())?,
                _ => level(&s[1..], record, limit, writes)?,
            }
            s[0].it.iternext()?;
        }
        Ok(())
    }

    let end = attempt(|| level(&s, &mut record, limit, &writes));
    let info: Vec<_> = s.iter().map(Session::info).collect();
    let Value::Tuple(mut layouts) = last.layouts() else { unreachable!() };
    let record = record.finish(end)?;
    let outputs = s[0].outputs()?;
    its.iter().try_for_each(NdIter::close)?;
    Ok((info, layouts.swap_remove(0), record, outputs).into())
}
