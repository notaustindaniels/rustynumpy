//! Text of masked arrays with print options, as `_text` of `tools/golden/ma_scenario.py` makes it.

use std::str::FromStr;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use rustynumpy_core::printing::{
    FormatFn, FormatterKey, Formatters, Legacy, PrintOpts, printoptions, scalar_repr, scalar_str,
};
use rustynumpy_core::{Error, Result};
use rustynumpy_ma::array::{MASKED_PRINT_OPTION, MaTextOpts};
use rustynumpy_ma::{MASKED, MaskedArray, MaskedValue};
use rustynumpy_testkit::{Arg, Value};

use super::{Args, record};

/// `FORMATTERS` of `tools/golden/printing_calls.py`
fn formatter(name: &str) -> FormatFn {
    match name {
        "angle" => Arc::new(|x| Ok(format!("<{}>", scalar_str(x)?))),
        "repr" => Arc::new(scalar_repr),
        "wide" => Arc::new(|x| Ok(format!("日本 {}\u{3000}", scalar_str(x)?))),
        "fail" => Arc::new(|x| Err(Error::value(format!("cannot print {}", scalar_str(x)?)))),
        "dots" => Arc::new(|_| Ok("...".to_owned())),
        other => panic!("unknown formatter {other}"),
    }
}

fn formatters(arg: Arg) -> Formatters {
    let mut all = Formatters::new();
    for (key, f) in arg.entries() {
        let key = FormatterKey::from_name(&key).expect("a key that NumPy knows");
        all = all.with_shared(key, formatter(&f.str()));
    }
    all
}

fn parse<T: FromStr<Err = Error>>(arg: Arg) -> Result<Option<T>> {
    arg.opt_str().map(|s| s.parse()).transpose()
}

fn print_opts(arg: Arg) -> Result<PrintOpts> {
    let mut o = PrintOpts::default();
    for (name, v) in arg.entries() {
        match &name[..] {
            "precision" => o.precision = v.opt_isize(),
            "threshold" => o.threshold = v.opt_f64(),
            "edgeitems" => o.edgeitems = v.opt_isize(),
            "linewidth" => o.linewidth = v.opt_isize(),
            "suppress" => o.suppress = v.opt(|v| v.bool()),
            "nanstr" => o.nanstr = v.opt_str(),
            "infstr" => o.infstr = v.opt_str(),
            "formatter" => o.formatter = v.opt(formatters),
            "sign" => o.sign = parse(v)?,
            "floatmode" => o.floatmode = parse(v)?,
            "legacy" => {
                o.legacy = match v.value() {
                    Value::Bool(false) => Some(Legacy::Off),
                    _ => parse(v)?,
                }
            }
            _ => panic!("unknown print option {name}"),
        }
    }
    Ok(o)
}

/// Texts depend on a global option, and tests run at the same time.
pub fn option_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Changes of the global option end with the step, also if it panics.
struct Reset;
impl Drop for Reset {
    fn drop(&mut self) {
        MASKED_PRINT_OPTION.set_display("--");
        MASKED_PRINT_OPTION.enable(true);
    }
}

pub fn text(op: &str, x: &MaskedArray, args: &Args) -> Result<String> {
    let get = |name| args.get(usize::MAX, name).filter(|v| !v.is_none());
    let options = get("options").map_or(Ok(PrintOpts::default()), print_opts)?;
    let _lock = option_lock();
    let _reset = Reset;
    if let Some(v) = get("display") {
        MASKED_PRINT_OPTION.set_display(v.str());
    }
    if let Some(v) = get("enabled") {
        MASKED_PRINT_OPTION.enable(v.bool());
    }
    let mut opts = MaTextOpts::default();
    if let Some(v) = get("name") {
        opts.class_name = v.str();
    }
    if let Some(v) = get("widths") {
        let widths = v.isizes();
        (opts.print_width, opts.print_width_1d) = (widths[0] as usize, widths[1] as usize);
    }
    printoptions(&options, |_| match op {
        "str" => x.to_str_with(&opts),
        "repr" => x.to_repr_with(&opts),
        "format" => x.format(&args.arg(0).str()),
        "record_str" => record(x, &args.arg(0))?.to_str(),
        "record_repr" => Ok(format!("{:?}", record(x, &args.arg(0))?)),
        "format_get" => {
            let spec = args.arg(1).str();
            match x.index(&args.arg(0).index())? {
                MaskedValue::Masked => MASKED.format(&spec),
                MaskedValue::Record(r) => r.format(&spec),
                v => panic!("{v:?} is no masked value"),
            }
        }
        op => panic!("unknown text {op}"),
    })?
}
