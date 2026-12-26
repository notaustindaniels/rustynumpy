//! `savetxt`.

use std::io::Read;

use flate2::read::MultiGzDecoder;
use rustynumpy_core::Result;
use rustynumpy_core::io::text::{
    SaveFormat, SavetxtOpts, savetxt_to, savetxt_to_string, savetxt_with,
};
use rustynumpy_testkit::{Arg, Case, Outcome, Value, golden, unknown};

use super::common::{Work, causes};
use super::genfromtxt::strings;

fn options(case: &Case) -> SavetxtOpts {
    let default = SavetxtOpts::default();
    SavetxtOpts {
        fmt: case.kwarg_or("fmt", default.fmt, |arg| match arg.value() {
            Value::Str(_) => SaveFormat::Line(arg.str()),
            _ => SaveFormat::Columns(strings(arg)),
        }),
        delimiter: case.kwarg_or("delimiter", default.delimiter, Arg::str),
        newline: case.kwarg_or("newline", default.newline, Arg::str),
        header: case.kwarg_or("header", default.header, Arg::str),
        footer: case.kwarg_or("footer", default.footer, Arg::str),
        comments: case.kwarg_or("comments", default.comments, Arg::str),
        encoding: case.kwarg_or("encoding", None, Arg::opt_str),
        ..Default::default()
    }
}

fn call(case: &Case) -> Result<Outcome> {
    let opts = options(case);
    match case.op() {
        "savetxt" => {
            let x = case.arg(1).array();
            let work = Work::new();
            let kind = case.arg(0).str();
            Ok(match kind.as_str() {
                "str" => Value::str(&savetxt_to_string(x, &opts)?),
                "bytes" => {
                    let mut out = Vec::new();
                    savetxt_to(&mut out, x, &opts)?;
                    Value::Bytes(out)
                }
                kind => {
                    let is_gz = kind == "gz";
                    let path = work.path(if is_gz { "out.txt.gz" } else { "out.txt" });
                    savetxt_with(&path, x, &opts)?;
                    let mut out = std::fs::read(&path).unwrap();
                    if is_gz {
                        let packed = std::mem::take(&mut out);
                        MultiGzDecoder::new(&packed[..]).read_to_end(&mut out).unwrap();
                    }
                    Value::Bytes(out)
                }
            })
        }
        "partial" => {
            let mut out = Vec::new();
            let errors = match savetxt_to(&mut out, case.arg(0).array(), &opts) {
                Ok(()) => Value::List(Vec::new()),
                Err(e) => causes(&e),
            };
            Ok(Value::Tuple(vec![errors, Value::Bytes(out)]))
        }
        other => unknown(other),
    }
}

#[test]
fn savetxt() {
    golden!("text_savetxt").run(call);
}
