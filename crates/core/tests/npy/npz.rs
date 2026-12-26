//! `.npz` archives, against NumPy and Python's `zipfile`.

use std::io::{Cursor, Seek, SeekFrom};

use rustynumpy_core::io::npy::{
    LoadOpts, Loaded, NpzFile, NpzItem, SavezOpts, load_with, savez_seek_to, savez_to,
};
use rustynumpy_core::{ErrorKind, NdArray, Result};
use rustynumpy_testkit::{Case, Value, golden, unknown};

use crate::common::Work;

type Named = Vec<(String, NdArray)>;

fn arrays(case: &Case) -> (Vec<NdArray>, Named) {
    let named = case.arg(1).items().into_iter().map(|item| {
        let [name, a] = item.items().try_into().ok().unwrap();
        (name.str(), a.array())
    });
    (case.arg(0).arrays(), named.collect())
}

fn refs(named: &Named) -> Vec<(&str, &NdArray)> {
    named.iter().map(|(name, a)| (&**name, a)).collect()
}

fn item(content: Result<NpzItem>, damaged: bool) -> Value {
    match content {
        Ok(NpzItem::Array(a)) => a.into(),
        Ok(NpzItem::Bytes(b)) => Value::Bytes(b),
        Ok(other) => panic!("unexpected {other:?}"),
        Err(e)
            if damaged
                && (e.kind() == ErrorKind::Zlib || e.message().starts_with("Bad CRC-32")) =>
        {
            Value::Tuple(vec![Value::str("broken data"), Value::str("")])
        }
        Err(e) => {
            Value::Tuple(vec![Value::str(e.kind().python_name()), Value::str(&e.to_string())])
        }
    }
}

/// The names and contents of all members.
pub fn contents(case: &Case, work: &Work, damaged: bool) -> Result<Value> {
    let path = work.file("x.npz", &case.arg(0).bytes());
    let Loaded::Npz(npz) = load_with(path, &LoadOpts::default())? else {
        panic!("not an archive");
    };
    let names = npz.keys().map(Value::str).collect();
    let items = npz.values().map(|v| item(v, damaged)).collect();
    Ok(Value::Tuple(vec![Value::List(names), Value::List(items)]))
}

#[test]
fn archives() {
    let work = Work::new();
    golden!("npy_npz").run(|case| match case.op() {
        "savez" => {
            let (args, named) = arrays(case);
            let mut out = Cursor::new(case.opt_arg(2).map_or(Vec::new(), |a| a.bytes()));
            out.seek(SeekFrom::End(0)).unwrap();
            let args: Vec<&NdArray> = args.iter().collect();
            savez_seek_to(&mut out, &args, &refs(&named), &SavezOpts::default())?;
            Ok(Value::Bytes(out.into_inner()))
        }
        "savez_stream" => {
            let (args, named) = arrays(case);
            let mut out = Vec::new();
            let args: Vec<&NdArray> = args.iter().collect();
            savez_to(&mut out, &args, &refs(&named), &SavezOpts::default())?;
            Ok(Value::Bytes(out))
        }
        "load" => contents(case, &work, false),
        "load_damaged" => contents(case, &work, true),
        "load_sum" => {
            let npz = NpzFile::new(Cursor::new(case.arg(0).bytes()), &LoadOpts::default())?;
            let sum = |name| {
                let a = npz.array(name).unwrap();
                match a.dtype().itemsize() {
                    4 => a.to_vec::<u32>().unwrap().into_iter().map(i64::from).sum::<i64>(),
                    _ => a.to_vec::<f64>().unwrap().into_iter().sum::<f64>() as i64,
                }
            };
            Ok(Value::List(vec![Value::int(sum("a")), Value::int(sum("b"))]))
        }
        other => unknown(other),
    });
}
