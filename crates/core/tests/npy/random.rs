//! Random files and headers, and small changes to them.

use std::cell::Cell;

use rustynumpy_core::Result;
use rustynumpy_testkit::{Case, Value, golden};

use crate::common::Work;
use crate::{arrays, headers, maps, npz};

/// A map of a file whose size is the first argument.
fn memmap(case: &Case, work: &Work, number: usize) -> Result<Value> {
    let content: Vec<u8> = (0..case.arg(0).usize()).map(|i| (i * 7 % 251) as u8).collect();
    let path = work.file(&number.to_string(), &content);
    let map = maps::call_memmap(case, &path);
    let _ = std::fs::remove_file(&path);
    map.map_err(|e| maps::without_path(e, &path))
}

#[test]
fn random_files() {
    let work = Work::new();
    let number = Cell::new(0);
    golden!("npy_random").layout_if(|case| case.op().starts_with("load")).run(|case| {
        number.set(number.get() + 1);
        match case.op() {
            "save" | "load" | "load_file" => arrays::call(case, &work),
            "load_npz" => npz::contents(case, &work, false),
            "memmap" => memmap(case, &work, number.get()),
            _ => headers::call(case),
        }
    });
}
