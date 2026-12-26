//! Temporary files, and what is known of the process.

use std::fs;

use rustynumpy_core::ErrorKind;
use rustynumpy_lib::testing::*;

#[test]
fn directories() {
    let dir = tempdir_with(&TempOpts {
        prefix: Some("a'".into()),
        suffix: ".x".into(),
        ..Default::default()
    })
    .unwrap();
    let name = dir.file_name().unwrap().to_str().unwrap().to_owned();
    assert!(name.starts_with("a'") && name.ends_with(".x") && name.len() == 12, "{name}");
    assert!(dir.is_dir() && dir.is_absolute());
    #[cfg(unix)]
    {
        let mode = std::os::unix::fs::PermissionsExt::mode(&dir.metadata().unwrap().permissions());
        assert_eq!(mode & 0o777, 0o700);
    }
    fs::create_dir(dir.join("sub")).unwrap();
    fs::write(dir.join("sub/file"), "text").unwrap();

    // Files in it
    let opts = TempOpts { dir: Some(dir.to_path_buf()), ..Default::default() };
    let file = temppath_with(&opts).unwrap();
    assert!(file.is_file() && file.starts_with(&dir));
    assert!(file.file_name().unwrap().to_str().unwrap().starts_with("tmp"));
    #[cfg(unix)]
    {
        let mode = std::os::unix::fs::PermissionsExt::mode(&file.metadata().unwrap().permissions());
        assert_eq!(mode & 0o777, 0o600);
    }
    let path = file.to_path_buf();
    fs::write(&file, "text").unwrap();
    drop(file);
    assert!(!path.exists());

    // Whoever removes it before is told.
    let file = temppath_with(&opts).unwrap();
    let path = file.to_path_buf();
    fs::remove_file(&file).unwrap();
    let error = file.close().unwrap_err();
    assert_eq!(error.kind(), ErrorKind::FileNotFound);
    let expected = format!("[Errno 2] No such file or directory: \"{}\"", path.display());
    assert_eq!(error.to_string(), expected);

    let path = dir.to_path_buf();
    dir.close().unwrap();
    assert!(!path.exists());
    assert_eq!(tempdir_with(&opts).unwrap_err().kind(), ErrorKind::FileNotFound);
}

/// They are removed if a test fails, too.
#[test]
fn removed_by_panics() {
    let mut path = None;
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let dir = tempdir().unwrap();
        path = Some(dir.path().to_owned());
        assert_equal(1, 2);
    }));
    assert!(result.is_err());
    assert!(!path.unwrap().exists());
}

#[test]
fn process() {
    if cfg!(target_os = "linux") {
        assert!(memusage().unwrap().unwrap() > 1_000_000);
    } else {
        assert_eq!(memusage().unwrap_err().kind(), ErrorKind::NotImplemented);
    }
    let start = jiffies();
    assert!((0..1_000_000_000).contains(&start));
    assert!(jiffies() >= start);
}
