//! Warnings, and what a program can do with them.

use rustynumpy as np;
use rustynumpy::prelude::*;
use std::sync::mpsc::channel;
use std::thread;

/// What the warnings say that a function causes.
fn warnings<R>(f: impl FnOnce() -> np::Result<R>) -> Vec<String> {
    let (result, warnings) = np::warnings::catch(f);
    assert!(result.is_ok());
    warnings
        .iter()
        .map(np::warnings::Warning::to_string)
        .collect()
}

/// The same as in NumPy. Only numbers that are too close to zero are ignored.
#[test]
fn floating_point_errors() {
    let a = np::array([1.0, 0.0, -1.0, 1e200]);
    let nothing = [""; 0];
    let overflow = |name| [format!("RuntimeWarning: overflow encountered in {name}")];

    let divide = "RuntimeWarning: divide by zero encountered in divide";
    assert_eq!(warnings(|| np::divide(1.0, &a)), [divide]);
    let invalid = "RuntimeWarning: invalid value encountered in divide";
    assert_eq!(warnings(|| np::divide(&a, 0.0)), [divide, invalid]);
    assert_eq!(warnings(|| Ok(1.0 / &a)), [divide]);
    assert_eq!(warnings(|| np::multiply(&a, &a)), overflow("multiply"));
    assert_eq!(warnings(|| np::multiply(1e-200, [1e-200])), nothing);
    assert_eq!(warnings(|| np::sum([1e308, 1e308], ())), overflow("reduce"));
    assert_eq!(
        warnings(|| np::cumsum([1e308, 1e308], ())),
        overflow("accumulate")
    );
    assert_eq!(warnings(|| np::dot([1e308], [10.0])), overflow("dot"));
    assert_eq!(warnings(|| a.astype("f4")), overflow("cast"));
    assert_eq!(
        warnings(|| np::floor_divide(1, [0])),
        ["RuntimeWarning: divide by zero encountered in floor_divide"]
    );
    assert_eq!(
        warnings(|| np::isclose(f64::INFINITY, [f64::INFINITY, 1.0], ())),
        nothing
    );
    assert_eq!(
        warnings(|| np::array([np::complex128::new(1.0, 2.0)]).astype("f8")),
        ["ComplexWarning: Casting complex values to real discards the imaginary part"]
    );

    let ignore = np::ErrState::all(np::ErrMode::Ignore);
    assert_eq!(
        warnings(|| np::errstate(ignore, || np::divide(1.0, &a))),
        nothing
    );
    let underflow = np::geterr().under(np::ErrMode::Warn);
    assert_eq!(
        warnings(|| np::errstate(underflow, || np::multiply(1e-200, [1e-200]))),
        ["RuntimeWarning: underflow encountered in multiply"]
    );
}

/// Each call of `catch` gets those that it causes itself.
#[test]
fn collections_in_collections() {
    let a = np::array([0.0]);
    let (inner, outer) = np::warnings::catch(|| {
        let _ = np::divide(1.0, &a);
        let ((), inner) = np::warnings::catch(|| drop(np::log(&a)));
        drop(np::sqrt(-1.0));
        inner
    });
    let messages =
        |list: &[np::warnings::Warning]| list.iter().map(|w| w.message.clone()).collect::<Vec<_>>();
    assert_eq!(messages(&inner), ["divide by zero encountered in log"]);
    assert_eq!(
        messages(&outer),
        [
            "divide by zero encountered in divide",
            "invalid value encountered in sqrt"
        ]
    );
    let result = std::panic::catch_unwind(|| np::warnings::catch(|| np::array([1, 2]) + [1, 2, 3]));
    assert!(result.is_err());
    assert_eq!(warnings(|| np::log([0.0])).len(), 1);
}

/// A handler gets the warnings of all threads, but not those that somebody catches. It may
/// cause warnings itself, and install another handler.
#[test]
fn handlers() {
    let (send, receive) = channel();
    let me = thread::current().id();
    np::warnings::set_handler(move |warning| {
        // Other tests run at the same time.
        if thread::current().id() != me {
            return;
        }
        send.send(warning.to_string()).unwrap();
        if warning.message.ends_with("sqrt") {
            np::warnings::set_handler(|_| {});
        } else {
            np::sqrt(-1.0).unwrap();
        }
    });
    let a = np::array([0.0]);
    assert_eq!(warnings(|| np::divide(1.0, &a)).len(), 1);
    np::log(&a).unwrap();
    np::divide(1.0, &a).unwrap();
    assert_eq!(
        receive.iter().collect::<Vec<_>>(),
        [
            "RuntimeWarning: divide by zero encountered in log",
            "RuntimeWarning: invalid value encountered in sqrt"
        ]
    );
}

#[test]
fn old_functions_for_random_numbers() {
    let mut state = np::random::RandomState::new(1).unwrap();
    assert_eq!(
        warnings(|| state.random_integers(1, 6, 10)),
        [
            "DeprecationWarning: This function is deprecated. Please call randint(1, 6 + 1) \
             instead"
        ]
    );
    let swapped = np::random::Draw::new().dtype(">i4");
    assert_eq!(
        warnings(|| state.randint(0..10, swapped)),
        [
            "DeprecationWarning: Providing a dtype with a non-native byteorder is not supported. \
             If you require platform-independent byteorder, call byteswap when required.\nIn \
             future version, providing byteorder will raise a ValueError"
        ]
    );
}

#[test]
fn covariance_that_is_not_valid() {
    let text = "RuntimeWarning: covariance is not symmetric positive-semidefinite.";
    let cov = [[1.0, 2.0], [2.0, 1.0]];
    let mut rng = np::random::default_rng(1).unwrap();
    assert_eq!(
        warnings(|| rng.multivariate_normal([0, 0], cov, ())),
        [text]
    );
}

/// The settings are those of a thread.
#[test]
fn settings_of_other_threads() {
    let strict = np::ErrState::all(np::ErrMode::Raise);
    np::errstate(strict, || {
        assert!(np::divide(1.0, [0.0]).is_err());
        thread::spawn(|| assert!(np::divide(1.0, [0.0]).is_ok()))
            .join()
            .unwrap();
        assert_eq!(np::geterr(), strict);
    });
    assert_eq!(np::geterr(), np::ErrState::default());
    let _: Array = np::divide(1.0, [0.0]).unwrap();
}
