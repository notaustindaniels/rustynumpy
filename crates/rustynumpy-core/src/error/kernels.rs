//! Conversions from the errors of the kernel crates for text, numbers and random numbers.

use super::{Error, ErrorKind, UnicodeDecodeError};

impl From<rnp_text::Error> for Error {
    #[cold]
    fn from(error: rnp_text::Error) -> Error {
        use rnp_text::ErrorKind as Kind;
        let kind = match error.kind() {
            Kind::Value => ErrorKind::Value,
            Kind::Type => ErrorKind::Type,
            Kind::Overflow => ErrorKind::Overflow,
            Kind::Memory => ErrorKind::Memory,
            Kind::Os => ErrorKind::Os,
            _ => ErrorKind::Runtime,
        };
        Error::new(kind, error.message().to_owned())
    }
}

impl From<rnp_format::error::Error> for Error {
    #[cold]
    fn from(error: rnp_format::error::Error) -> Error {
        use rnp_format::error::ErrorKind as Kind;
        if let Some(details) = error.undecodable_details() {
            return Error::unicode_decode(UnicodeDecodeError {
                encoding: "utf-8",
                object: details.object.clone(),
                range: details.range.clone(),
                reason: details.reason,
            });
        }
        let kind = match error.kind() {
            Kind::ValueError => ErrorKind::Value,
            Kind::TypeError => ErrorKind::Type,
            Kind::OverflowError => ErrorKind::Overflow,
            Kind::RuntimeError => ErrorKind::Runtime,
            Kind::UnicodeDecodeError => ErrorKind::UnicodeDecode,
        };
        Error::new(kind, error.message().to_owned())
    }
}

impl From<rnp_random::RandomError> for Error {
    #[cold]
    fn from(error: rnp_random::RandomError) -> Error {
        use rnp_random::ErrorKind as Kind;
        let kind = match error.kind() {
            Kind::Value => ErrorKind::Value,
            Kind::Type => ErrorKind::Type,
            Kind::Overflow => ErrorKind::Overflow,
            Kind::Memory => ErrorKind::Memory,
        };
        Error::new(kind, error.message().to_owned())
    }
}
