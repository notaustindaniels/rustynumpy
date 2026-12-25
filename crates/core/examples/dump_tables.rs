use rustynumpy_core::dtype::{LEGACY_TYPES, can_cast_types, promote_types};
fn main() {
    for a in LEGACY_TYPES {
        for b in LEGACY_TYPES {
            let p = if a.is_number() && b.is_number() {
                promote_types(a, b).map(|t| t.char())
            } else {
                None
            };
            println!(
                "{}{} {} {}",
                a.char(),
                b.char(),
                can_cast_types(a, b) as u8,
                p.unwrap_or('-')
            );
        }
    }
}
