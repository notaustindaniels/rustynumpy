use super::*;

pub const TESTS: &[(&str, Test)] = &[
    ("arange", |rng| {
        let limits = [rng.between(-9, 9) as f64, rng.between(-9, 9) as f64];
        let step = rng.pick(&[1.0, -1.0, 0.5, -2.5, 0.0, f64::NAN]);
        look(&arange(limits[0], limits[1], step, &rng.dtype())?)
    }),
    ("from_text", |rng| {
        let text = rng.pick(&[
            "1 2 3",
            "1.5,2,nan",
            "True False",
            "2024-01-01 2024-01-02",
            "1,,2",
            "",
        ]);
        let count = rng.below(5);
        let separator = rng.pick(&[" ", ",", ", "]);
        look(&from_text(
            text.as_bytes(),
            &rng.dtype(),
            rng.option(count),
            separator,
        )?)
    }),
    ("from_text_stream", |rng| {
        let text = rng.pick(&["1 2 3", "1.5,2,nan", "True False", "1,,2", "1 2 x", ""]);
        let count = rng.below(5);
        let separator = rng.pick(&[" ", ",", ", "]);
        look(&from_text_stream(
            text.as_bytes(),
            &rng.dtype(),
            rng.option(count),
            separator,
        )?)
    }),
    ("strings", |rng| {
        let array = rng.array();
        if array.dtype().kind() == crate::Kind::String {
            strings(&array)?;
        }
        Ok(())
    }),
    ("map_case", |rng| {
        let dtype = dtype(rng.pick(&["U3", ">U2", "S4", "T", "i4"])).unwrap();
        let shape = [rng.below(5), rng.below(4)];
        let method = rng.pick(&[
            CaseMethod::Upper,
            CaseMethod::Lower,
            CaseMethod::SwapCase,
            CaseMethod::Capitalize,
            CaseMethod::Title,
        ]);
        look(&map_case(&rng.of(&dtype, &shape), method)?)
    }),
];
