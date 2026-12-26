//! Reads the environment variables that set the harness up.
//!
//! A variable with a value that makes no sense is an error, rather than ignored: a run with the
//! wrong settings looks just like one with the right ones.

use std::{env::var, fmt::Display, str::FromStr};

/// Whether the switch `name` is on: set to anything but `0` or nothing.
pub fn is_on(name: &str) -> bool {
    text(name).is_some_and(|value| value != "0")
}

/// The text of `name`, or `None` if it's unset or empty.
fn text(name: &str) -> Option<String> {
    var(name).ok().filter(|value| !value.is_empty())
}

/// The value of `name`, or `None` if it's unset or empty.
pub fn value<T: FromStr<Err: Display>>(name: &str) -> Option<T> {
    text(name).map(|text| parse(name, &text, &text))
}

/// The numbers in `name`, separated by commas, or `None` if it's unset or empty.
pub fn list<const N: usize>(name: &str) -> Option<[f32; N]> {
    let text = text(name)?;
    let numbers: Vec<f32> = text
        .split(',')
        .map(|number| parse(name, &text, number))
        .collect();
    let count = numbers.len();
    Some(
        numbers
            .try_into()
            .unwrap_or_else(|_| panic!("`{name}={text}` has {count} numbers, not {N}")),
    )
}

/// The one of `choices` that `name` names, or `None` if it's unset or empty.
pub fn choice<T: Copy>(name: &str, choices: &[(&str, T)]) -> Option<T> {
    let text = text(name)?;
    let chosen = choices.iter().find(|(choice, _)| *choice == text);
    let Some((_, value)) = chosen else {
        let names: Vec<_> = choices.iter().map(|(choice, _)| *choice).collect();
        panic!("`{name}={text}` is none of {}", names.join(", "));
    };
    Some(*value)
}

/// `SSR_GPU_TIMING`: whether to time the passes on the GPU.
pub fn timing() -> bool {
    is_on("SSR_GPU_TIMING")
}

fn parse<T: FromStr<Err: Display>>(name: &str, text: &str, part: &str) -> T {
    part.parse()
        .unwrap_or_else(|error| panic!("`{name}={text}`: can't read `{part}`: {error}"))
}
