"""All that has to do with text: strings, dates, and reading and writing of numbers and files."""

from areas import binaryfiles, datetimes, formatting, stringdtype, strings, textfiles

PARTS = {strings: 5, stringdtype: 5, datetimes: 6, textfiles: 4, binaryfiles: 2, formatting: 1}


def case(rng):
    return rng.choices(list(PARTS), PARTS.values())[0].case(rng)
