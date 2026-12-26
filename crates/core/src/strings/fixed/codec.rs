//! Text encodings (`str.encode`, `bytes.decode`): the codecs of `Objects/unicodeobject.c` in
//! CPython and the error handlers of `Python/codecs.c`.

use std::fmt;
use std::sync::OnceLock;

use super::charmap::{self, UNDEFINED};
use crate::bail;
use crate::error::{Error, Result};
use crate::strings::unicode;
use crate::warnings::{self, Category};

/// Byte order of UTF-16 and UTF-32. Without one, a byte order mark tells.
type Order = Option<Endian>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Endian {
    Little,
    Big,
}

const NATIVE: Endian = if cfg!(target_endian = "little") { Endian::Little } else { Endian::Big };

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Codec {
    Utf8,
    /// `utf-8-sig`: with a byte order mark.
    Utf8Sig,
    Ascii,
    Latin1,
    Utf16(Order),
    Utf32(Order),
    /// One byte for each character.
    Charmap(&'static Charmap),
    /// Escape sequences like those in Python's source code, ...
    Escape,
    /// ... and in its raw strings, where `\u` and `\U` are the only ones.
    RawEscape,
}

/// The codecs by the names of their modules in Python's `encodings` package, ...
const MODULES: [(&str, Codec); 12] = [
    ("ascii", Codec::Ascii),
    ("latin_1", Codec::Latin1),
    ("raw_unicode_escape", Codec::RawEscape),
    ("unicode_escape", Codec::Escape),
    ("utf_16", Codec::Utf16(None)),
    ("utf_16_be", Codec::Utf16(Some(Endian::Big))),
    ("utf_16_le", Codec::Utf16(Some(Endian::Little))),
    ("utf_32", Codec::Utf32(None)),
    ("utf_32_be", Codec::Utf32(Some(Endian::Big))),
    ("utf_32_le", Codec::Utf32(Some(Endian::Little))),
    ("utf_8", Codec::Utf8),
    ("utf_8_sig", Codec::Utf8Sig),
];

/// ... and by their other names. Only in these a dot may stand for an underscore.
const ALIASES: [(&str, Codec); 39] = {
    use Codec::*;
    [
        ("646", Ascii),
        ("ansi_x3_4_1968", Ascii),
        ("ansi_x3_4_1986", Ascii),
        ("cp367", Ascii),
        ("csascii", Ascii),
        ("ibm367", Ascii),
        ("iso646_us", Ascii),
        ("iso_646_irv_1991", Ascii),
        ("iso_ir_6", Ascii),
        ("us", Ascii),
        ("us_ascii", Ascii),
        ("8859", Latin1),
        ("cp819", Latin1),
        ("csisolatin1", Latin1),
        ("ibm819", Latin1),
        ("iso8859", Latin1),
        ("iso8859_1", Latin1),
        ("iso_8859_1", Latin1),
        ("iso_8859_1_1987", Latin1),
        ("iso_ir_100", Latin1),
        ("l1", Latin1),
        ("latin", Latin1),
        ("latin1", Latin1),
        ("cp65001", Utf8),
        ("u8", Utf8),
        ("utf", Utf8),
        ("utf8", Utf8),
        ("utf8_ucs2", Utf8),
        ("utf8_ucs4", Utf8),
        ("u16", Utf16(None)),
        ("utf16", Utf16(None)),
        ("unicodebigunmarked", Utf16(Some(Endian::Big))),
        ("utf_16be", Utf16(Some(Endian::Big))),
        ("unicodelittleunmarked", Utf16(Some(Endian::Little))),
        ("utf_16le", Utf16(Some(Endian::Little))),
        ("u32", Utf32(None)),
        ("utf32", Utf32(None)),
        ("utf_32be", Utf32(Some(Endian::Big))),
        ("utf_32le", Utf32(Some(Endian::Little))),
    ]
};

/// Names of codecs that do not convert between `str` and `bytes`.
const NO_TEXT_ENCODINGS: [&str; 18] = [
    "base64",
    "base64_codec",
    "base_64",
    "bz2",
    "bz2_codec",
    "hex",
    "hex_codec",
    "quopri",
    "quopri_codec",
    "quoted_printable",
    "quotedprintable",
    "rot13",
    "rot_13",
    "uu",
    "uu_codec",
    "zip",
    "zlib",
    "zlib_codec",
];

/// Text for a message.
fn shown(name: &[u32]) -> String {
    name.iter().map(|&c| char::from_u32(c).unwrap_or(char::REPLACEMENT_CHARACTER)).collect()
}

fn entry<T: Copy>(name: &str, table: &[(&str, T)]) -> Option<T> {
    table.iter().find(|(known, _)| *known == name).map(|(_, value)| *value)
}

/// An encoding with a table of 256 characters.
#[derive(PartialEq, Eq)]
struct Charmap {
    /// The character of every byte.
    characters: [u32; 256],
    /// Characters in ascending order, and their bytes.
    bytes: Vec<(u32, u8)>,
}

impl fmt::Debug for Charmap {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Charmap")
    }
}

impl Charmap {
    /// `table` has the characters of the last bytes; those before them are ASCII.
    fn new(table: &str) -> Charmap {
        let ascii = 256 - table.chars().count();
        let mut characters = [0; 256];
        let all = (0..ascii as u32).chain(table.chars().map(u32::from));
        characters.iter_mut().zip(all).for_each(|(to, c)| *to = c);
        let mut bytes: Vec<(u32, u8)> = (0..=255).map(|b| (characters[b as usize], b)).collect();
        bytes.retain(|&(c, _)| c != UNDEFINED as u32);
        // CPython takes the last byte if several have the same character.
        bytes.sort_by_key(|&(c, b)| (c, std::cmp::Reverse(b)));
        bytes.dedup_by_key(|&mut (c, _)| c);
        Charmap { characters, bytes }
    }

    fn find(name: &str) -> Option<&'static Charmap> {
        static MAPS: [OnceLock<Charmap>; charmap::CHARMAPS.len()] =
            [const { OnceLock::new() }; charmap::CHARMAPS.len()];
        let i = charmap::CHARMAPS.iter().position(|(known, _)| *known == name)?;
        Some(MAPS[i].get_or_init(|| Charmap::new(charmap::CHARMAPS[i].1)))
    }

    fn byte(&self, c: u32) -> Option<u8> {
        // Most characters are ASCII, and most tables begin with that.
        if let Some(&(first, b)) = self.bytes.get(c as usize)
            && first == c
        {
            return Some(b);
        }
        let at = self.bytes.binary_search_by_key(&c, |&(c, _)| c).ok()?;
        Some(self.bytes[at].1)
    }
}

impl Codec {
    /// Look up the name of an encoding as Python's `encodings` package does it, for the
    /// function `codecs.{function}`.
    fn find(name: &[u32], function: &str) -> Result<Codec> {
        // Runs of other characters than letters, digits and dots count as one underscore.
        let mut normal = String::new();
        let mut gap = false;
        for &c in name {
            let ascii = u8::try_from(c).ok().filter(u8::is_ascii).map(char::from);
            if unicode::is_alnum(c) || ascii == Some('.') {
                if gap && !normal.is_empty() {
                    normal.push('_');
                }
                gap = false;
                normal.extend(ascii.map(|c| c.to_ascii_lowercase()));
            } else {
                gap = true;
            }
        }
        let undotted = normal.replace('.', "_");
        if let Some(codec) = entry(&undotted, &ALIASES) {
            return Ok(codec);
        }
        let module = entry(&undotted, &charmap::ALIASES).unwrap_or(&normal);
        if let Some(map) = Charmap::find(module) {
            return Ok(Codec::Charmap(map));
        }
        if let Some(codec) = entry(module, &MODULES) {
            return Ok(codec);
        }
        if NO_TEXT_ENCODINGS.contains(&&normal[..]) {
            bail!(
                Lookup,
                "'{}' is not a text encoding; use codecs.{function}() to handle arbitrary codecs",
                shown(name)
            );
        }
        bail!(Lookup, "unknown encoding: {}", shown(name))
    }

    /// The name in errors.
    fn name(self) -> &'static str {
        match self {
            Codec::Utf8 | Codec::Utf8Sig => "utf-8",
            Codec::Ascii => "ascii",
            Codec::Latin1 => "latin-1",
            Codec::Utf16(None) => "utf-16",
            Codec::Utf16(Some(Endian::Little)) => "utf-16-le",
            Codec::Utf16(Some(Endian::Big)) => "utf-16-be",
            Codec::Utf32(None) => "utf-32",
            Codec::Utf32(Some(Endian::Little)) => "utf-32-le",
            Codec::Utf32(Some(Endian::Big)) => "utf-32-be",
            Codec::Charmap(_) => "charmap",
            Codec::Escape => "unicodeescape",
            Codec::RawEscape => "rawunicodeescape",
        }
    }
}

/// `errors=`: what to do about text that cannot be converted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Handler {
    Strict,
    Ignore,
    Replace,
    Backslash,
    Escape,
    Pass,
    XmlCharRef,
    Name,
}

impl Handler {
    fn find(name: Option<&[u32]>) -> Result<Handler> {
        let Some(name) = name else { return Ok(Handler::Strict) };
        let name = shown(name);
        Ok(match &name[..] {
            "strict" => Handler::Strict,
            "ignore" => Handler::Ignore,
            "replace" => Handler::Replace,
            "backslashreplace" => Handler::Backslash,
            "surrogateescape" => Handler::Escape,
            "surrogatepass" => Handler::Pass,
            "xmlcharrefreplace" => Handler::XmlCharRef,
            "namereplace" => Handler::Name,
            _ => bail!(Lookup, "unknown error handler name '{name}'"),
        })
    }
}

fn is_surrogate(c: u32) -> bool {
    (0xd800..0xe000).contains(&c)
}

fn is_high_surrogate(c: u32) -> bool {
    (0xd800..0xdc00).contains(&c)
}

fn is_low_surrogate(c: u32) -> bool {
    (0xdc00..0xe000).contains(&c)
}

fn unit(value: u32, size: usize, order: Order) -> [u8; 4] {
    match order.unwrap_or(NATIVE) {
        Endian::Little => value.to_le_bytes(),
        Endian::Big => (value << (32 - 8 * size as u32)).to_be_bytes(),
    }
}

/// The arguments of `encode` and `decode`. The defaults are `utf-8` and `strict`.
pub(super) struct Names {
    encoding: Option<Vec<u32>>,
    errors: Option<Vec<u32>>,
    /// Looked up when a text needs it.
    codec: Option<Codec>,
}

impl Names {
    pub fn new(encoding: Option<Vec<u32>>, errors: Option<Vec<u32>>) -> Result<Names> {
        // Both names are passed on as C strings.
        if [&encoding, &errors].into_iter().flatten().any(|name| name.contains(&0)) {
            return Err(Error::value("embedded null character"));
        }
        Ok(Names { encoding, errors, codec: None })
    }

    /// The codec for `codecs.{function}`.
    fn codec(&mut self, function: &str) -> Result<Codec> {
        if let Some(codec) = self.codec {
            return Ok(codec);
        }
        let name = self.encoding.as_deref();
        let codec = name.map_or(Ok(Codec::Utf8), |name| Codec::find(name, function))?;
        self.codec = Some(codec);
        Ok(codec)
    }
}

/// `text.encode(encoding, errors)`
pub(super) fn encode(text: &[u32], names: &mut Names) -> Result<Vec<u8>> {
    let codec = names.codec("encode")?;
    let errors = names.errors.as_deref();
    let mut out = Encoder { text, codec, errors, out: Vec::with_capacity(text.len()) };
    match codec {
        Codec::Utf8Sig => out.put_code(0xfeff),
        Codec::Utf16(None) | Codec::Utf32(None) => out.put_code(0xfeff),
        _ => {}
    }
    if matches!(codec, Codec::Escape | Codec::RawEscape) {
        text.iter().for_each(|&c| out.put_escaped(c));
        return Ok(out.out);
    }
    let mut at = 0;
    while at < text.len() {
        let bad = |c: &u32| !out.can_encode(*c);
        if !bad(&text[at]) {
            out.put_code(text[at]);
            at += 1;
            continue;
        }
        // UTF-16 and UTF-32 report characters one by one.
        let end = match codec {
            Codec::Utf16(_) | Codec::Utf32(_) => at + 1,
            _ => at + text[at..].iter().take_while(|c| bad(c)).count(),
        };
        out.handle(at, end)?;
        at = end;
    }
    Ok(out.out)
}

struct Encoder<'a> {
    text: &'a [u32],
    codec: Codec,
    errors: Option<&'a [u32]>,
    out: Vec<u8>,
}

impl Encoder<'_> {
    /// Append a character for one of the codecs with escape sequences.
    fn put_escaped(&mut self, c: u32) {
        let short = match char::from_u32(c) {
            _ if c >= 0x100 => return self.out.extend(escape(c).bytes()),
            _ if self.codec == Codec::RawEscape => return self.out.push(c as u8),
            Some('\t') => "\\t",
            Some('\n') => "\\n",
            Some('\r') => "\\r",
            Some('\\') => "\\\\",
            Some(' '..='~') => return self.out.push(c as u8),
            _ => return self.out.extend(escape(c).bytes()),
        };
        self.out.extend(short.bytes());
    }

    fn can_encode(&self, c: u32) -> bool {
        match self.codec {
            Codec::Ascii => c < 0x80,
            Codec::Latin1 => c < 0x100,
            Codec::Charmap(map) => map.byte(c).is_some(),
            _ => !is_surrogate(c),
        }
    }

    /// Append a character, which may be a surrogate.
    fn put_code(&mut self, c: u32) {
        match self.codec {
            Codec::Ascii | Codec::Latin1 => self.out.push(c as u8),
            Codec::Charmap(map) => self.out.extend(map.byte(c)),
            Codec::Utf8 | Codec::Utf8Sig => match char::from_u32(c) {
                Some(c) => {
                    self.out.extend_from_slice(c.encode_utf8(&mut [0; 4]).as_bytes());
                }
                None => self.out.extend_from_slice(&[
                    0xe0 | (c >> 12) as u8,
                    0x80 | (c >> 6 & 0x3f) as u8,
                    0x80 | (c & 0x3f) as u8,
                ]),
            },
            Codec::Utf16(order) => {
                let mut put = |c: u32| self.out.extend_from_slice(&unit(c, 2, order)[..2]);
                if c < 0x10000 {
                    put(c);
                } else {
                    put(0xd800 + ((c - 0x10000) >> 10));
                    put(0xdc00 + ((c - 0x10000) & 0x3ff));
                }
            }
            Codec::Utf32(order) => self.out.extend_from_slice(&unit(c, 4, order)),
            Codec::Escape | Codec::RawEscape => self.put_escaped(c),
        }
    }

    fn error(&self, start: usize, end: usize) -> Error {
        let reason = match self.codec {
            Codec::Ascii => "ordinal not in range(128)",
            Codec::Latin1 => "ordinal not in range(256)",
            Codec::Charmap(_) => "character maps to <undefined>",
            _ => "surrogates not allowed",
        };
        Error::unicode_encode(self.codec.name(), self.text, start, end, reason)
    }

    /// Deal with the characters `start..end`, which cannot be encoded.
    fn handle(&mut self, start: usize, end: usize) -> Result<()> {
        let run = &self.text[start..end];
        let handler = Handler::find(self.errors)?;
        match handler {
            Handler::Strict => return Err(self.error(start, end)),
            Handler::Ignore => {}
            Handler::Replace => run.iter().for_each(|_| self.put_code('?' as u32)),
            Handler::XmlCharRef => {
                run.iter().for_each(|c| self.put_ascii(&format!("&#{c};")));
            }
            Handler::Backslash => run.iter().for_each(|&c| self.put_ascii(&escape(c))),
            // Surrogates have no names.
            Handler::Name if run.iter().all(|&c| is_surrogate(c)) => {
                run.iter().for_each(|&c| self.put_ascii(&escape(c)));
            }
            Handler::Name => bail!(
                Lookup,
                "the error handler 'namereplace' needs the names of characters, which are not \
                 available"
            ),
            Handler::Escape => {
                for (i, &c) in run.iter().enumerate() {
                    // One byte makes no unit of UTF-16 or UTF-32.
                    let wide = matches!(self.codec, Codec::Utf16(_) | Codec::Utf32(_));
                    if wide || !(0xdc80..0xdd00).contains(&c) {
                        let whole = matches!(self.codec, Codec::Charmap(_));
                        return Err(self.error(if whole { start } else { start + i }, end));
                    }
                    self.out.push(c as u8);
                }
            }
            Handler::Pass => {
                let single_byte =
                    matches!(self.codec, Codec::Ascii | Codec::Latin1 | Codec::Charmap(_));
                if single_byte {
                    return Err(self.error(start, end));
                }
                run.iter().for_each(|&c| self.put_code(c));
            }
        }
        Ok(())
    }

    fn put_ascii(&mut self, text: &str) {
        text.bytes().for_each(|c| self.put_code(c as u32));
    }
}

/// `\xhh`, `\uhhhh` or `\Uhhhhhhhh`
pub(super) fn escape(c: u32) -> String {
    match c {
        0..0x100 => format!("\\x{c:02x}"),
        0x100..0x10000 => format!("\\u{c:04x}"),
        _ => format!("\\U{c:08x}"),
    }
}

/// `bytes.decode(encoding, errors)`
pub(super) fn decode(bytes: &[u8], names: &mut Names) -> Result<Vec<u32>> {
    if bytes.is_empty() {
        // Python does not even look at the name of the encoding.
        return Ok(Vec::new());
    }
    let codec = names.codec("decode")?;
    let errors = names.errors.as_deref();
    let mut decoder = Decoder { bytes, codec, errors, out: Vec::with_capacity(bytes.len()) };
    match codec {
        Codec::Latin1 => return Ok(bytes.iter().map(|&b| b as u32).collect()),
        Codec::Ascii => decoder.ascii()?,
        Codec::Utf8 => decoder.utf8()?,
        Codec::Utf8Sig => {
            decoder.bytes = bytes.strip_prefix(b"\xef\xbb\xbf").unwrap_or(bytes);
            decoder.utf8()?;
        }
        Codec::Utf16(order) => decoder.wide(order, 2)?,
        Codec::Utf32(order) => decoder.wide(order, 4)?,
        Codec::Charmap(map) => decoder.charmap(map)?,
        Codec::Escape => decoder.escapes()?,
        Codec::RawEscape => decoder.raw_escapes()?,
    }
    Ok(decoder.out)
}

struct Decoder<'a> {
    bytes: &'a [u8],
    codec: Codec,
    errors: Option<&'a [u32]>,
    out: Vec<u32>,
}

impl Decoder<'_> {
    /// Deal with `bytes[start..end]`, which are no text. Returns where to go on.
    fn handle(&mut self, start: usize, end: usize, reason: &'static str) -> Result<usize> {
        let error = || Error::unicode_decode(self.codec.name(), self.bytes, start, end, reason);
        let run = &self.bytes[start..end];
        match Handler::find(self.errors)? {
            Handler::Strict => return Err(error()),
            Handler::Ignore => {}
            Handler::Replace => self.out.push(0xfffd),
            Handler::Backslash => {
                for &b in run {
                    self.out.extend(escape(b as u32).bytes().map(u32::from));
                }
            }
            Handler::Escape => {
                let escaped = run.iter().take(4).take_while(|&&b| b >= 0x80);
                let old = self.out.len();
                self.out.extend(escaped.map(|&b| 0xdc00 + b as u32));
                let count = self.out.len() - old;
                if count == 0 {
                    return Err(error());
                }
                return Ok(start + count);
            }
            Handler::Pass => {
                let rest = &self.bytes[start..];
                let (c, size) = match (self.codec, rest) {
                    (Codec::Utf8 | Codec::Utf8Sig, &[a, b, c, ..])
                        if a & 0xf0 == 0xe0 && b & 0xc0 == 0x80 && c & 0xc0 == 0x80 =>
                    {
                        ((a as u32 & 0xf) << 12 | (b as u32 & 0x3f) << 6 | (c as u32 & 0x3f), 3)
                    }
                    (Codec::Utf16(order), _) if rest.len() >= 2 => (read_unit(rest, 2, order), 2),
                    (Codec::Utf32(order), _) if rest.len() >= 4 => (read_unit(rest, 4, order), 4),
                    _ => (0, 0),
                };
                if !is_surrogate(c) {
                    return Err(error());
                }
                self.out.push(c);
                return Ok(start + size);
            }
            Handler::XmlCharRef | Handler::Name => {
                bail!(Type, "don't know how to handle UnicodeDecodeError in error callback")
            }
        }
        Ok(end)
    }

    fn ascii(&mut self) -> Result<()> {
        let mut at = 0;
        while at < self.bytes.len() {
            if self.bytes[at] < 0x80 {
                self.out.push(self.bytes[at] as u32);
                at += 1;
            } else {
                at = self.handle(at, at + 1, "ordinal not in range(128)")?;
            }
        }
        Ok(())
    }

    fn charmap(&mut self, map: &Charmap) -> Result<()> {
        for (at, &b) in self.bytes.iter().enumerate() {
            match map.characters[b as usize] {
                c if c == UNDEFINED as u32 => {
                    self.handle(at, at + 1, "character maps to <undefined>")?;
                }
                c => self.out.push(c),
            }
        }
        Ok(())
    }

    /// The number of `count` hexadecimal digits at `at`, or where they end too early.
    fn hex(&self, at: usize, count: usize) -> std::result::Result<u32, usize> {
        let mut value = 0;
        for at in at..at + count {
            let digit = self.bytes.get(at).and_then(|&b| (b as char).to_digit(16));
            value = value << 4 | digit.ok_or(at)?;
        }
        Ok(value)
    }

    /// `unicode_escape`
    fn escapes(&mut self) -> Result<()> {
        let bytes = self.bytes;
        let mut at = 0;
        // What to say about the first sequence that Python does not know.
        let mut invalid: Option<String> = None;
        while let Some(&b) = bytes.get(at) {
            let start = at;
            at += 1;
            if b != b'\\' {
                self.out.push(b as u32);
                continue;
            }
            let Some(&c) = bytes.get(at) else {
                at = self.handle(start, at, "\\ at end of string")?;
                continue;
            };
            at += 1;
            let (digits, truncated) = match c {
                b'\n' => continue,
                b'x' => (2, "truncated \\xXX escape"),
                b'u' => (4, "truncated \\uXXXX escape"),
                b'U' => (8, "truncated \\UXXXXXXXX escape"),
                b'N' => {
                    at = self.named(start, at)?;
                    continue;
                }
                b'0'..=b'7' => {
                    let digits = bytes[at - 1..].iter().take(3);
                    let digits = digits.take_while(|b| matches!(b, b'0'..=b'7'));
                    let len = digits.clone().count();
                    let value = digits.fold(0, |value, &b| value << 3 | (b - b'0') as u32);
                    at += len - 1;
                    if value > 0xff {
                        invalid.get_or_insert_with(|| {
                            format!("invalid octal escape sequence '\\{value:o}'")
                        });
                    }
                    self.out.push(value);
                    continue;
                }
                _ => {
                    let c = match c {
                        b'\\' | b'\'' | b'"' => c as u32,
                        b'a' => 7,
                        b'b' => 8,
                        b't' => 9,
                        b'n' => 10,
                        b'v' => 11,
                        b'f' => 12,
                        b'r' => 13,
                        _ => {
                            invalid.get_or_insert_with(|| {
                                format!("invalid escape sequence '\\{}'", c as char)
                            });
                            self.out.push('\\' as u32);
                            c as u32
                        }
                    };
                    self.out.push(c);
                    continue;
                }
            };
            at = match self.hex(at, digits) {
                Err(end) => self.handle(start, end, truncated)?,
                Ok(c @ 0..0x110000) => {
                    self.out.push(c);
                    at + digits
                }
                Ok(_) => self.handle(start, at + digits, "illegal Unicode character")?,
            };
        }
        match invalid {
            Some(message) => warnings::warn(Category::Deprecation, &message),
            None => Ok(()),
        }
    }

    /// `\N{name}`, with the part after `N` at `at`.
    fn named(&mut self, start: usize, at: usize) -> Result<usize> {
        let mut end = at;
        if self.bytes.get(at) == Some(&b'{') {
            let rest = &self.bytes[at + 1..];
            let len = rest.iter().position(|&b| b == b'}');
            if len.is_some_and(|len| len > 0) {
                bail!(Lookup, "\\N escapes need the names of characters, which are not available");
            }
            end = at + 1 + len.unwrap_or(rest.len());
        }
        self.handle(start, end, "malformed \\N character escape")
    }

    /// `raw_unicode_escape`
    fn raw_escapes(&mut self) -> Result<()> {
        let bytes = self.bytes;
        let mut at = 0;
        while let Some(&b) = bytes.get(at) {
            let (digits, truncated) = match bytes.get(at + 1) {
                Some(b'u') if b == b'\\' => (4, "truncated \\uXXXX escape"),
                Some(b'U') if b == b'\\' => (8, "truncated \\UXXXXXXXX escape"),
                next => {
                    // A backslash belongs to the character after it.
                    let len = if b == b'\\' && next.is_some() { 2 } else { 1 };
                    self.out.extend(bytes[at..at + len].iter().map(|&b| b as u32));
                    at += len;
                    continue;
                }
            };
            let end = at + 2 + digits;
            at = match self.hex(at + 2, digits) {
                Err(end) => self.handle(at, end, truncated)?,
                Ok(c @ 0..0x110000) => {
                    self.out.push(c);
                    end
                }
                Ok(_) => self.handle(at, end, "\\Uxxxxxxxx out of range")?,
            };
        }
        Ok(())
    }

    fn utf8(&mut self) -> Result<()> {
        let mut at = 0;
        while at < self.bytes.len() {
            let rest = &self.bytes[at..];
            let error = match std::str::from_utf8(rest) {
                Ok(text) => {
                    self.out.extend(text.chars().map(u32::from));
                    return Ok(());
                }
                Err(error) => error,
            };
            let valid = error.valid_up_to();
            if let Ok(text) = std::str::from_utf8(&rest[..valid]) {
                self.out.extend(text.chars().map(u32::from));
            }
            at += valid;
            // Rust and CPython divide invalid bytes in the same way.
            at = match error.error_len() {
                None => self.handle(at, self.bytes.len(), "unexpected end of data")?,
                Some(len) => {
                    let starts = matches!(self.bytes[at], 0xc2..0xf5);
                    let reason =
                        if starts { "invalid continuation byte" } else { "invalid start byte" };
                    self.handle(at, at + len, reason)?
                }
            };
        }
        Ok(())
    }

    /// UTF-16 and UTF-32: units of `size` bytes.
    fn wide(&mut self, mut order: Order, size: usize) -> Result<()> {
        let bytes = self.bytes;
        let mut at = 0;
        if order.is_none() && bytes.len() >= size {
            let mark = |order| read_unit(bytes, size, Some(order)) == 0xfeff;
            if let Some(found) = [Endian::Little, Endian::Big].into_iter().find(|&o| mark(o)) {
                order = Some(found);
                at = size;
            }
        }
        let order = Some(order.unwrap_or(NATIVE));
        // Errors name the byte order that was found.
        self.codec = if size == 2 { Codec::Utf16(order) } else { Codec::Utf32(order) };
        while at < bytes.len() {
            if bytes.len() - at < size {
                at = self.handle(at, bytes.len(), "truncated data")?;
                continue;
            }
            let c = read_unit(&bytes[at..], size, order);
            at = if size == 4 {
                match c {
                    _ if is_surrogate(c) => {
                        let reason = "code point in surrogate code point range(0xd800, 0xe000)";
                        self.handle(at, at + 4, reason)?
                    }
                    0..0x110000 => {
                        self.out.push(c);
                        at + 4
                    }
                    _ => self.handle(at, at + 4, "code point not in range(0x110000)")?,
                }
            } else if is_high_surrogate(c) {
                if bytes.len() - at < 4 {
                    self.handle(at, bytes.len(), "unexpected end of data")?
                } else {
                    let low = read_unit(&bytes[at + 2..], 2, order);
                    if is_low_surrogate(low) {
                        self.out.push(0x10000 + ((c - 0xd800) << 10) + (low - 0xdc00));
                        at + 4
                    } else {
                        self.handle(at, at + 2, "illegal UTF-16 surrogate")?
                    }
                }
            } else if is_low_surrogate(c) {
                self.handle(at, at + 2, "illegal encoding")?
            } else {
                self.out.push(c);
                at + 2
            };
        }
        Ok(())
    }
}

/// The unit of `size` bytes at the start of `bytes`.
fn read_unit(bytes: &[u8], size: usize, order: Order) -> u32 {
    let fold = |value: u32, &b: &u8| value << 8 | b as u32;
    match order.unwrap_or(NATIVE) {
        Endian::Little => bytes[..size].iter().rev().fold(0, fold),
        Endian::Big => bytes[..size].iter().fold(0, fold),
    }
}
