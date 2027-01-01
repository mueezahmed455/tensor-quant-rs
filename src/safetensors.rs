//! Minimal strict Safetensors header parser: `[u64 LE header_len][JSON header][payload]`.

use std::collections::HashSet;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorInfo {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data_offsets: (u64, u64),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SafetensorsHeader {
    pub header_len: u64,
    pub payload_offset: usize,
    pub tensors: Vec<TensorInfo>,
}

/// Parses and validates a Safetensors header against the full byte buffer length.
pub fn parse_header(bytes: &[u8]) -> Result<SafetensorsHeader, String> {
    if bytes.len() < 8 {
        return Err("safetensors buffer shorter than 8-byte header length prefix".into());
    }
    let header_len = u64::from_le_bytes(bytes[..8].try_into().unwrap());
    let payload_offset_u64 = 8u64
        .checked_add(header_len)
        .ok_or_else(|| "header length overflow".to_string())?;
    if payload_offset_u64 > bytes.len() as u64 {
        return Err(format!(
            "truncated safetensors header: declared {header_len} bytes, only {} available",
            bytes.len() - 8
        ));
    }
    let payload_offset = usize::try_from(payload_offset_u64)
        .map_err(|_| "header length exceeds addressable memory".to_string())?;
    let json = std::str::from_utf8(&bytes[8..payload_offset])
        .map_err(|e| format!("header is not valid UTF-8: {e}"))?;

    let mut parser = Parser::new(json);
    let mut tensors = parser.parse_root()?;
    parser.skip_ws();
    if !parser.is_eof() {
        return Err(format!("trailing bytes in JSON header at offset {}", parser.pos));
    }

    let payload_len = (bytes.len() - payload_offset) as u64;
    let mut spans: Vec<(u64, u64, &str)> = Vec::with_capacity(tensors.len());
    for t in &tensors {
        let (start, end) = t.data_offsets;
        if start > end {
            return Err(format!(
                "tensor '{}' has reversed data_offsets [{start}, {end}]",
                t.name
            ));
        }
        if end > payload_len {
            return Err(format!(
                "tensor '{}' offset end {end} exceeds payload length {payload_len}",
                t.name
            ));
        }
        spans.push((start, end, &t.name));
    }
    spans.sort_unstable_by_key(|&(s, e, _)| (s, e));
    for pair in spans.windows(2) {
        let (_, prev_end, prev_name) = pair[0];
        let (curr_start, _, curr_name) = pair[1];
        if curr_start < prev_end {
            return Err(format!(
                "overlapping data_offsets between '{prev_name}' and '{curr_name}'"
            ));
        }
    }

    // Preserve deterministic order by start offset.
    tensors.sort_by_key(|t| (t.data_offsets.0, t.data_offsets.1));
    Ok(SafetensorsHeader {
        header_len,
        payload_offset,
        tensors,
    })
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn new(s: &'a str) -> Self {
        Self {
            bytes: s.as_bytes(),
            pos: 0,
        }
    }

    fn is_eof(&self) -> bool {
        self.pos >= self.bytes.len()
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn skip_ws(&mut self) {
        while let Some(b) = self.peek() {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn expect(&mut self, ch: u8) -> Result<(), String> {
        self.skip_ws();
        match self.peek() {
            Some(b) if b == ch => {
                self.pos += 1;
                Ok(())
            }
            Some(b) => Err(format!(
                "expected '{}' at offset {}, found '{}'",
                ch as char, self.pos, b as char
            )),
            None => Err(format!("expected '{}' at EOF", ch as char)),
        }
    }

    fn parse_root(&mut self) -> Result<Vec<TensorInfo>, String> {
        self.expect(b'{')?;
        let mut tensors = Vec::new();
        let mut seen = HashSet::new();

        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(tensors);
        }

        loop {
            let key = self.parse_string()?;
            if !seen.insert(key.clone()) {
                return Err(format!("duplicate top-level key '{key}'"));
            }
            self.expect(b':')?;
            if key == "__metadata__" {
                self.parse_metadata()?;
            } else {
                tensors.push(self.parse_tensor_info(key)?);
            }
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    break;
                }
                _ => return Err(format!("expected ',' or '}}' at offset {}", self.pos)),
            }
        }
        Ok(tensors)
    }

    fn parse_metadata(&mut self) -> Result<(), String> {
        self.expect(b'{')?;
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(());
        }
        let mut seen = HashSet::new();
        loop {
            let k = self.parse_string()?;
            if !seen.insert(k.clone()) {
                return Err(format!("duplicate __metadata__ key '{k}'"));
            }
            self.expect(b':')?;
            let _ = self.parse_string()?;
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    break;
                }
                _ => return Err(format!("expected ',' or '}}' in __metadata__ at offset {}", self.pos)),
            }
        }
        Ok(())
    }

    fn parse_tensor_info(&mut self, name: String) -> Result<TensorInfo, String> {
        self.expect(b'{')?;
        let mut dtype: Option<String> = None;
        let mut shape: Option<Vec<usize>> = None;
        let mut offsets: Option<(u64, u64)> = None;

        self.skip_ws();
        if self.peek() == Some(b'}') {
            return Err(format!("empty descriptor for tensor '{name}'"));
        }

        loop {
            let field = self.parse_string()?;
            self.expect(b':')?;
            match field.as_str() {
                "dtype" => {
                    if dtype.is_some() {
                        return Err(format!("duplicate 'dtype' in tensor '{name}'"));
                    }
                    let d = self.parse_string()?;
                    if d.is_empty() {
                        return Err(format!("empty 'dtype' in tensor '{name}'"));
                    }
                    dtype = Some(d);
                }
                "shape" => {
                    if shape.is_some() {
                        return Err(format!("duplicate 'shape' in tensor '{name}'"));
                    }
                    let nums = self.parse_u64_array()?;
                    let dims = nums
                        .into_iter()
                        .map(|n| usize::try_from(n).map_err(|_| "shape dim overflow".to_string()))
                        .collect::<Result<Vec<_>, _>>()?;
                    shape = Some(dims);
                }
                "data_offsets" => {
                    if offsets.is_some() {
                        return Err(format!("duplicate 'data_offsets' in tensor '{name}'"));
                    }
                    let nums = self.parse_u64_array()?;
                    if nums.len() != 2 {
                        return Err(format!(
                            "tensor '{name}' data_offsets must have length 2, got {}",
                            nums.len()
                        ));
                    }
                    offsets = Some((nums[0], nums[1]));
                }
                other => {
                    return Err(format!("unexpected field '{other}' in tensor '{name}'"));
                }
            }
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    break;
                }
                _ => return Err(format!("expected ',' or '}}' in tensor '{name}' at offset {}", self.pos)),
            }
        }

        Ok(TensorInfo {
            name: name.clone(),
            dtype: dtype.ok_or_else(|| format!("missing 'dtype' in tensor '{name}'"))?,
            shape: shape.ok_or_else(|| format!("missing 'shape' in tensor '{name}'"))?,
            data_offsets: offsets
                .ok_or_else(|| format!("missing 'data_offsets' in tensor '{name}'"))?,
        })
    }

    fn parse_u64_array(&mut self) -> Result<Vec<u64>, String> {
        self.expect(b'[')?;
        let mut out = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(out);
        }
        loop {
            out.push(self.parse_u64()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    break;
                }
                _ => return Err(format!("expected ',' or ']' at offset {}", self.pos)),
            }
        }
        Ok(out)
    }

    fn parse_u64(&mut self) -> Result<u64, String> {
        self.skip_ws();
        let start = self.pos;
        if let Some(b'0') = self.peek() {
            self.pos += 1;
            if matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(format!("leading zero in integer at offset {start}"));
            }
            return Ok(0);
        }
        while matches!(self.peek(), Some(b'0'..=b'9')) {
            self.pos += 1;
        }
        if self.pos == start {
            return Err(format!("expected unsigned integer at offset {start}"));
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos]).unwrap();
        s.parse::<u64>()
            .map_err(|e| format!("invalid integer '{s}' at offset {start}: {e}"))
    }

    fn parse_string(&mut self) -> Result<String, String> {
        self.expect(b'"')?;
        let mut out = String::new();
        while let Some(b) = self.peek() {
            self.pos += 1;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let esc = self.peek().ok_or("unterminated escape sequence")?;
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000C}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let code = self.parse_hex4()?;
                            if (0xD800..=0xDBFF).contains(&code) {
                                if self.bytes.get(self.pos..self.pos + 2) != Some(b"\\u") {
                                    return Err("missing low surrogate in \\u escape".into());
                                }
                                self.pos += 2;
                                let low = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&low) {
                                    return Err("invalid low surrogate in \\u escape".into());
                                }
                                let cp = 0x10000
                                    + (((code as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                                out.push(char::from_u32(cp).ok_or("invalid unicode scalar")?);
                            } else {
                                out.push(
                                    char::from_u32(code as u32)
                                        .ok_or("invalid unicode scalar in \\u escape")?,
                                );
                            }
                        }
                        _ => return Err(format!("invalid escape '\\{}'", esc as char)),
                    }
                }
                0x00..=0x1F => return Err("unescaped control character in JSON string".into()),
                _ => {
                    // Preserve multi-byte UTF-8 sequences directly.
                    let rest = &self.bytes[self.pos - 1..];
                    let s = std::str::from_utf8(rest).or_else(|e| {
                        let valid = e.valid_up_to();
                        std::str::from_utf8(&rest[..valid])
                    }).map_err(|_| "invalid UTF-8 in JSON string".to_string())?;
                    let ch = s.chars().next().ok_or("invalid UTF-8 in JSON string")?;
                    out.push(ch);
                    self.pos += ch.len_utf8() - 1;
                }
            }
        }
        Err("unterminated JSON string".into())
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        let slice = self
            .bytes
            .get(self.pos..self.pos + 4)
            .ok_or("truncated \\uXXXX escape")?;
        let s = std::str::from_utf8(slice).map_err(|_| "invalid hex in \\uXXXX escape")?;
        let val = u16::from_str_radix(s, 16).map_err(|_| format!("invalid hex '{s}'"))?;
        self.pos += 4;
        Ok(val)
    }
}
