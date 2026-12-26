#[derive(Debug, Clone, PartialEq)]
pub enum TokenKind {
    Ident(String),
    Number(f64),
    String(String),
    HexColor([f32; 3]),
    LParen,
    RParen,
    LBracket,
    RBracket,
    LBrace,
    RBrace,
    Comma,
    Equals,
    Pipe,
    DotDot,
    Plus,
    Minus,
    Star,
    Slash,
    Newline,
    Semi,
    Eof,
}

#[derive(Debug, Clone)]
pub struct Token {
    pub kind: TokenKind,
    pub line: usize,
    pub col: usize,
}

/// The same sRGB conversion for quoted colors, literals and palette entries.
/// Validate bytes before slicing: a seven-byte string can contain multi-byte characters.
pub(crate) fn hex_color(hex: &str) -> Option<[f32; 3]> {
    if !matches!(hex.len(), 3 | 6) || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let width = hex.len() / 3;
    let mut rgb = [0.0; 3];
    for (i, channel) in rgb.iter_mut().enumerate() {
        let value = u8::from_str_radix(&hex[i * width..(i + 1) * width], 16).ok()?;
        let c = if width == 1 { value * 17 } else { value } as f32 / 255.0;
        *channel = if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        };
    }
    Some(rgb)
}

/// Disambiguate a hash in a value slot from a line or trailing comment.
/// Scan the whole word so e.g. #copper and #abcdefg cannot pass as hex prefixes.
fn hash_value<'a>(tokens: &'a [Token], tail: &[char]) -> Option<(&'a str, usize)> {
    let mut prev = tokens
        .iter()
        .rev()
        .map(|t| &t.kind)
        .filter(|k| !matches!(k, TokenKind::Newline));
    let key = match prev.next()? {
        TokenKind::Equals => match prev.next()? {
            TokenKind::Ident(key) => Some(key.as_str()),
            _ => None,
        },
        TokenKind::Comma | TokenKind::LParen | TokenKind::LBracket => None,
        _ => return None,
    };
    let len = tail
        .iter()
        .take_while(|c| !c.is_whitespace() && !matches!(c, ',' | ')' | ']' | ';' | '|' | '#' | '/'))
        .count();
    let hex = matches!(len, 3 | 6) && tail[..len].iter().all(char::is_ascii_hexdigit);
    let rest = &tail[len..];
    let gap = rest.iter().take_while(|c| matches!(c, ' ' | '\t' | '\r')).count();
    match rest.get(gap) {
        // Distinguish mat(#copper, ...) from a comment like ", #TODO, tune later".
        Some(',') if !hex && key.is_none() && !matches!(tokens.last()?.kind, TokenKind::LParen) => return None,
        Some(',' | ')' | ']' | ';' | '|') => {}
        Some('#' | '/') if len > 0 && (hex || key.is_some()) => {}
        Some('\n') | None if !hex && key.is_none() => return None,
        Some('\n') if key.is_none() || !hex => {
            // A lone #note before the next argument or after '=' is a comment.
            // For a positional color, look past comments for the closing delimiter.
            let next = rest[gap + 1..].split(|&c| c == '\n').find_map(|line| {
                let pos = line.iter().position(|c| !c.is_whitespace())?;
                let text = &line[pos..];
                if hex && matches!(text, ['#', ..] | ['/', '/', ..]) {
                    return None;
                }
                text.first()
            });
            if !matches!(next, None | Some(',' | ')' | ']' | ';' | '|')) {
                return None;
            }
        }
        Some('\n') | None => {}
        _ => return None,
    }
    Some((key.unwrap_or("color"), len))
}

pub fn tokenize(src: &str) -> Result<Vec<Token>, String> {
    let chars: Vec<char> = src.chars().collect();
    let n = chars.len();
    let mut i = 0usize;
    let mut line = 1usize;
    let mut col = 1usize;
    let mut tokens = Vec::new();

    while i < n {
        let ch = chars[i];
        match ch {
            ' ' | '\t' | '\r' => {
                i += 1;
                col += 1;
            }
            '\n' => {
                tokens.push(Token {
                    kind: TokenKind::Newline,
                    line,
                    col,
                });
                i += 1;
                line += 1;
                col = 1;
            }
            ';' => {
                tokens.push(Token {
                    kind: TokenKind::Semi,
                    line,
                    col,
                });
                i += 1;
                col += 1;
            }
            '/' if i + 1 < n && chars[i + 1] == '/' => {
                while i < n && chars[i] != '\n' {
                    i += 1;
                }
            }
            '#' => {
                let Some((key, len)) = hash_value(&tokens, &chars[i + 1..]) else {
                    while i < n && chars[i] != '\n' {
                        i += 1;
                    }
                    continue;
                };
                let word: String = chars[i + 1..i + 1 + len].iter().collect();
                let color = hex_color(&word).ok_or_else(|| {
                    let preset = if neoblender_ir::Material::is_preset(&word) {
                        word.to_ascii_lowercase()
                    } else {
                        "walnut".into()
                    };
                    format!(
                        "L{line}:C{col}: invalid color {key}=#{word}. Use #rgb or #rrggbb (3 or 6 hex digits), \
                         e.g. {key}=#37a8e1, with alpha= separately. For a material preset, drop the # \
                         and replace the material call with mat(\"{preset}\")"
                    )
                })?;
                tokens.push(Token {
                    kind: TokenKind::HexColor(color),
                    line,
                    col,
                });
                col += len + 1;
                i += len + 1;
            }
            '(' => {
                tokens.push(Token {
                    kind: TokenKind::LParen,
                    line,
                    col,
                });
                i += 1;
                col += 1;
            }
            ')' => {
                tokens.push(Token {
                    kind: TokenKind::RParen,
                    line,
                    col,
                });
                i += 1;
                col += 1;
            }
            '[' => {
                tokens.push(Token {
                    kind: TokenKind::LBracket,
                    line,
                    col,
                });
                i += 1;
                col += 1;
            }
            ']' => {
                tokens.push(Token {
                    kind: TokenKind::RBracket,
                    line,
                    col,
                });
                i += 1;
                col += 1;
            }
            '{' => {
                tokens.push(Token {
                    kind: TokenKind::LBrace,
                    line,
                    col,
                });
                i += 1;
                col += 1;
            }
            '}' => {
                tokens.push(Token {
                    kind: TokenKind::RBrace,
                    line,
                    col,
                });
                i += 1;
                col += 1;
            }
            ',' => {
                tokens.push(Token {
                    kind: TokenKind::Comma,
                    line,
                    col,
                });
                i += 1;
                col += 1;
            }
            '=' => {
                tokens.push(Token {
                    kind: TokenKind::Equals,
                    line,
                    col,
                });
                i += 1;
                col += 1;
            }
            '|' => {
                tokens.push(Token {
                    kind: TokenKind::Pipe,
                    line,
                    col,
                });
                i += 1;
                col += 1;
            }
            '+' => {
                tokens.push(Token {
                    kind: TokenKind::Plus,
                    line,
                    col,
                });
                i += 1;
                col += 1;
            }
            '-' => {
                tokens.push(Token {
                    kind: TokenKind::Minus,
                    line,
                    col,
                });
                i += 1;
                col += 1;
            }
            '*' => {
                tokens.push(Token {
                    kind: TokenKind::Star,
                    line,
                    col,
                });
                i += 1;
                col += 1;
            }
            '/' => {
                tokens.push(Token {
                    kind: TokenKind::Slash,
                    line,
                    col,
                });
                i += 1;
                col += 1;
            }
            '.' if i + 1 < n && chars[i + 1] == '.' => {
                tokens.push(Token {
                    kind: TokenKind::DotDot,
                    line,
                    col,
                });
                i += 2;
                col += 2;
            }
            '"' | '\'' => {
                let quote = ch;
                let start_col = col;
                i += 1;
                col += 1;
                let mut s = String::new();
                let mut closed = false;
                while i < n {
                    let c = chars[i];
                    if c == '\\' && i + 1 < n {
                        i += 1;
                        col += 1;
                        match chars[i] {
                            'n' => s.push('\n'),
                            't' => s.push('\t'),
                            '\\' => s.push('\\'),
                            '"' => s.push('"'),
                            '\'' => s.push('\''),
                            other => s.push(other),
                        }
                        i += 1;
                        col += 1;
                    } else if c == quote {
                        closed = true;
                        i += 1;
                        col += 1;
                        break;
                    } else {
                        if c == '\n' {
                            line += 1;
                            col = 1;
                        } else {
                            col += 1;
                        }
                        s.push(c);
                        i += 1;
                    }
                }
                if !closed {
                    return Err(format!("L{}:C{}: unterminated string literal", line, start_col));
                }
                tokens.push(Token {
                    kind: TokenKind::String(s),
                    line,
                    col: start_col,
                });
            }
            c if c.is_ascii_digit() || (c == '.' && i + 1 < n && chars[i + 1].is_ascii_digit()) => {
                let start = i;
                let start_col = col;
                let mut has_dot = false;
                while i < n {
                    let cc = chars[i];
                    if cc.is_ascii_digit() {
                        i += 1;
                        col += 1;
                    } else if cc == '.' && !has_dot && (i + 1 >= n || chars[i + 1] != '.') {
                        has_dot = true;
                        i += 1;
                        col += 1;
                    } else if (cc == 'e' || cc == 'E') && i + 1 < n {
                        i += 1;
                        col += 1;
                        if i < n && (chars[i] == '+' || chars[i] == '-') {
                            i += 1;
                            col += 1;
                        }
                    } else {
                        break;
                    }
                }
                let raw: String = chars[start..i].iter().collect();
                let val: f64 = raw
                    .parse()
                    .map_err(|_| format!("L{}:C{}: invalid number '{}'", line, start_col, raw))?;
                tokens.push(Token {
                    kind: TokenKind::Number(val),
                    line,
                    col: start_col,
                });
            }
            c if c.is_ascii_alphabetic() || c == '_' => {
                let start = i;
                let start_col = col;
                while i < n && (chars[i].is_ascii_alphanumeric() || chars[i] == '_' || chars[i] == '.') {
                    // Stop before `..` range operator
                    if chars[i] == '.' && i + 1 < n && chars[i + 1] == '.' {
                        break;
                    }
                    i += 1;
                    col += 1;
                }
                let ident: String = chars[start..i].iter().collect();
                tokens.push(Token {
                    kind: TokenKind::Ident(ident),
                    line,
                    col: start_col,
                });
            }
            other => {
                return Err(format!("L{}:C{}: unexpected character '{}'", line, col, other));
            }
        }
    }

    tokens.push(Token {
        kind: TokenKind::Eof,
        line,
        col,
    });
    Ok(tokens)
}
