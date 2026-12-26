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
                // Keep #abc comments (including trailing comments). Only take
                // shorthand where a value can start, followed by a delimiter.
                let digits = chars[i + 1..].iter().take_while(|c| c.is_ascii_hexdigit()).count();
                let end = i + 1 + digits;
                let value = matches!(
                    tokens
                        .iter()
                        .rev()
                        .map(|t| &t.kind)
                        .find(|kind| !matches!(kind, TokenKind::Newline)),
                    Some(TokenKind::Equals | TokenKind::Comma | TokenKind::LParen | TokenKind::LBracket)
                );
                let boundary = matches!(
                    chars[end..].iter().find(|&&c| !matches!(c, ' ' | '\t' | '\r')),
                    None | Some(',' | ')' | ']' | '\n' | ';' | '|')
                );
                let full = digits == 6 && !chars.get(end).is_some_and(char::is_ascii_alphanumeric);
                if full || (value && boundary && digits == 3) {
                    let hex: String = chars[i + 1..end].iter().collect();
                    tokens.push(Token {
                        kind: TokenKind::HexColor(hex_color(&hex).expect("validated hex digits")),
                        line,
                        col,
                    });
                    col += end - i;
                    i = end;
                } else if value && boundary && digits > 0 {
                    return Err(format!(
                        "L{line}:C{col}: invalid color, use #rgb or #rrggbb (e.g. #37a8e1), with alpha= separately"
                    ));
                } else {
                    while i < n && chars[i] != '\n' {
                        i += 1;
                    }
                }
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
