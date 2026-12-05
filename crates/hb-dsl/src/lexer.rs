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
                // Hex color `#rrggbb` if followed by 6 hex digits, otherwise line comment!
                if i + 6 < n
                    && chars[i + 1..=i + 6].iter().all(|c| c.is_ascii_hexdigit())
                    && (i + 7 >= n || !chars[i + 7].is_ascii_alphanumeric())
                {
                    let hex: String = chars[i + 1..=i + 6].iter().collect();
                    let r = u8::from_str_radix(&hex[0..2], 16).unwrap_or(255) as f32 / 255.0;
                    let g = u8::from_str_radix(&hex[2..4], 16).unwrap_or(255) as f32 / 255.0;
                    let b = u8::from_str_radix(&hex[4..6], 16).unwrap_or(255) as f32 / 255.0;
                    // Convert sRGB hex color to linear space for physically accurate rendering
                    let to_lin = |c: f32| {
                        if c <= 0.04045 {
                            c / 12.92
                        } else {
                            ((c + 0.055) / 1.055).powf(2.4)
                        }
                    };
                    tokens.push(Token {
                        kind: TokenKind::HexColor([to_lin(r), to_lin(g), to_lin(b)]),
                        line,
                        col,
                    });
                    i += 7;
                    col += 7;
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
