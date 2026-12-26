use crate::ast::{Arg, BinOp, Expr, Stmt};
use crate::lexer::{tokenize, Token, TokenKind};

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
}

impl Parser {
    fn peek(&self) -> &Token {
        &self.tokens[self.pos.min(self.tokens.len() - 1)]
    }

    fn peek_next_non_nl(&self) -> &TokenKind {
        let mut i = self.pos;
        while i < self.tokens.len() && matches!(self.tokens[i].kind, TokenKind::Newline) {
            i += 1;
        }
        &self.tokens[i.min(self.tokens.len() - 1)].kind
    }

    fn advance(&mut self) -> Token {
        let tok = self.peek().clone();
        if self.pos < self.tokens.len() - 1 {
            self.pos += 1;
        }
        tok
    }

    fn skip_sep(&mut self) {
        while matches!(self.peek().kind, TokenKind::Newline | TokenKind::Semi) {
            self.advance();
        }
    }

    fn skip_nl(&mut self) {
        while matches!(self.peek().kind, TokenKind::Newline) {
            self.advance();
        }
    }

    fn expect(&mut self, expected: TokenKind, label: &str) -> Result<Token, String> {
        let t = self.peek().clone();
        if t.kind == expected {
            Ok(self.advance())
        } else {
            Err(format!(
                "L{}:C{}: expected {}, found {:?}",
                t.line, t.col, label, t.kind
            ))
        }
    }

    fn parse_program(&mut self) -> Result<Vec<Stmt>, String> {
        let mut stmts = Vec::new();
        self.skip_sep();
        while !matches!(self.peek().kind, TokenKind::Eof) {
            stmts.push(self.parse_stmt()?);
            self.skip_sep();
        }
        Ok(stmts)
    }

    fn parse_stmt(&mut self) -> Result<Stmt, String> {
        let line = self.peek().line;
        // Check for `rig("id", ...) { ... }`
        if let TokenKind::Ident(ref id) = self.peek().kind {
            if id == "rig" {
                let save = self.pos;
                self.advance();
                if matches!(self.peek().kind, TokenKind::LParen) {
                    let args = self.parse_arg_list()?;
                    self.skip_nl();
                    if matches!(self.peek().kind, TokenKind::LBrace) {
                        self.advance();
                        let mut body = Vec::new();
                        self.skip_sep();
                        while !matches!(self.peek().kind, TokenKind::RBrace | TokenKind::Eof) {
                            body.push(self.parse_stmt()?);
                            self.skip_sep();
                        }
                        self.expect(TokenKind::RBrace, "'}'")?;
                        let rig_id = match args.first().map(|a| &a.value) {
                            Some(Expr::String(s)) | Some(Expr::Ident(s)) => s.clone(),
                            _ => "rig".to_string(),
                        };
                        return Ok(Stmt::RigBlock {
                            id: rig_id,
                            origin: args,
                            body,
                            line,
                        });
                    }
                }
                self.pos = save;
            }
        }

        // Check for assignment `ident = expr`
        if let TokenKind::Ident(name) = self.peek().kind.clone() {
            if self.pos + 1 < self.tokens.len() && self.tokens[self.pos + 1].kind == TokenKind::Equals {
                self.advance();
                self.advance();
                self.skip_nl();
                let expr = self.parse_pipe()?;
                return Ok(Stmt::Assign { name, expr, line });
            }
        }

        let expr = self.parse_pipe()?;
        Ok(Stmt::Expr { expr, line })
    }

    fn parse_pipe(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_range()?;
        loop {
            // Allow multi-line pipe chains: `box(1,1,1)\n  | bevel(0.1)`
            if matches!(self.peek_next_non_nl(), TokenKind::Pipe) {
                self.skip_nl();
                self.advance(); // consume `|`
                self.skip_nl();
                let tok = self.advance();
                let op_name = match tok.kind {
                    TokenKind::Ident(s) => s,
                    other => {
                        return Err(format!(
                            "L{}:C{}: expected operator name after '|', found {:?}",
                            tok.line, tok.col, other
                        ))
                    }
                };
                let mut args = if matches!(self.peek().kind, TokenKind::LParen) {
                    self.parse_arg_list()?
                } else {
                    Vec::new()
                };
                // Desugar a literal before either primitive caching or regular evaluation.
                // A quoted name can refer to a user-defined material, even if it starts with '#'.
                if matches!(op_name.as_str(), "mat" | "material")
                    && matches!(
                        args.first(),
                        Some(Arg {
                            name: None,
                            value: Expr::Color(_)
                        })
                    )
                {
                    if args.len() > 1
                        && args[1..]
                            .iter()
                            .any(|a| matches!(a.name.as_deref(), None | Some("color" | "base_color" | "name")))
                    {
                        return Err(r#"material: use mat(#347b82) or mat("gold", color=#347b82)"#.into());
                    }
                    args[0].name = Some("color".into());
                    args.insert(
                        0,
                        Arg {
                            name: None,
                            value: Expr::String("matte_plastic".into()),
                        },
                    );
                }
                lhs = Expr::Pipe {
                    lhs: Box::new(lhs),
                    op_name,
                    args,
                    line: tok.line,
                };
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_range(&mut self) -> Result<Expr, String> {
        let lhs = self.parse_add()?;
        if matches!(self.peek().kind, TokenKind::DotDot) {
            self.advance();
            let rhs = self.parse_add()?;
            Ok(Expr::Range(Box::new(lhs), Box::new(rhs)))
        } else {
            Ok(lhs)
        }
    }

    fn parse_add(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_mul()?;
        loop {
            match self.peek().kind {
                TokenKind::Plus => {
                    self.advance();
                    let rhs = self.parse_mul()?;
                    lhs = Expr::BinOp(Box::new(lhs), BinOp::Add, Box::new(rhs));
                }
                TokenKind::Minus => {
                    self.advance();
                    let rhs = self.parse_mul()?;
                    lhs = Expr::BinOp(Box::new(lhs), BinOp::Sub, Box::new(rhs));
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_mul(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_unary()?;
        loop {
            match self.peek().kind {
                TokenKind::Star => {
                    self.advance();
                    let rhs = self.parse_unary()?;
                    lhs = Expr::BinOp(Box::new(lhs), BinOp::Mul, Box::new(rhs));
                }
                TokenKind::Slash => {
                    self.advance();
                    let rhs = self.parse_unary()?;
                    lhs = Expr::BinOp(Box::new(lhs), BinOp::Div, Box::new(rhs));
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<Expr, String> {
        match self.peek().kind {
            TokenKind::Minus => {
                self.advance();
                let e = self.parse_unary()?;
                Ok(Expr::Neg(Box::new(e)))
            }
            TokenKind::Plus => {
                self.advance();
                self.parse_unary()
            }
            _ => self.parse_primary(),
        }
    }

    fn parse_primary(&mut self) -> Result<Expr, String> {
        let tok = self.advance();
        match tok.kind {
            TokenKind::Number(n) => Ok(Expr::Number(n)),
            TokenKind::String(s) => Ok(Expr::String(s)),
            TokenKind::HexColor(c) => Ok(Expr::Color(c)),
            TokenKind::Ident(s) => {
                if s == "true" {
                    Ok(Expr::Bool(true))
                } else if s == "false" {
                    Ok(Expr::Bool(false))
                } else if matches!(self.peek().kind, TokenKind::LParen) {
                    let args = self.parse_arg_list()?;
                    Ok(Expr::Call {
                        name: s,
                        args,
                        line: tok.line,
                    })
                } else {
                    Ok(Expr::Ident(s))
                }
            }
            TokenKind::LParen => {
                self.skip_nl();
                if matches!(self.peek().kind, TokenKind::RParen) {
                    self.advance();
                    return Ok(Expr::Tuple(Vec::new()));
                }
                let first = self.parse_pipe()?;
                self.skip_nl();
                if matches!(self.peek().kind, TokenKind::Comma) {
                    let mut items = vec![first];
                    while matches!(self.peek().kind, TokenKind::Comma) {
                        self.advance();
                        self.skip_nl();
                        if matches!(self.peek().kind, TokenKind::RParen) {
                            break;
                        }
                        items.push(self.parse_pipe()?);
                        self.skip_nl();
                    }
                    self.expect(TokenKind::RParen, "')'")?;
                    Ok(Expr::Tuple(items))
                } else {
                    self.expect(TokenKind::RParen, "')'")?;
                    Ok(first)
                }
            }
            TokenKind::LBracket => {
                self.skip_nl();
                let mut items = Vec::new();
                while !matches!(self.peek().kind, TokenKind::RBracket | TokenKind::Eof) {
                    items.push(self.parse_pipe()?);
                    self.skip_nl();
                    if matches!(self.peek().kind, TokenKind::Comma) {
                        self.advance();
                        self.skip_nl();
                    } else {
                        break;
                    }
                }
                self.expect(TokenKind::RBracket, "']'")?;
                Ok(Expr::List(items))
            }
            other => Err(format!(
                "L{}:C{}: unexpected token {:?} in expression",
                tok.line, tok.col, other
            )),
        }
    }

    fn parse_arg_list(&mut self) -> Result<Vec<Arg>, String> {
        self.expect(TokenKind::LParen, "'('")?;
        self.skip_nl();
        let mut args = Vec::new();
        while !matches!(self.peek().kind, TokenKind::RParen | TokenKind::Eof) {
            let arg = if let TokenKind::Ident(k) = self.peek().kind.clone() {
                if self.pos + 1 < self.tokens.len() && self.tokens[self.pos + 1].kind == TokenKind::Equals {
                    self.advance();
                    self.advance();
                    self.skip_nl();
                    Arg {
                        name: Some(k),
                        value: self.parse_pipe()?,
                    }
                } else {
                    Arg {
                        name: None,
                        value: self.parse_pipe()?,
                    }
                }
            } else {
                Arg {
                    name: None,
                    value: self.parse_pipe()?,
                }
            };
            args.push(arg);
            self.skip_nl();
            if matches!(self.peek().kind, TokenKind::Comma) {
                self.advance();
                self.skip_nl();
            } else {
                break;
            }
        }
        self.expect(TokenKind::RParen, "')'")?;
        Ok(args)
    }
}

pub fn parse(src: &str) -> Result<Vec<Stmt>, String> {
    let tokens = tokenize(src)?;
    let mut p = Parser { tokens, pos: 0 };
    p.parse_program()
}
