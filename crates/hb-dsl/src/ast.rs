#[derive(Debug, Clone)]
pub struct Arg {
    pub name: Option<String>,
    pub value: Expr,
}

#[derive(Debug, Clone)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
}

#[derive(Debug, Clone)]
pub enum Expr {
    Number(f64),
    String(String),
    Bool(bool),
    Color([f32; 3]),
    Ident(String),
    Tuple(Vec<Expr>),
    List(Vec<Expr>),
    Range(Box<Expr>, Box<Expr>),
    Neg(Box<Expr>),
    BinOp(Box<Expr>, BinOp, Box<Expr>),
    Call {
        name: String,
        args: Vec<Arg>,
        line: usize,
    },
    Pipe {
        lhs: Box<Expr>,
        op_name: String,
        args: Vec<Arg>,
        line: usize,
    },
}

#[derive(Debug, Clone)]
pub enum Stmt {
    Assign {
        name: String,
        expr: Expr,
        line: usize,
    },
    Expr {
        expr: Expr,
        line: usize,
    },
    RigBlock {
        id: String,
        origin: Vec<Arg>,
        body: Vec<Stmt>,
        line: usize,
    },
}
