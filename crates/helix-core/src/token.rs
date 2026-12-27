//! Lexical tokens for Helix.

use crate::span::Span;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Keyword {
    If,
    Elif,
    Else,
    While,
    Def,
    Return,
    Pass,
    And,
    Or,
    Not,
    True,
    False,
    None_,
    Implies,
    For,
    In,
}

impl Keyword {
    pub fn from_ident(s: &str) -> Option<Keyword> {
        Some(match s {
            "if" => Keyword::If,
            "elif" => Keyword::Elif,
            "else" => Keyword::Else,
            "while" => Keyword::While,
            "def" => Keyword::Def,
            "return" => Keyword::Return,
            "pass" => Keyword::Pass,
            "and" => Keyword::And,
            "or" => Keyword::Or,
            "not" => Keyword::Not,
            "True" => Keyword::True,
            "False" => Keyword::False,
            "None" => Keyword::None_,
            "implies" => Keyword::Implies,
            "for" => Keyword::For,
            "in" => Keyword::In,
            _ => return None,
        })
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Keyword::If => "if",
            Keyword::Elif => "elif",
            Keyword::Else => "else",
            Keyword::While => "while",
            Keyword::Def => "def",
            Keyword::Return => "return",
            Keyword::Pass => "pass",
            Keyword::And => "and",
            Keyword::Or => "or",
            Keyword::Not => "not",
            Keyword::True => "True",
            Keyword::False => "False",
            Keyword::None_ => "None",
            Keyword::Implies => "implies",
            Keyword::For => "for",
            Keyword::In => "in",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Tok {
    // Literals
    Int(i64),
    Float(f64),
    Str(String),
    Ident(String),
    Kw(Keyword),

    // Punctuation and operators
    Plus,
    Minus,
    Star,
    Slash,
    SlashSlash,
    Percent,
    Eq,         // ==
    Ne,         // !=
    Lt,         // <
    Le,         // <=
    Gt,         // >
    Ge,         // >=
    Assign,     // =
    LParen,
    RParen,
    LBracket,
    RBracket,
    Comma,
    Colon,
    At,         // @ (contract decorators)

    // Layout
    Newline,
    Indent,
    Dedent,
    Eof,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Token {
    pub kind: Tok,
    pub span: Span,
}

impl Token {
    /// Human-readable description used in parse error messages.
    pub fn describe(&self) -> String {
        match &self.kind {
            Tok::Int(_) => "integer".into(),
            Tok::Float(_) => "float".into(),
            Tok::Str(_) => "string".into(),
            Tok::Ident(n) => format!("name '{n}'"),
            Tok::Kw(k) => format!("'{}'", k.as_str()),
            Tok::Plus => "'+'".into(),
            Tok::Minus => "'-'".into(),
            Tok::Star => "'*'".into(),
            Tok::Slash => "'/'".into(),
            Tok::SlashSlash => "'//'".into(),
            Tok::Percent => "'%'".into(),
            Tok::Eq => "'=='".into(),
            Tok::Ne => "'!='".into(),
            Tok::Lt => "'<'".into(),
            Tok::Le => "'<='".into(),
            Tok::Gt => "'>'".into(),
            Tok::Ge => "'>='".into(),
            Tok::Assign => "'='".into(),
            Tok::LParen => "'('".into(),
            Tok::RParen => "')'".into(),
            Tok::LBracket => "'['".into(),
            Tok::RBracket => "']'".into(),
            Tok::Comma => "','".into(),
            Tok::Colon => "':'".into(),
            Tok::At => "'@'".into(),
            Tok::Newline => "end of line".into(),
            Tok::Indent => "an indented block".into(),
            Tok::Dedent => "end of block".into(),
            Tok::Eof => "end of file".into(),
        }
    }
}
