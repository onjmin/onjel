//! 領域（表、知識ベースなど）と、学ぶ核のあいだの約束。
//!
//! 核（[`crate::guide`]・[`crate::learn`]）は、ここに書いたものだけを通して領域を見る。どの領域でも、手順は
//! スタックを順に書き換える素子の並びで、素子の「穴」には、列・値・数の候補のどれかを入れる。
//!
//! 領域が用意するのは、素子と、候補と、答え合わせまで。どの素子をいつ使うかは、核が経験から学ぶ。

use std::fmt::Debug;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

/// 素子の穴に、何を入れるか
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Hole {
    None,
    Column,
    Value,
    Literal,
}

pub trait Op: Copy + Eq + Hash + Debug + Send + Sync + 'static {
    const ALL: &'static [Self];
    /// `ALL` の中での番号
    fn number(self) -> u8;
    fn hole(self) -> Hole;
}

/// 素子の一覧から、型と、名前・穴の表を作る
macro_rules! ops {
    ($($id:ident $name:literal $hole:ident),* $(,)?) => {
        #[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
        #[repr(u8)]
        pub enum Op { $($id),* }

        impl Op {
            pub const ALL: &'static [Op] = &[$(Op::$id),*];

            pub fn name(self) -> &'static str {
                match self { $(Op::$id => $name),* }
            }

            pub fn hole(self) -> $crate::domain::Hole {
                match self { $(Op::$id => $crate::domain::Hole::$hole),* }
            }
        }

        impl $crate::domain::Op for Op {
            const ALL: &'static [Op] = Op::ALL;

            fn number(self) -> u8 {
                self as u8
            }

            fn hole(self) -> $crate::domain::Hole {
                self.hole()
            }
        }
    };
}
pub(crate) use ops;

/// 穴を埋めた素子
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Act<O> {
    pub op: O,
    pub hole: u16,
}

/// 列の候補
pub struct Column<'a> {
    /// 名前の語。質問の語と照らす。
    pub words: &'a [String],
    /// 列を見分けるための語。名前だけで足りるなら `words` と同じ。
    pub tags: &'a [String],
    /// 入っているものの種類
    pub sort: u64,
    /// 左から何番目か
    pub place: usize,
    /// 結び付けの費用（ビット）
    pub cost: f64,
}

/// 値の候補。質問の語句が、ある列の値を指しているとみたもの。
pub struct Value<'a> {
    pub column: usize,
    /// 質問の中の位置
    pub at: usize,
    pub phrase: &'a [String],
    /// 値の全体と一致したか
    pub whole: bool,
    /// 指すものの数と、それがすべてか
    pub count: usize,
    pub all: bool,
    /// 結び付けの費用（ビット）
    pub cost: f64,
}

/// 質問に書かれた数や日付。範囲（1990年代など）は両端を持つ。
#[derive(Clone, Debug, PartialEq)]
pub struct Literal {
    pub text: String,
    /// 質問の中の位置
    pub at: usize,
    pub low: f64,
    pub high: f64,
    pub date: bool,
}

/// 答えになれる状態の見え方
pub struct Outcome<'a> {
    /// 答えの種類
    pub class: u64,
    /// 答えに入っているものの数
    pub size: usize,
    /// 先頭の答えの語。計算して出したものには無い。
    pub first: Option<&'a [String]>,
}

/// 質問1つ分の領域
pub trait Domain: Send + Sync {
    type Op: Op;
    type State: Clone + Default + Send + Sync;
    /// 答え合わせに使う形にした答え
    type Answer: Sync;

    /// 状態の型の種類
    fn kind(state: &Self::State) -> u8;
    /// その種類の状態に続けられるか
    fn accepts(op: Self::Op, kind: u8) -> bool;
    /// 同じ中身の状態を見分けるためのもの
    fn mark(state: &Self::State, h: &mut impl Hasher);

    fn columns(&self) -> usize;
    fn column(&self, i: usize) -> Column<'_>;
    fn values(&self) -> usize;
    fn value(&self, i: usize) -> Value<'_>;
    fn literals(&self) -> &[Literal];

    /// 素子を1つ実行する。意味のない結果になるなら None。
    fn step(&self, state: &Self::State, act: Act<Self::Op>) -> Option<Self::State>;
    /// この状態で、素子の穴に入れられる候補の番号（小さい順）。絞らないなら None。
    fn fits(&self, _op: Self::Op, _state: &Self::State) -> Option<Arc<[u16]>> {
        None
    }

    /// 答えになれる状態なら、その見え方
    fn outcome(&self, state: &Self::State) -> Option<Outcome<'_>>;
    /// 答えの、元のままの文字
    fn shown(&self, state: &Self::State) -> Option<Vec<String>>;
    fn read(shown: &[String]) -> Self::Answer;
    fn correct(target: &Self::Answer, own: &Self::Answer) -> bool;
    /// 答えが正解と一致するか
    fn hits(&self, state: &Self::State, target: &Self::Answer) -> bool;
}
