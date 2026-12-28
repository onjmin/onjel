//! 知識ベースを、学ぶ核に渡す形にする（[`crate::domain`]）。

use super::lang::{Act, Op, State, Val, accepts};
use super::link::Links;
use super::score::Answer;
use super::{Base, Read};
use crate::domain::{self, Domain, Literal, Outcome};
use crate::words::Rarity;
use std::hash::Hasher;
use std::sync::Arc;

/// 質問1つから見た知識ベース
pub struct View<'a> {
    pub base: &'a Base,
    pub links: Links,
}

impl Domain for View<'_> {
    type Op = Op;
    type State = State;
    type Answer = Option<Answer>;

    fn kind(state: &State) -> u8 {
        state.kind() as u8
    }

    fn accepts(op: Op, kind: u8) -> bool {
        accepts(op, kind as usize)
    }

    fn mark(state: &State, h: &mut impl Hasher) {
        state.fingerprint(h)
    }

    fn columns(&self) -> usize {
        self.base.columns.len()
    }

    fn column(&self, i: usize) -> domain::Column<'_> {
        let c = &self.base.columns[i];
        // 列の順に意味はないので、位置はどれも同じにする
        domain::Column { words: &c.words, tags: &c.tags, sort: c.sort as u64, place: 3, cost: self.links.column(i) }
    }

    fn values(&self) -> usize {
        self.links.values.len()
    }

    fn value(&self, i: usize) -> domain::Value<'_> {
        let (cost, v) = &self.links.values[i];
        let count = if v.rows.rows.is_empty() { v.facts.rows.len() } else { v.rows.rows.len() };
        domain::Value {
            column: v.column as usize,
            at: v.at[0],
            phrase: &v.phrase,
            whole: true,
            count,
            all: false,
            cost: *cost,
        }
    }

    fn literals(&self) -> &[Literal] {
        &self.links.literals
    }

    fn step(&self, state: &State, act: Act) -> Option<State> {
        state.step(act, self.base, &self.links)
    }

    fn fits(&self, op: Op, state: &State) -> Option<Arc<[u16]>> {
        self.base.fits(op, state, &self.links)
    }

    fn outcome(&self, state: &State) -> Option<Outcome<'_>> {
        let (class, first) = match state.result(self.base, &self.links)? {
            Val::Rows { set, .. } => (5, Some(self.base.name(set.rows[0]).words.as_slice())),
            Val::Relation(c) => (6, Some(self.base.columns[*c as usize].words.as_slice())),
            Val::Cell(d) => {
                let d = &self.base.data[*d as usize];
                let class = match d.read {
                    Read::Text => 0,
                    Read::Number { .. } => 1,
                    Read::Date { .. } => 2,
                };
                (class, Some(d.words.as_slice()))
            }
            Val::Truth(_) => (4, None),
            _ => (3, None),
        };
        Some(Outcome { class, size: 1, first })
    }

    fn shown(&self, state: &State) -> Option<Vec<String>> {
        Some(vec![state.shown(self.base, &self.links)?])
    }

    fn read(shown: &[String]) -> Option<Answer> {
        shown.first().map(|s| Answer::read(s))
    }

    fn correct(target: &Option<Answer>, own: &Option<Answer>) -> bool {
        target.as_ref().zip(own.as_ref()).is_some_and(|(t, o)| t.same(o))
    }

    fn hits(&self, state: &State, target: &Option<Answer>) -> bool {
        state.shown(self.base, &self.links).is_some_and(|s| Self::correct(target, &Some(Answer::read(&s))))
    }
}

/// 質問と、その正解。公式の一覧には正しい手順も付いているが、ここには持たない。
pub struct Question {
    pub id: String,
    pub text: String,
    pub answer: Option<Answer>,
}

/// 知識ベースと組にした質問
#[derive(Clone, Copy)]
pub struct Task<'a> {
    pub question: &'a Question,
    pub base: &'a Base,
}

impl<'a> crate::learn::Problem for Task<'a> {
    type Domain = View<'a>;

    fn text(&self) -> &str {
        &self.question.text
    }

    fn domain(&self, rarity: &Rarity) -> View<'a> {
        View { base: self.base, links: Links::new(&self.question.text, self.base, rarity) }
    }

    fn answer(&self) -> &Option<Answer> {
        &self.question.answer
    }
}
