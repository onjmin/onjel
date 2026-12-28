//! 表を、学ぶ核に渡す形にする（[`crate::domain`]）。

use super::cell::Cell;
use super::lang::{Act, Op, State, Val, accepts};
use super::link::Links;
use super::score::{self, Value};
use super::{Question, Table};
use crate::domain::{self, Domain, Literal, Outcome};
use crate::words::Rarity;
use std::hash::Hasher;

/// 質問1つから見た表
pub struct Sheet<'a> {
    pub table: &'a Table,
    pub links: Links,
    /// 列ごとの、入っているものの種類
    sorts: Vec<u64>,
}

impl<'a> Sheet<'a> {
    pub fn new(question: &str, table: &'a Table, rarity: &Rarity) -> Sheet<'a> {
        let sort = |c: &super::Column| {
            let filled = c.cells.iter().filter(|c| !c.is_empty()).count().max(1);
            let most = |f: fn(&Cell) -> bool| c.cells.iter().filter(|c| f(c)).count() * 2 > filled;
            match () {
                _ if most(|c| c.date.is_some()) => 1,
                _ if most(|c| c.number.is_some() && c.words.len() <= 2) => 2 + u64::from(c.second),
                _ if most(|c| c.number.is_some()) => 4,
                _ => 5,
            }
        };
        let sorts = table.columns.iter().map(sort).collect();
        Sheet { table, links: Links::new(question, table, rarity), sorts }
    }
}

impl Domain for Sheet<'_> {
    type Op = Op;
    type State = State;
    type Answer = Vec<Value>;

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
        self.table.columns.len()
    }

    fn column(&self, i: usize) -> domain::Column<'_> {
        let words = &self.table.columns[i].words;
        domain::Column { words, tags: words, sort: self.sorts[i], place: i, cost: self.links.columns[i] }
    }

    fn values(&self) -> usize {
        self.links.values.len()
    }

    fn value(&self, i: usize) -> domain::Value<'_> {
        let (cost, v) = &self.links.values[i];
        domain::Value {
            column: v.column,
            at: v.at,
            phrase: &v.phrase,
            whole: v.whole,
            count: v.rows.len(),
            all: v.rows.len() == self.table.rows,
            cost: *cost,
        }
    }

    fn literals(&self) -> &[Literal] {
        &self.links.literals
    }

    fn step(&self, state: &State, act: Act) -> Option<State> {
        state.step(act, self.table, &self.links)
    }

    fn outcome(&self, state: &State) -> Option<Outcome<'_>> {
        Some(match state.result()? {
            Val::Cells { view, rows, column } => Outcome {
                class: *view as u64,
                size: rows.len(),
                first: Some(&self.table.columns[*column as usize].cells[rows[0] as usize].words),
            },
            _ => Outcome { class: 3, size: 1, first: None },
        })
    }

    fn shown(&self, state: &State) -> Option<Vec<String>> {
        state.shown(self.table)
    }

    fn read(shown: &[String]) -> Vec<Value> {
        score::values(shown.iter().map(|s| Value::text(s)))
    }

    fn correct(target: &Vec<Value>, own: &Vec<Value>) -> bool {
        score::correct(target, own)
    }

    fn hits(&self, state: &State, target: &Vec<Value>) -> bool {
        state.hits(target, self.table)
    }
}

/// 表を読み込んだ質問
#[derive(Clone, Copy)]
pub struct Task<'a> {
    pub question: &'a Question,
    pub table: &'a Table,
}

impl<'a> crate::learn::Problem for Task<'a> {
    type Domain = Sheet<'a>;

    fn text(&self) -> &str {
        &self.question.text
    }

    fn domain(&self, rarity: &Rarity) -> Sheet<'a> {
        Sheet::new(&self.question.text, self.table, rarity)
    }

    fn answer(&self) -> &Vec<Value> {
        &self.question.answer
    }
}
