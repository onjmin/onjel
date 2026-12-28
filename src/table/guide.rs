//! 経験に導かれる探索。質問の語・直前の素子・表の列などの特徴から、次の一歩のありそうさを決める。
//!
//! 一歩は「止まるか」「どの素子か」「穴に何を入れるか」の3つの選択に分ける。どれも特徴の重みの
//! 和で決まり、重みは [`super::learn`] が経験から作る。経験がないときは、結び付け役の費用だけが効く。
//!
//! 部品（名前の付いた素子の並び）は、選ぶと残りの素子が決まる。穴は1つずつ埋める。

use super::Table;
use super::lang::{Act, Hole, KINDS, Op, State, Val, valid};
use super::link::{Links, Rarity, same, words};
use super::score::Value;
use crate::search::Tok;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::OnceLock;

const BASE: usize = Op::ALL.len();
const START: u8 = u8::MAX;
const NOWHERE: u16 = u16::MAX;
/// 経験にこの回数以上現れた語だけを、手がかりに使う
const KNOWN: u32 = 3;
/// 重みの置き場所の数
pub const WEIGHTS: usize = 1 << 21;

/// 経験から得たもの
#[derive(Clone)]
pub struct Model {
    pub weights: Vec<f32>,
    /// 部品。素子の番号の並び。
    pub parts: Vec<Vec<Tok>>,
}

/// 結び付け役の費用に掛ける重み。経験がないときの値は1。
const LINK: u64 = 1;

impl Default for Model {
    fn default() -> Self {
        let mut m = Model { weights: vec![0.0; WEIGHTS], parts: vec![] };
        for op in 0..BASE as u64 {
            m.weights[slot(feature(9, op, 0), LINK) as usize] = 1.0;
        }
        m
    }
}

fn mix(a: u64, b: u64) -> u64 {
    let x = (a ^ b.rotate_left(32)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let x = (x ^ (x >> 29)).wrapping_add(b).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^ (x >> 32)
}

fn feature(kind: u64, a: u64, b: u64) -> u64 {
    mix(mix(kind, a), b)
}

/// 選択肢と特徴の組の、重みの置き場所
fn slot(choice: u64, feature: u64) -> u32 {
    (mix(choice, feature) % WEIGHTS as u64) as u32
}

fn word(w: &str) -> u64 {
    let mut h = DefaultHasher::new();
    w.hash(&mut h);
    h.finish()
}

fn valid_ops() -> &'static Vec<Vec<Op>> {
    static V: OnceLock<Vec<Vec<Op>>> = OnceLock::new();
    V.get_or_init(|| (0..KINDS).map(valid).collect())
}

/// 質問1つについて、探索の前に用意しておくもの
pub struct Scene<'a> {
    pub table: &'a Table,
    pub links: Links,
    pub target: &'a [Value],
    /// 質問の語と、隣り合う2語
    words: Vec<u64>,
    columns: Vec<Vec<u64>>,
    values: Vec<Vec<u64>>,
    literals: Vec<Vec<u64>>,
    /// 列の名前・値・数が占める、質問の中の位置
    column_at: Vec<u64>,
    value_at: Vec<u64>,
    literal_at: Vec<u64>,
    /// 値か数として読める、質問の中の位置
    linkable: u64,
    tokens: Vec<String>,
}

fn span(at: usize, n: usize) -> u64 {
    (at..(at + n).min(64)).fold(0, |m, i| m | 1 << i)
}

fn bucket(n: usize) -> u64 {
    [1, 2, 3, 5, 10].iter().filter(|b| n >= **b).count() as u64
}

impl<'a> Scene<'a> {
    pub fn new(question: &str, target: &'a [Value], table: &'a Table, rarity: &Rarity) -> Scene<'a> {
        let links = Links::new(question, table, rarity);
        let q = words(question);
        let known = |w: &String| rarity.count(w) >= KNOWN;
        let at = |i: usize| match q.get(i) {
            Some(w) if known(w) => word(w),
            Some(_) => 2,
            None => 3,
        };
        let mut ws: Vec<u64> = q.iter().filter(|w| known(w)).map(|w| word(w)).collect();
        ws.extend(
            (0..q.len().saturating_sub(1)).filter(|i| known(&q[*i]) && known(&q[i + 1])).map(|i| mix(at(i), at(i + 1))),
        );
        ws.push(feature(20, links.literals.len().min(2) as u64, 0));
        ws.push(feature(
            21,
            links
                .values
                .iter()
                .filter(|v| v.1.whole)
                .map(|v| v.1.at)
                .collect::<std::collections::BTreeSet<_>>()
                .len()
                .min(3) as u64,
            0,
        ));
        ws.sort_unstable();
        ws.dedup();
        // 前後の語。「most points」の most など。
        let around = |from: usize, n: usize| {
            let before = if from == 0 { 4 } else { at(from - 1) };
            [feature(30, before, 0), feature(31, at(from + n), 0), feature(32, (from.min(8) / 2) as u64, 0)]
        };
        let types: Vec<u64> = table
            .columns
            .iter()
            .map(|c| {
                let filled = c.cells.iter().filter(|c| !c.is_empty()).count().max(1);
                let most = |f: fn(&super::cell::Cell) -> bool| c.cells.iter().filter(|c| f(c)).count() * 2 > filled;
                let plain = |c: &super::cell::Cell| c.number.is_some() && c.words.len() <= 2;
                match () {
                    _ if most(|c| c.date.is_some()) => 1,
                    _ if most(plain) => 2 + u64::from(c.second),
                    _ if most(|c| c.number.is_some()) => 4,
                    _ => 5,
                }
            })
            .collect();
        let mut column_at = Vec::new();
        let columns = table
            .columns
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let hits: Vec<usize> = (0..q.len()).filter(|j| c.words.iter().any(|w| same(&q[*j], w))).collect();
                let found = c.words.iter().filter(|w| q.iter().any(|q| same(q, w))).count();
                column_at.push(hits.iter().fold(0, |m, j| m | span(*j, 1)));
                let part = if found == 0 { 0 } else { 1 + u64::from(found == c.words.len()) };
                let mut f = vec![feature(40, types[i], 0), feature(41, part, 0), feature(42, i.min(3) as u64, 0)];
                f.extend(c.words.iter().map(|w| feature(43, word(w), 0)));
                f.extend(ws.iter().map(|w| feature(44, *w, types[i])));
                f.extend(ws.iter().flat_map(|w| c.words.iter().map(|h| feature(45, *w, word(h)))));
                if let Some(first) = hits.first() {
                    f.extend(around(*first, 1).iter().map(|a| mix(*a, 1)));
                    f.extend(around(hits[hits.len() - 1], 1).iter().map(|a| mix(*a, 2)));
                }
                f
            })
            .collect();
        let values: Vec<Vec<u64>> = links
            .values
            .iter()
            .map(|(_, v)| {
                let bits: f64 = v.phrase.iter().map(|w| rarity.bits(w)).sum();
                let head = u64::from(column_at[v.column] != 0);
                let mut f = vec![
                    feature(50, u64::from(v.whole), 0),
                    feature(51, bucket(v.rows.len()), u64::from(v.rows.len() == table.rows)),
                    feature(52, (bits / 3.0).min(6.0) as u64, u64::from(v.whole)),
                    feature(53, v.phrase.len().min(4) as u64, 0),
                    feature(54, types[v.column], u64::from(v.whole)),
                    feature(55, head, 0),
                    feature(56, v.column.min(3) as u64, 0),
                ];
                f.extend(around(v.at, v.phrase.len()));
                if v.phrase.len() == 1 && known(&v.phrase[0]) {
                    f.push(feature(57, word(&v.phrase[0]), 0));
                }
                f
            })
            .collect();
        let literals = links
            .literals
            .iter()
            .map(|l| {
                let kind = u64::from(l.date) * 2 + u64::from(l.low != l.high);
                let spelled = u64::from(!l.text.starts_with(|c: char| c.is_ascii_digit()));
                let mut f = vec![feature(60, kind, spelled), feature(61, u64::from(super::cell::is_year(l.low)), 0)];
                f.extend(around(l.at, 1));
                if known(&l.text) {
                    f.push(feature(62, word(&l.text), 0));
                }
                f
            })
            .collect();
        let value_at: Vec<u64> = links.values.iter().map(|(_, v)| span(v.at, v.phrase.len())).collect();
        let literal_at: Vec<u64> = links.literals.iter().map(|l| span(l.at, 1)).collect();
        // よくある語だけの一致は、値として読めるとはみなさない
        let strong = |w: &String| rarity.bits(w) >= 5.0;
        let linkable = links
            .values
            .iter()
            .zip(&value_at)
            .filter(|(v, _)| v.1.phrase.iter().any(strong))
            .fold(0, |m, (_, s)| m | s)
            | literal_at.iter().fold(0, |m, s| m | s);
        Scene {
            table,
            links,
            target,
            words: ws,
            columns,
            values,
            literals,
            column_at,
            value_at,
            literal_at,
            linkable,
            tokens: q,
        }
    }
}

/// 探索の途中で、次の選択に効く文脈
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct Context {
    /// 直前の素子
    last: u8,
    kind: u8,
    /// 使った値の数
    values: u8,
    /// 直前に使った列
    column: u16,
    /// 使い終えた、質問の中の位置
    used: u64,
    steps: u8,
}

const EMPTY: Context = Context { last: START, kind: 0, values: 0, column: NOWHERE, used: 0, steps: 0 };

/// 選択肢の確率（自然対数）と、確率の高い順
struct Choice {
    ids: Vec<u16>,
    log: Vec<f32>,
    order: Vec<u16>,
    /// 学ぶとき、実際に選んだ重みの合計と、選択肢ごとの内訳
    seen: f32,
    chosen: Vec<f32>,
}

impl Choice {
    fn new(ids: Vec<u16>, mut score: Vec<f32>) -> Choice {
        let max = score.iter().copied().fold(f32::MIN, f32::max);
        let sum: f32 = score.iter().map(|s| (s - max).exp()).sum();
        let z = max + sum.ln();
        score.iter_mut().for_each(|s| *s -= z);
        let mut order: Vec<u16> = (0..ids.len() as u16).collect();
        order.sort_by(|a, b| score[*b as usize].total_cmp(&score[*a as usize]).then(a.cmp(b)));
        Choice { chosen: vec![0.0; ids.len()], ids, log: score, order, seen: 0.0 }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Key {
    /// 直前の素子、型の種類、使った値の数
    Token(u8, u8, u8),
    /// 穴を持つ素子、直前の列、使った位置
    Fill(u8, u16, u64),
}

/// 1つの質問についての選択の確率。同じ文脈の計算は使い回す。
pub struct Guide<'a> {
    model: &'a Model,
    pub scene: &'a Scene<'a>,
    choices: Vec<Choice>,
    keys: Vec<Key>,
    at: HashMap<Key, u32>,
    /// 素子と部品ごとの、質問の語による重み
    by_word: Vec<f32>,
    names: Vec<u64>,
}

const LN2: f32 = std::f32::consts::LN_2;

fn bits(log: f32) -> u32 {
    (-log / LN2 * 256.0).round().clamp(0.0, 1e8) as u32
}

fn token_context(last: u8, kind: u8, values: u8) -> [u64; 4] {
    let (l, k, v) = (last as u64, kind as u64, values as u64);
    [feature(1, 0, 0), feature(2, l, 0), feature(3, k, v), feature(4, l, k)]
}

impl<'a> Guide<'a> {
    pub fn new(model: &'a Model, scene: &'a Scene<'a>) -> Guide<'a> {
        // 部品の重みは番号ではなく中身に結び付くので、部品を作り直しても引き継がれる
        let part = |p: &Vec<Tok>| p.iter().fold(feature(11, 0, 0), |h, t| mix(h, *t as u64 + 1));
        let names: Vec<u64> = (0..BASE as u64).map(|o| feature(10, o, 0)).chain(model.parts.iter().map(part)).collect();
        let by_word =
            names.iter().map(|n| scene.words.iter().map(|w| model.weights[slot(*n, *w) as usize]).sum()).collect();
        Guide { model, scene, choices: vec![], keys: vec![], at: HashMap::new(), by_word, names }
    }

    fn weight(&self, choice: u64, feature: u64) -> f32 {
        self.model.weights[slot(choice, feature) as usize]
    }

    fn first(&self, token: usize) -> Op {
        Op::ALL[if token < BASE { token } else { self.model.parts[token - BASE][0] as usize }]
    }

    fn fillable(&self, op: Op) -> bool {
        match op.hole() {
            Hole::Value => !self.scene.links.values.is_empty(),
            Hole::Literal => !self.scene.links.literals.is_empty(),
            _ => true,
        }
    }

    fn choice(&mut self, key: Key) -> u32 {
        if let Some(i) = self.at.get(&key) {
            return *i;
        }
        let c = match key {
            Key::Token(last, kind, values) => {
                let ops = &valid_ops()[kind as usize];
                let ids: Vec<u16> = (0..self.names.len())
                    .filter(|t| ops.contains(&self.first(*t)) && self.fillable(self.first(*t)))
                    .map(|t| t as u16)
                    .collect();
                let context = token_context(last, kind, values);
                let score = |t: &u16| {
                    let n = self.names[*t as usize];
                    self.by_word[*t as usize] + context.iter().map(|f| self.weight(n, *f)).sum::<f32>()
                };
                let score = ids.iter().map(score).collect();
                Choice::new(ids, score)
            }
            Key::Fill(op, ..) => {
                let n = feature(9, op as u64, 0);
                let count = match Op::ALL[op as usize].hole() {
                    Hole::Column => self.scene.columns.len(),
                    Hole::Value => self.scene.values.len(),
                    _ => self.scene.literals.len(),
                };
                let score = (0..count)
                    .map(|i| {
                        let (own, more) = self.fill(key, i);
                        own.iter().chain(&more).map(|f| self.weight(n, *f)).sum::<f32>()
                            + self.weight(n, LINK) * self.link(op, i)
                    })
                    .collect();
                Choice::new((0..count as u16).collect(), score)
            }
        };
        self.choices.push(c);
        self.keys.push(key);
        self.at.insert(key, self.choices.len() as u32 - 1);
        self.choices.len() as u32 - 1
    }

    /// 結び付け役の費用（自然対数の確率）
    fn link(&self, op: u8, i: usize) -> f32 {
        match Op::ALL[op as usize].hole() {
            Hole::Column => -self.scene.links.columns[i] as f32 * LN2,
            Hole::Value => -self.scene.links.values[i].0 as f32 * LN2,
            _ => 0.0,
        }
    }

    /// 穴に入る候補の特徴。前もって決まるものと、文脈によるもの。
    fn fill(&self, key: Key, i: usize) -> (&'a [u64], [u64; 2]) {
        let Key::Fill(op, column, used) = key else { unreachable!() };
        let s = self.scene;
        match Op::ALL[op as usize].hole() {
            Hole::Column => (&s.columns[i], [feature(70, u64::from(column == i as u16), 0), 0]),
            Hole::Value => {
                let own = &s.links.values[i].1;
                let again = u64::from(s.value_at[i] & used != 0);
                (&s.values[i], [feature(71, again, 0), feature(72, u64::from(column == own.column as u16), again)])
            }
            _ => (&s.literals[i], [feature(73, u64::from(s.literal_at[i] & used != 0), 0), 0]),
        }
    }

    fn fill_key(op: Op, c: &Context) -> Key {
        match op.hole() {
            Hole::Column => Key::Fill(op as u8, c.column, 0),
            _ => Key::Fill(op as u8, c.column, c.used),
        }
    }

    /// 止まるかどうかに効く特徴。答えになれない状態なら None。
    fn stop(&self, state: &State, c: &Context) -> Option<Vec<u64>> {
        let s = self.scene;
        let (class, size, first) = match state.result()? {
            Val::Cells { view, rows, column } => (*view as u64, rows.len(), Some((*column, rows[0]))),
            _ => (3, 1, None),
        };
        let shape = feature(80, class, size.min(3) as u64);
        let left = s.linkable & !c.used;
        let uncovered = if s.linkable == 0 { 4 } else { left.count_ones() * 3 / s.linkable.count_ones() } as u64;
        // 質問に書いてある値をそのまま答えていないか
        let echo = first.is_some_and(|(col, r)| {
            let w = &s.table.columns[col as usize].cells[r as usize].words;
            !w.is_empty() && s.tokens.windows(w.len()).any(|q| q == w.as_slice())
        });
        let mut f = vec![
            feature(81, 0, 0),
            feature(82, c.last as u64, 0),
            shape,
            feature(83, shape, c.last as u64),
            feature(84, uncovered, 0),
            feature(85, left.count_ones().min(4) as u64, 0),
            feature(86, c.steps.min(8) as u64, 0),
            feature(87, u64::from(echo), size.min(2) as u64),
            feature(88, c.values as u64, c.last as u64),
        ];
        for w in &s.words {
            f.push(feature(90, *w, shape));
            f.push(feature(91, *w, c.last as u64));
            if echo {
                f.push(feature(92, *w, 0));
            }
        }
        Some(f)
    }

    fn stop_score(&self, f: &[u64]) -> f32 {
        f.iter().map(|f| self.weight(8, *f)).sum()
    }

    fn after(&self, c: &Context, act: Act, state: &State) -> Context {
        let i = act.hole as usize;
        let s = self.scene;
        let (column, at, value) = match act.op.hole() {
            Hole::None => (c.column, 0, 0),
            Hole::Column => (act.hole, s.column_at[i], 0),
            Hole::Value => (s.links.values[i].1.column as u16, s.value_at[i], 1),
            Hole::Literal => (c.column, s.literal_at[i], 0),
        };
        Context {
            last: act.op as u8,
            kind: state.kind() as u8,
            values: (c.values + value).min(3),
            column,
            used: c.used | at,
            steps: c.steps + 1,
        }
    }
}

fn log_sigmoid(x: f32) -> f32 {
    -(1.0 + (-x).exp()).ln()
}

/// 部品を選んだ後の、残りの素子（部品の番号と位置）
type Plan = Option<(u16, u8)>;

struct Node {
    state: State,
    context: Context,
    cost: u32,
    plan: Plan,
}

/// 探索の記録
pub struct Trace {
    nodes: Vec<Node>,
    ways: Vec<Vec<(u32, Act, u32)>>,
    /// 答えになった節と、止まる費用まで含めた費用。安い順。
    pub stops: Vec<(u32, u32)>,
    /// 正解になった節と、そのときの仕事量。学ぶときだけ記録する。
    pub hits: Vec<(u64, u32, u32)>,
    pub work: u64,
}

/// 探索をいつやめるか
#[derive(Clone, Copy)]
pub struct Limit {
    /// 素子の実行回数の上限
    pub budget: u64,
    /// 最初の答え（学ぶときは最初の正解）より、何ビット高い費用まで続けるか
    pub margin: f64,
}

impl<'a> Guide<'a> {
    /// `learning` なら正解を集め、そうでなければ正解を見ずに、ありそうな答えを集める。
    pub fn search(&mut self, limit: Limit, learning: bool) -> Trace {
        let margin = (limit.margin * 256.0) as u32;
        let mut t = Trace { nodes: vec![], ways: vec![], stops: vec![], hits: vec![], work: 0 };
        let mut seen: HashMap<u64, u32> = HashMap::new();
        let mut queue: Queue = BinaryHeap::new();
        self.push(&mut t, &mut queue, State::default(), EMPTY, 0, None, learning);
        t.ways.push(vec![]);
        let mut end = u32::MAX;
        while let Some(Reverse((cost, id, stage, token, choice, rank, base))) = queue.pop() {
            if cost > end || t.work >= limit.budget {
                break;
            }
            if stage == 0 {
                t.stops.push((cost, id));
                if !learning || t.nodes[id as usize].state.hits(self.scene.target, self.scene.table) {
                    end = end.min(cost.saturating_add(margin));
                }
                continue;
            }
            let c = &self.choices[choice as usize];
            let picked = c.order[rank as usize] as usize;
            let value = c.ids[picked];
            if let Some(next) = c.order.get(rank as usize + 1) {
                let cost = base + bits(c.log[*next as usize]);
                queue.push(Reverse((cost, id, stage, token, choice, rank + 1, base)));
            }
            let node = &t.nodes[id as usize];
            let (token, op) = match (stage, node.plan) {
                (1, _) => (value, self.first(value as usize)),
                (_, Some((p, at))) => (token, Op::ALL[self.model.parts[p as usize][at as usize] as usize]),
                _ => (token, self.first(token as usize)),
            };
            if stage == 1 && op.hole() != Hole::None {
                self.fill_queue(&mut queue, &t.nodes[id as usize], id, op, token, cost);
                continue;
            }
            let act = Act { op, hole: if stage == 2 { value } else { 0 } };
            self.advance(&mut t, &mut queue, &mut seen, id, act, token, cost, learning);
        }
        t
    }

    fn fill_queue(&mut self, queue: &mut Queue, node: &Node, id: u32, op: Op, token: u16, base: u32) {
        let i = self.choice(Self::fill_key(op, &node.context));
        let c = &self.choices[i as usize];
        if let Some(first) = c.order.first() {
            queue.push(Reverse((base + bits(c.log[*first as usize]), id, 2, token, i, 0, base)));
        }
    }

    /// 素子を1つ実行し、着いた状態を加える。部品の途中で穴のない素子が続く間は、続けて実行する。
    #[allow(clippy::too_many_arguments)]
    fn advance(
        &mut self,
        t: &mut Trace,
        queue: &mut Queue,
        seen: &mut HashMap<u64, u32>,
        id: u32,
        act: Act,
        token: u16,
        cost: u32,
        learning: bool,
    ) {
        let (mut id, mut act) = (id, act);
        loop {
            t.work += 1;
            let node = &t.nodes[id as usize];
            let Some(state) = node.state.step(act, self.scene.table, &self.scene.links) else { return };
            let context = self.after(&node.context, act, &state);
            let (part, at) = node.plan.unwrap_or((token.wrapping_sub(BASE as u16), 0));
            let part_len = if (token as usize) < BASE { 0 } else { self.model.parts[part as usize].len() };
            let plan = (at as usize + 1 < part_len).then_some((part, at + 1));
            let mut h = DefaultHasher::new();
            state.fingerprint(&mut h);
            if let Some((p, at)) = plan {
                self.model.parts[p as usize][at as usize..].hash(&mut h);
            }
            let new = t.nodes.len() as u32;
            if let Some(old) = seen.get(&h.finish()) {
                if *old != id {
                    t.ways[*old as usize].push((id, act, cost));
                }
                return;
            }
            seen.insert(h.finish(), new);
            self.push(t, queue, state, context, cost, plan, learning);
            t.ways.push(vec![(id, act, cost)]);
            let Some((p, at)) = plan else { return };
            let op = Op::ALL[self.model.parts[p as usize][at as usize] as usize];
            if !valid_ops()[t.nodes[new as usize].context.kind as usize].contains(&op) || !self.fillable(op) {
                return;
            }
            if op.hole() != Hole::None {
                let i = self.choice(Self::fill_key(op, &t.nodes[new as usize].context));
                let c = &self.choices[i as usize];
                if let Some(first) = c.order.first() {
                    queue.push(Reverse((cost + bits(c.log[*first as usize]), new, 2, token, i, 0, cost)));
                }
                return;
            }
            (id, act) = (new, Act { op, hole: 0 });
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn push(
        &mut self,
        t: &mut Trace,
        queue: &mut Queue,
        state: State,
        context: Context,
        cost: u32,
        plan: Plan,
        learning: bool,
    ) {
        let id = t.nodes.len() as u32;
        let mut onward = cost;
        if plan.is_none() {
            if let Some(f) = self.stop(&state, &context) {
                let s = self.stop_score(&f);
                let stop = cost + bits(log_sigmoid(s));
                onward += bits(log_sigmoid(-s));
                queue.push(Reverse((stop, id, 0, 0, 0, 0, 0)));
                if learning && state.hits(self.scene.target, self.scene.table) {
                    t.hits.push((t.work, stop, id));
                }
            }
            let i = self.choice(Key::Token(context.last, context.kind, context.values));
            let c = &self.choices[i as usize];
            if let Some(first) = c.order.first() {
                queue.push(Reverse((onward + bits(c.log[*first as usize]), id, 1, 0, i, 0, onward)));
            }
        }
        t.nodes.push(Node { state, context, cost, plan });
    }
}

/// 探索の待ち行列。(費用, 節, 段, 素子か部品, 選択, 順位)。段は 0:止まる 1:素子を選ぶ 2:穴を埋める
type Queue = BinaryHeap<Reverse<(u32, u32, u8, u16, u32, u16, u32)>>;

/// 答えになった節。(仕事量, 止まる費用まで含めた費用, 節)
type Ends = Vec<(u64, u32, u32)>;

/// 答えの候補
pub struct Candidate {
    /// 表に書かれているままの文字
    pub shown: Vec<String>,
    /// 見つかった候補の確からしさの合計に占める割合
    pub share: f64,
    /// この答えになる手順のうち、最もありそうなもの
    pub program: Vec<Act>,
}

impl Trace {
    /// 答えごとに、同じ答えになる節の確からしさを足し、最も高いものを返す。
    pub fn best(&self, table: &Table) -> Option<Vec<Value>> {
        Some(super::score::values(self.shown(table)?.iter().map(|s| Value::text(s))))
    }

    /// [`Trace::best`] の、表に書かれているままの文字
    pub fn shown(&self, table: &Table) -> Option<Vec<String>> {
        self.sums(table).into_iter().max_by(|a, b| a.1.0.total_cmp(&b.1.0).then_with(|| b.0.cmp(&a.0))).map(|b| b.0)
    }

    /// 答えごとの、確からしさの合計と、その答えになる節
    fn sums(&self, table: &Table) -> HashMap<Vec<String>, (f64, Ends)> {
        let mut sums: HashMap<Vec<String>, (f64, Ends)> = HashMap::new();
        for (cost, id) in &self.stops {
            let Some(shown) = self.nodes[*id as usize].state.shown(table) else { continue };
            let e = sums.entry(shown).or_default();
            e.0 += (-(*cost as f64) / 256.0).exp2();
            e.1.push((self.work, *cost, *id));
        }
        sums
    }

    /// 見つかった答えの候補を、選ばれやすい順に並べる。先頭が [`Trace::shown`]。
    pub fn candidates(&self, table: &Table) -> Vec<Candidate> {
        let mut all: Vec<_> = self.sums(table).into_iter().collect();
        all.sort_by(|a, b| b.1.0.total_cmp(&a.1.0).then_with(|| a.0.cmp(&b.0)));
        let total: f64 = all.iter().map(|a| a.1.0).sum();
        all.into_iter()
            .map(|(shown, (sum, ends))| Candidate {
                shown,
                share: sum / total,
                program: self.paths(ends, 1).pop().map(|p| p.1).unwrap_or_default(),
            })
            .collect()
    }

    /// 答えになった節を、安い順に `limit` 個まで。(止まるところまで含めた費用, 最もありそうな手順, 答え)
    pub fn listed(&self, table: &Table, limit: usize) -> Vec<(u32, Vec<Act>, Vec<String>)> {
        let one = |s: &(u32, u32)| {
            let shown = self.nodes[s.1 as usize].state.shown(table)?;
            Some((s.0, self.paths(vec![(self.work, s.0, s.1)], 1).pop()?.1, shown))
        };
        self.stops.iter().filter_map(one).take(limit).collect()
    }

    /// 答えになる手順を、安い順に `limit` 個まで。[`Trace::listed`] と違い、同じ状態に着く別の手順も、それぞれ挙げる。
    pub fn spelled(&self, table: &Table, limit: usize) -> Vec<(u32, Vec<Act>)> {
        let ends = self.stops.iter().filter(|s| self.nodes[s.1 as usize].state.shown(table).is_some());
        self.paths(ends.map(|s| (self.work, s.0, s.1)).collect(), limit)
    }

    /// 答えとして選んだものを出す、最もありそうな手順
    pub fn chosen(&self, table: &Table) -> Option<Vec<Act>> {
        let best = self.best(table)?;
        let same = |id: u32| self.nodes[id as usize].state.hits(&best, table);
        let ends = self.stops.iter().filter(|s| same(s.1)).map(|s| (self.work, s.0, s.1)).collect();
        self.paths(ends, 1).pop().map(|p| p.1)
    }

    /// 正解に着く手順を、安い順に `limit` 個まで挙げる（[`super::search::Reach::programs`] と同じ方法）。
    pub fn programs(&self, limit: usize) -> Vec<(u32, Vec<Act>)> {
        self.paths(self.hits.clone(), limit)
    }

    fn paths(&self, ends: Ends, limit: usize) -> Vec<(u32, Vec<Act>)> {
        let mut paths: Vec<(u32, u32, Vec<Act>)> = Vec::new();
        let mut queue = BinaryHeap::new();
        let mut out: Vec<(u32, Vec<Act>)> = Vec::new();
        for (_, stop, node) in &ends {
            queue.push(Reverse((*stop, paths.len(), 0usize)));
            paths.push((stop - self.nodes[*node as usize].cost, *node, vec![]));
        }
        let mut turns = 0;
        while let Some(Reverse((total, i, rank))) = queue.pop() {
            turns += 1;
            let (tail, node, ref acts) = paths[i];
            if node == 0 {
                let acts: Vec<Act> = acts.iter().rev().copied().collect();
                if !out.iter().any(|(_, o)| *o == acts) {
                    out.push((total, acts));
                }
                if out.len() == limit || turns > limit * 100 {
                    break;
                }
                continue;
            }
            let ways = &self.ways[node as usize];
            let (parent, act, cost) = ways[rank];
            let mut acts = acts.clone();
            acts.push(act);
            if let Some((_, _, next)) = ways.get(rank + 1) {
                queue.push(Reverse((tail + next, i, rank + 1)));
            }
            queue.push(Reverse((total, paths.len(), 0)));
            paths.push((tail + cost.saturating_sub(self.nodes[parent as usize].cost), parent, acts));
        }
        out
    }
}

/// 手順を、部品と素子の並びに区切る。長い部品から当てはめる。
pub fn segment(prog: &[Act], parts: &[Vec<Tok>]) -> Vec<(u16, usize)> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < prog.len() {
        let fits = |p: &&(usize, &Vec<Tok>)| {
            prog.len() >= i + p.1.len() && p.1.iter().zip(&prog[i..]).all(|(t, a)| *t == a.op as Tok)
        };
        let best = parts.iter().enumerate().collect::<Vec<_>>();
        let best = best.iter().filter(fits).max_by_key(|p| p.1.len());
        let (token, len) = best.map_or((prog[i].op as u16, 1), |(n, p)| ((BASE + n) as u16, p.len()));
        out.push((token, len));
        i += len;
    }
    out
}

/// 1つの手順をたどり直した記録
struct Replay {
    log: f32,
    /// (選択, 選んだ位置)
    picks: Vec<(u32, u16)>,
    /// (特徴, 止まる確率, 実際に止まったか)
    stops: Vec<(Vec<u64>, f32, bool)>,
}

impl Guide<'_> {
    fn replay(&mut self, prog: &[Act]) -> Option<Replay> {
        let mut r = Replay { log: 0.0, picks: vec![], stops: vec![] };
        let (mut state, mut c) = (State::default(), EMPTY);
        let mut i = 0;
        let pick = |g: &mut Self, r: &mut Replay, key: Key, id: u16| -> Option<()> {
            let n = g.choice(key);
            let ch = &g.choices[n as usize];
            let at = ch.ids.iter().position(|x| *x == id)?;
            r.log += ch.log[at];
            r.picks.push((n, at as u16));
            Some(())
        };
        let parts = &self.model.parts;
        for (token, len) in segment(prog, parts) {
            if let Some(f) = self.stop(&state, &c) {
                let s = self.stop_score(&f);
                r.log += log_sigmoid(-s);
                r.stops.push((f, log_sigmoid(s).exp(), false));
            }
            pick(self, &mut r, Key::Token(c.last, c.kind, c.values), token)?;
            for act in &prog[i..i + len] {
                if act.op.hole() != Hole::None {
                    pick(self, &mut r, Self::fill_key(act.op, &c), act.hole)?;
                }
                state = state.step(*act, self.scene.table, &self.scene.links)?;
                c = self.after(&c, *act, &state);
            }
            i += len;
        }
        let f = self.stop(&state, &c)?;
        let s = self.stop_score(&f);
        r.log += log_sigmoid(s);
        r.stops.push((f, log_sigmoid(s).exp(), true));
        Some(r)
    }

    /// 手順ごとの確からしさの配分（和は1）
    pub fn shares(&mut self, progs: &[Vec<Act>]) -> Vec<f32> {
        let logs: Vec<f32> = progs.iter().map(|p| self.replay(p).map_or(f32::MIN, |r| r.log)).collect();
        shares(&logs)
    }

    /// 正解に着く手順の確からしさの和を上げる向き。(重みの場所, 傾き) の並び。
    pub fn slope(&mut self, progs: &[Vec<Act>]) -> Vec<(u32, f32)> {
        let runs: Vec<Replay> = progs.iter().filter_map(|p| self.replay(p)).collect();
        let share = shares(&runs.iter().map(|r| r.log).collect::<Vec<_>>());
        let mut out: Vec<(u32, f32)> = Vec::new();
        for (r, share) in runs.iter().zip(share) {
            if share < 1e-3 {
                continue;
            }
            for (n, at) in &r.picks {
                let c = &mut self.choices[*n as usize];
                c.seen += share;
                c.chosen[*at as usize] += share;
            }
            for (f, p, stopped) in &r.stops {
                let d = share * (f32::from(*stopped) - p);
                out.extend(f.iter().map(|f| (slot(8, *f), d)));
            }
        }
        let mut words = vec![0.0f32; self.names.len()];
        for (c, key) in self.choices.iter().zip(&self.keys) {
            if c.seen == 0.0 {
                continue;
            }
            for (i, id) in c.ids.iter().enumerate() {
                let d = c.chosen[i] - c.seen * c.log[i].exp();
                if d.abs() < 1e-4 {
                    continue;
                }
                match *key {
                    Key::Token(last, kind, values) => {
                        words[*id as usize] += d;
                        let n = self.names[*id as usize];
                        out.extend(token_context(last, kind, values).map(|f| (slot(n, f), d)));
                    }
                    Key::Fill(op, ..) => {
                        let n = feature(9, op as u64, 0);
                        let (own, more) = self.fill(*key, i);
                        out.extend(own.iter().chain(&more).map(|f| (slot(n, *f), d)));
                        out.push((slot(n, LINK), d * self.link(op, i)));
                    }
                }
            }
        }
        for (n, d) in self.names.iter().zip(words) {
            if d.abs() >= 1e-4 {
                out.extend(self.scene.words.iter().map(|w| (slot(*n, *w), d)));
            }
        }
        out
    }
}

fn shares(logs: &[f32]) -> Vec<f32> {
    let max = logs.iter().copied().fold(f32::MIN, f32::max);
    let e: Vec<f32> = logs.iter().map(|l| (l - max).exp()).collect();
    let sum: f32 = e.iter().sum();
    e.into_iter().map(|x| x / sum).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const TABLE: &str = "Year\tCity\tPoints\n1990\tParis\t3\n1994\tRome\t7\n1998\tParis\t5\n2002\tOslo\t9";

    /// たどり直して出した確からしさは、探索が付けた費用と合う（部品があっても）。
    #[test]
    fn 探索と学習で確からしさが一致する() {
        let table = Table::parse(TABLE).unwrap();
        let rarity = Rarity::new(["how many times was paris listed?"; 5]);
        let target = [Value::text("2")];
        let mut model = Model::default();
        model.weights.iter_mut().enumerate().for_each(|(i, w)| *w += ((i * 7919) % 13) as f32 * 0.02 - 0.12);
        model.parts = vec![vec![Op::Of as Tok, Op::Count as Tok]];
        let scene = Scene::new("how many times was paris listed?", &target, &table, &rarity);
        let mut g = Guide::new(&model, &scene);
        let t = g.search(Limit { budget: 5000, margin: 8.0 }, true);
        let found = t.programs(5);
        assert!(!found.is_empty());
        for (cost, p) in &found[..1] {
            let r = g.replay(p).unwrap();
            assert!((f64::from(-r.log / LN2) - f64::from(*cost) / 256.0).abs() < 0.1, "{p:?}");
        }
    }

    #[test]
    fn 長い部品から当てはめる() {
        let act = |op| Act { op, hole: 0 };
        let p = [act(Op::ALL[0]), act(Op::ALL[1]), act(Op::ALL[2])];
        let parts = vec![vec![0, 1], vec![0, 1, 2]];
        assert_eq!(segment(&p, &parts), [(BASE as u16 + 1, 3)]);
        assert_eq!(segment(&p, &parts[..1]), [(BASE as u16, 2), (2, 1)]);
    }
}
