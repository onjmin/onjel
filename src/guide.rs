//! 経験に導かれる探索。質問の語・直前の素子・列の名前などの特徴から、次の一歩のありそうさを決める。
//!
//! 一歩は「止まるか」「どの素子か」「穴に何を入れるか」の3つの選択に分ける。どれも特徴の重みの
//! 和で決まり、重みは [`crate::learn`] が経験から作る。経験がないときは、結び付け役の費用だけが効く。
//!
//! 部品（名前の付いた素子の並び）は、選ぶと残りの素子が決まる。穴は1つずつ埋める。
//!
//! 領域のこと（どんな素子や列があるか）は、[`crate::domain`] の約束を通してだけ見る。

use crate::domain::{Act, Domain, Hole, Op};
use crate::search::Tok;
use crate::words::{Rarity, is_year, same, words};
use std::cmp::Reverse;
use std::collections::{BTreeSet, BinaryHeap, HashMap};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::Arc;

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

impl Model {
    /// 経験なし
    pub fn blank<O: Op>() -> Model {
        let mut m = Model { weights: vec![0.0; WEIGHTS], parts: vec![] };
        for op in 0..O::ALL.len() as u64 {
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

/// 手がかり。`kind` は種類、`a` と `b` は中身。
pub fn feature(kind: u64, a: u64, b: u64) -> u64 {
    mix(mix(kind, a), b)
}

/// 選択肢と特徴の組の、重みの置き場所
fn slot(choice: u64, feature: u64) -> u32 {
    (mix(choice, feature) % WEIGHTS as u64) as u32
}

pub fn word(w: &str) -> u64 {
    let mut h = DefaultHasher::new();
    w.hash(&mut h);
    h.finish()
}

/// 列の名前が、質問に現れるところ
pub struct Named {
    /// 名前の語が、すべて現れたか
    pub full: bool,
    pub first: usize,
    pub last: usize,
    /// 質問の中の位置
    pub at: u64,
}

/// 質問1つについて、探索の前に用意しておくもの。手がかりは、どれもここから出る。
/// 比べる相手の網にも同じ手がかりを渡すので、中身は外から読める。
pub struct Scene<'a, D: Domain> {
    pub domain: D,
    /// 正解。学ぶときだけ渡す。
    target: Option<&'a D::Answer>,
    /// 質問の語と、隣り合う2語
    pub words: Vec<u64>,
    /// 質問の語を、並びのまま。経験の少ない語は区別しない。
    pub near: Vec<u64>,
    /// 名前が質問に現れる列だけを、番号の順に
    named: Vec<(u16, Named)>,
    /// 値・数の候補の、前もって決まる特徴
    pub values: Vec<Vec<u64>>,
    pub literals: Vec<Vec<u64>>,
    /// 値・数が占める、質問の中の位置
    pub value_at: Vec<u64>,
    pub literal_at: Vec<u64>,
    /// 値か数として読める、質問の中の位置
    pub linkable: u64,
    pub tokens: Vec<String>,
}

fn span(at: usize, n: usize) -> u64 {
    (at..(at + n).min(64)).fold(0, |m, i| m | 1 << i)
}

fn bucket(n: usize) -> u64 {
    [1, 2, 3, 5, 10].iter().filter(|b| n >= **b).count() as u64
}

/// 前後の語。「most points」の most など。
pub fn around(near: &[u64], from: usize, n: usize) -> [u64; 3] {
    let before = if from == 0 { 4 } else { near[from - 1] };
    let after = near.get(from + n).copied().unwrap_or(3);
    [feature(30, before, 0), feature(31, after, 0), feature(32, (from.min(8) / 2) as u64, 0)]
}

impl<'a, D: Domain> Scene<'a, D> {
    pub fn new(question: &str, domain: D, target: Option<&'a D::Answer>, rarity: &Rarity) -> Scene<'a, D> {
        let q = words(question);
        let known = |w: &String| rarity.count(w) >= KNOWN;
        let near: Vec<u64> = q.iter().map(|w| if known(w) { word(w) } else { 2 }).collect();
        let given: Vec<_> = (0..domain.values()).map(|i| domain.value(i)).collect();
        let mut ws: Vec<u64> = q.iter().filter(|w| known(w)).map(|w| word(w)).collect();
        ws.extend(
            (0..q.len().saturating_sub(1))
                .filter(|i| known(&q[*i]) && known(&q[i + 1]))
                .map(|i| mix(near[i], near[i + 1])),
        );
        ws.push(feature(20, domain.literals().len().min(2) as u64, 0));
        let whole: BTreeSet<usize> = given.iter().filter(|v| v.whole).map(|v| v.at).collect();
        ws.push(feature(21, whole.len().min(3) as u64, 0));
        ws.sort_unstable();
        ws.dedup();
        let name = |i: usize| {
            let words = domain.column(i).words;
            let (mut found, mut first, mut last, mut at) = (0, usize::MAX, 0, 0);
            for w in words {
                let mut any = false;
                for (j, _) in q.iter().enumerate().filter(|(_, q)| same(q, w)) {
                    any = true;
                    first = first.min(j);
                    last = last.max(j);
                    at |= span(j, 1);
                }
                found += usize::from(any);
            }
            (found > 0).then_some((i as u16, Named { full: found == words.len(), first, last, at }))
        };
        let named: Vec<(u16, Named)> = (0..domain.columns()).filter_map(name).collect();
        let head = |column: usize| named.iter().any(|n| n.0 as usize == column && n.1.at != 0);
        let values = given
            .iter()
            .map(|v| {
                let bits: f64 = v.phrase.iter().map(|w| rarity.bits(w)).sum();
                let column = domain.column(v.column);
                let mut f = vec![
                    feature(50, u64::from(v.whole), 0),
                    feature(51, bucket(v.count), u64::from(v.all)),
                    feature(52, (bits / 3.0).min(6.0) as u64, u64::from(v.whole)),
                    feature(53, v.phrase.len().min(4) as u64, 0),
                    feature(54, column.sort, u64::from(v.whole)),
                    feature(55, u64::from(head(v.column)), 0),
                    feature(56, column.place.min(3) as u64, 0),
                ];
                f.extend(around(&near, v.at, v.phrase.len()));
                if v.phrase.len() == 1 && known(&v.phrase[0]) {
                    f.push(feature(57, word(&v.phrase[0]), 0));
                }
                f
            })
            .collect();
        let literals = domain
            .literals()
            .iter()
            .map(|l| {
                let kind = u64::from(l.date) * 2 + u64::from(l.low != l.high);
                let spelled = u64::from(!l.text.starts_with(|c: char| c.is_ascii_digit()));
                let mut f = vec![feature(60, kind, spelled), feature(61, u64::from(is_year(l.low)), 0)];
                f.extend(around(&near, l.at, 1));
                if known(&l.text) {
                    f.push(feature(62, word(&l.text), 0));
                }
                f
            })
            .collect();
        let value_at: Vec<u64> = given.iter().map(|v| span(v.at, v.phrase.len())).collect();
        let literal_at: Vec<u64> = domain.literals().iter().map(|l| span(l.at, 1)).collect();
        // よくある語だけの一致は、値として読めるとはみなさない
        let strong = |w: &String| rarity.bits(w) >= 5.0;
        let linkable =
            given.iter().zip(&value_at).filter(|(v, _)| v.phrase.iter().any(strong)).fold(0, |m, (_, s)| m | s)
                | literal_at.iter().fold(0, |m, s| m | s);
        drop(given);
        Scene { domain, target, words: ws, near, named, values, literals, value_at, literal_at, linkable, tokens: q }
    }

    pub fn named(&self, column: usize) -> Option<&Named> {
        let i = self.named.binary_search_by_key(&(column as u16), |n| n.0).ok()?;
        Some(&self.named[i].1)
    }

    /// 列の、前もって決まる特徴
    pub fn column(&self, i: usize) -> Vec<u64> {
        let c = self.domain.column(i);
        let named = self.named(i);
        let part = named.map_or(0, |n| 1 + u64::from(n.full));
        let tags: Vec<u64> = c.tags.iter().map(|w| word(w)).collect();
        let mut f = vec![feature(40, c.sort, 0), feature(41, part, 0), feature(42, c.place.min(3) as u64, 0)];
        f.extend(tags.iter().map(|t| feature(43, *t, 0)));
        f.extend(self.words.iter().map(|w| feature(44, *w, c.sort)));
        f.extend(self.words.iter().flat_map(|w| tags.iter().map(|t| feature(45, *w, *t))));
        if let Some(n) = named {
            f.extend(around(&self.near, n.first, 1).iter().map(|a| mix(*a, 1)));
            f.extend(around(&self.near, n.last, 1).iter().map(|a| mix(*a, 2)));
        }
        f
    }

    /// 正解に着いたか。正解を伏せた問題では、いつも false。
    pub fn hits(&self, state: &D::State) -> bool {
        self.target.is_some_and(|t| self.domain.hits(state, t))
    }

    /// 素子の穴に入れるものが、質問にあるか
    pub fn fillable(&self, op: D::Op) -> bool {
        match op.hole() {
            Hole::Value => !self.values.is_empty(),
            Hole::Literal => !self.literals.is_empty(),
            _ => true,
        }
    }

    /// 穴に入る候補の、文脈による特徴。直前の列と、使い終えた位置による。
    pub fn more(&self, op: D::Op, column: u16, used: u64, i: u16) -> [u64; 2] {
        match op.hole() {
            Hole::Column => [feature(70, u64::from(column == i), 0), 0],
            Hole::Value => {
                let own = self.domain.value(i as usize).column;
                let again = u64::from(self.value_at[i as usize] & used != 0);
                [feature(71, again, 0), feature(72, u64::from(column == own as u16), again)]
            }
            _ => [feature(73, u64::from(self.literal_at[i as usize] & used != 0), 0), 0],
        }
    }

    /// 止まるかどうかに効く特徴。答えになれない状態なら None。
    pub fn stop(&self, state: &D::State, c: &Context) -> Option<Vec<u64>> {
        let end = self.domain.outcome(state)?;
        let shape = feature(80, end.class, end.size.min(3) as u64);
        let left = self.linkable & !c.used;
        let uncovered = if self.linkable == 0 { 4 } else { left.count_ones() * 3 / self.linkable.count_ones() } as u64;
        // 質問に書いてある値をそのまま答えていないか
        let echo = end.first.is_some_and(|w| !w.is_empty() && self.tokens.windows(w.len()).any(|q| q == w));
        let mut f = vec![
            feature(81, 0, 0),
            feature(82, c.last as u64, 0),
            shape,
            feature(83, shape, c.last as u64),
            feature(84, uncovered, 0),
            feature(85, left.count_ones().min(4) as u64, 0),
            feature(86, c.steps.min(8) as u64, 0),
            feature(87, u64::from(echo), end.size.min(2) as u64),
            feature(88, c.values as u64, c.last as u64),
        ];
        for w in &self.words {
            f.push(feature(90, *w, shape));
            f.push(feature(91, *w, c.last as u64));
            if echo {
                f.push(feature(92, *w, 0));
            }
        }
        Some(f)
    }

    /// 素子を1つ実行した後の文脈
    pub fn after(&self, c: &Context, act: Act<D::Op>, state: &D::State) -> Context {
        let i = act.hole as usize;
        let (column, at, value) = match act.op.hole() {
            Hole::None => (c.column, 0, 0),
            Hole::Column => (act.hole, self.named(i).map_or(0, |n| n.at), 0),
            Hole::Value => (self.domain.value(i).column as u16, self.value_at[i], 1),
            Hole::Literal => (c.column, self.literal_at[i], 0),
        };
        Context {
            last: act.op.number(),
            kind: D::kind(state),
            values: (c.values + value).min(3),
            column,
            used: c.used | at,
            steps: c.steps + 1,
        }
    }
}

/// 探索の途中で、次の選択に効く文脈
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Context {
    /// 直前の素子
    pub last: u8,
    pub kind: u8,
    /// 使った値の数
    pub values: u8,
    /// 直前に使った列
    pub column: u16,
    /// 使い終えた、質問の中の位置
    pub used: u64,
    pub steps: u8,
}

/// 何もしていないとき
pub const EMPTY: Context = Context { last: START, kind: 0, values: 0, column: NOWHERE, used: 0, steps: 0 };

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
    /// 穴を持つ素子、直前の列、使った位置、候補の絞り方
    Fill(u8, u16, u64, u32),
}

/// 1つの質問についての選択の確率。同じ文脈の計算は使い回す。
pub struct Guide<'a, D: Domain> {
    model: &'a Model,
    scene: &'a Scene<'a, D>,
    choices: Vec<Choice>,
    keys: Vec<Key>,
    at: HashMap<Key, u32>,
    /// 素子と部品ごとの、質問の語による重み
    by_word: Vec<f32>,
    names: Vec<u64>,
    /// 列の特徴。使う列の分だけ作る。
    columns: Vec<Vec<u64>>,
    /// 素子と列ごとの、`columns` の重みの和。まだなら NaN。
    sums: Vec<Vec<f32>>,
    /// 領域が絞った候補の並びと、その番号。0番は「絞らない」。
    sets: Vec<Arc<[u16]>>,
    set_at: HashMap<Arc<[u16]>, u32>,
}

const LN2: f32 = std::f32::consts::LN_2;

/// 確率（自然対数）を、費用（1ビットを256とする整数）にする
pub fn bits(log: f32) -> u32 {
    (-log / LN2 * 256.0).round().clamp(0.0, 1e8) as u32
}

/// 素子を選ぶときの、文脈の特徴
pub fn token_context(last: u8, kind: u8, values: u8) -> [u64; 4] {
    let (l, k, v) = (last as u64, kind as u64, values as u64);
    [feature(1, 0, 0), feature(2, l, 0), feature(3, k, v), feature(4, l, k)]
}

impl<'a, D: Domain> Guide<'a, D> {
    /// 素子の数。部品の番号は、この次から始まる。
    const BASE: usize = D::Op::ALL.len();

    pub fn new(model: &'a Model, scene: &'a Scene<'a, D>) -> Guide<'a, D> {
        // 部品の重みは番号ではなく中身に結び付くので、部品を作り直しても引き継がれる
        let part = |p: &Vec<Tok>| p.iter().fold(feature(11, 0, 0), |h, t| mix(h, *t as u64 + 1));
        let ops = (0..Self::BASE as u64).map(|o| feature(10, o, 0));
        let names: Vec<u64> = ops.chain(model.parts.iter().map(part)).collect();
        let by_word =
            names.iter().map(|n| scene.words.iter().map(|w| model.weights[slot(*n, *w) as usize]).sum()).collect();
        Guide {
            model,
            scene,
            choices: vec![],
            keys: vec![],
            at: HashMap::new(),
            by_word,
            names,
            columns: vec![vec![]; scene.domain.columns()],
            sums: vec![vec![]; Self::BASE],
            sets: vec![[].into()],
            set_at: HashMap::new(),
        }
    }

    fn weight(&self, choice: u64, feature: u64) -> f32 {
        self.model.weights[slot(choice, feature) as usize]
    }

    fn first(&self, token: usize) -> D::Op {
        D::Op::ALL[token.checked_sub(Self::BASE).map_or(token, |p| self.model.parts[p][0] as usize)]
    }

    /// 部品の中の素子
    fn inside(&self, part: u16, at: u8) -> D::Op {
        D::Op::ALL[self.model.parts[part as usize][at as usize] as usize]
    }

    fn choice(&mut self, key: Key) -> u32 {
        if let Some(i) = self.at.get(&key) {
            return *i;
        }
        let c = match key {
            Key::Token(last, kind, values) => {
                let fits = |t: &usize| D::accepts(self.first(*t), kind) && self.scene.fillable(self.first(*t));
                let ids: Vec<u16> = (0..self.names.len()).filter(fits).map(|t| t as u16).collect();
                let context = token_context(last, kind, values);
                let score = |t: &u16| {
                    let n = self.names[*t as usize];
                    self.by_word[*t as usize] + context.iter().map(|f| self.weight(n, *f)).sum::<f32>()
                };
                let score = ids.iter().map(score).collect();
                Choice::new(ids, score)
            }
            Key::Fill(op, _, _, set) => {
                let count = match D::Op::ALL[op as usize].hole() {
                    Hole::Column => self.scene.domain.columns(),
                    Hole::Value => self.scene.values.len(),
                    _ => self.scene.literals.len(),
                };
                let ids = if set == 0 { (0..count as u16).collect() } else { self.sets[set as usize].to_vec() };
                let link = self.weight(feature(9, op as u64, 0), LINK);
                let mut score = Vec::with_capacity(ids.len());
                for i in &ids {
                    let own = self.own(op, *i);
                    let more =
                        self.more(key, *i).into_iter().fold(own, |s, f| s + self.weight(feature(9, op as u64, 0), f));
                    score.push(more + link * self.link(op, *i));
                }
                Choice::new(ids, score)
            }
        };
        self.choices.push(c);
        self.keys.push(key);
        self.at.insert(key, self.choices.len() as u32 - 1);
        self.choices.len() as u32 - 1
    }

    /// 結び付け役の費用（自然対数の確率）
    fn link(&self, op: u8, i: u16) -> f32 {
        match D::Op::ALL[op as usize].hole() {
            Hole::Column => -self.scene.domain.column(i as usize).cost as f32 * LN2,
            Hole::Value => -self.scene.domain.value(i as usize).cost as f32 * LN2,
            _ => 0.0,
        }
    }

    /// 穴に入る候補の、前もって決まる特徴
    fn features(&mut self, op: u8, i: u16) -> &[u64] {
        let i = i as usize;
        match D::Op::ALL[op as usize].hole() {
            Hole::Column => {
                if self.columns[i].is_empty() {
                    self.columns[i] = self.scene.column(i);
                }
                &self.columns[i]
            }
            Hole::Value => &self.scene.values[i],
            _ => &self.scene.literals[i],
        }
    }

    /// 前もって決まる特徴の、重みの和
    fn own(&mut self, op: u8, i: u16) -> f32 {
        if let Some(s) = self.sums[op as usize].get(i as usize).filter(|s| !s.is_nan()) {
            return *s;
        }
        let weights = &self.model.weights;
        let n = feature(9, op as u64, 0);
        let sum = self.features(op, i).iter().map(|f| weights[slot(n, *f) as usize]).sum::<f32>();
        if D::Op::ALL[op as usize].hole() == Hole::Column {
            self.sums[op as usize].resize(self.columns.len(), f32::NAN);
            self.sums[op as usize][i as usize] = sum;
        }
        sum
    }

    fn more(&self, key: Key, i: u16) -> [u64; 2] {
        let Key::Fill(op, column, used, _) = key else { unreachable!() };
        self.scene.more(D::Op::ALL[op as usize], column, used, i)
    }

    fn fill_key(&mut self, op: D::Op, c: &Context, state: &D::State) -> Key {
        let set = self.scene.domain.fits(op, state).map_or(0, |ids| {
            *self.set_at.entry(ids).or_insert_with_key(|ids| {
                self.sets.push(ids.clone());
                self.sets.len() as u32 - 1
            })
        });
        let used = if op.hole() == Hole::Column { 0 } else { c.used };
        Key::Fill(op.number(), c.column, used, set)
    }

    fn stop_score(&self, f: &[u64]) -> f32 {
        f.iter().map(|f| self.weight(8, *f)).sum()
    }
}

pub fn log_sigmoid(x: f32) -> f32 {
    -(1.0 + (-x).exp()).ln()
}

/// 部品を選んだ後の、残りの素子（部品の番号と位置）
type Plan = Option<(u16, u8)>;

pub struct Node<D: Domain> {
    pub state: D::State,
    pub context: Context,
    pub cost: u32,
    pub plan: Plan,
}

/// 節に着く道。(前の節, 素子, 着くまでの費用)
type Way<O> = (u32, Act<O>, u32);

/// 手順
type Program<D> = Vec<Act<<D as Domain>::Op>>;

/// 探索の記録
pub struct Trace<D: Domain> {
    pub nodes: Vec<Node<D>>,
    /// 節ごとの、着く道。見つけた順。
    pub ways: Vec<Vec<Way<D::Op>>>,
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

impl<D: Domain> Guide<'_, D> {
    /// `learning` なら正解を集め、そうでなければ正解を見ずに、ありそうな答えを集める。
    pub fn search(&mut self, limit: Limit, learning: bool) -> Trace<D> {
        let margin = (limit.margin * 256.0) as u32;
        let mut t = Trace::default();
        let mut seen: HashMap<u64, u32> = HashMap::new();
        let mut queue: Queue = BinaryHeap::new();
        self.push(&mut t, &mut queue, D::State::default(), EMPTY, 0, None, learning);
        t.ways.push(vec![]);
        let mut end = u32::MAX;
        while let Some(Reverse((cost, id, stage, token, choice, rank, base))) = queue.pop() {
            if cost > end || t.work >= limit.budget {
                break;
            }
            if stage == 0 {
                t.stops.push((cost, id));
                if !learning || self.scene.hits(&t.nodes[id as usize].state) {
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
                (_, Some((p, at))) => (token, self.inside(p, at)),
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

    fn fill_queue(&mut self, queue: &mut Queue, node: &Node<D>, id: u32, op: D::Op, token: u16, base: u32) {
        let key = self.fill_key(op, &node.context, &node.state);
        let i = self.choice(key);
        let c = &self.choices[i as usize];
        if let Some(first) = c.order.first() {
            queue.push(Reverse((base + bits(c.log[*first as usize]), id, 2, token, i, 0, base)));
        }
    }

    /// 素子を1つ実行し、着いた状態を加える。部品の途中で穴のない素子が続く間は、続けて実行する。
    #[allow(clippy::too_many_arguments)]
    fn advance(
        &mut self,
        t: &mut Trace<D>,
        queue: &mut Queue,
        seen: &mut HashMap<u64, u32>,
        id: u32,
        act: Act<D::Op>,
        token: u16,
        cost: u32,
        learning: bool,
    ) {
        let (mut id, mut act) = (id, act);
        loop {
            t.work += 1;
            let node = &t.nodes[id as usize];
            let Some(state) = self.scene.domain.step(&node.state, act) else { return };
            let context = self.scene.after(&node.context, act, &state);
            let (part, at) = node.plan.unwrap_or((token.wrapping_sub(Self::BASE as u16), 0));
            let part_len = if (token as usize) < Self::BASE { 0 } else { self.model.parts[part as usize].len() };
            let plan = (at as usize + 1 < part_len).then_some((part, at + 1));
            let mut h = DefaultHasher::new();
            D::mark(&state, &mut h);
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
            let op = self.inside(p, at);
            if !D::accepts(op, t.nodes[new as usize].context.kind) || !self.scene.fillable(op) {
                return;
            }
            if op.hole() != Hole::None {
                self.fill_queue(queue, &t.nodes[new as usize], new, op, token, cost);
                return;
            }
            (id, act) = (new, Act { op, hole: 0 });
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn push(
        &mut self,
        t: &mut Trace<D>,
        queue: &mut Queue,
        state: D::State,
        context: Context,
        cost: u32,
        plan: Plan,
        learning: bool,
    ) {
        let id = t.nodes.len() as u32;
        let mut onward = cost;
        if plan.is_none() {
            if let Some(f) = self.scene.stop(&state, &context) {
                let s = self.stop_score(&f);
                let stop = cost + bits(log_sigmoid(s));
                onward += bits(log_sigmoid(-s));
                queue.push(Reverse((stop, id, 0, 0, 0, 0, 0)));
                if learning && self.scene.hits(&state) {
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
pub struct Candidate<D: Domain> {
    /// 元のままの文字
    pub shown: Vec<String>,
    /// 見つかった候補の確からしさの合計に占める割合
    pub share: f64,
    /// この答えになる手順のうち、最もありそうなもの
    pub program: Program<D>,
}

impl<D: Domain> Default for Trace<D> {
    fn default() -> Trace<D> {
        Trace { nodes: vec![], ways: vec![], stops: vec![], hits: vec![], work: 0 }
    }
}

impl<D: Domain> Trace<D> {
    /// 答えごとに、同じ答えになる節の確からしさを足し、最も高いものを返す。
    pub fn best(&self, domain: &D) -> Option<D::Answer> {
        Some(D::read(&self.shown(domain)?))
    }

    /// [`Trace::best`] の、元のままの文字
    pub fn shown(&self, domain: &D) -> Option<Vec<String>> {
        self.sums(domain).into_iter().max_by(|a, b| a.1.0.total_cmp(&b.1.0).then_with(|| b.0.cmp(&a.0))).map(|b| b.0)
    }

    /// 答えごとの、確からしさの合計と、その答えになる節
    fn sums(&self, domain: &D) -> HashMap<Vec<String>, (f64, Ends)> {
        let mut sums: HashMap<Vec<String>, (f64, Ends)> = HashMap::new();
        for (cost, id) in &self.stops {
            let Some(shown) = domain.shown(&self.nodes[*id as usize].state) else { continue };
            let e = sums.entry(shown).or_default();
            e.0 += (-(*cost as f64) / 256.0).exp2();
            e.1.push((self.work, *cost, *id));
        }
        sums
    }

    /// 見つかった答えの候補を、選ばれやすい順に並べる。先頭が [`Trace::shown`]。
    pub fn candidates(&self, domain: &D) -> Vec<Candidate<D>> {
        let mut all: Vec<_> = self.sums(domain).into_iter().collect();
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
    pub fn listed(&self, domain: &D, limit: usize) -> Vec<(u32, Program<D>, Vec<String>)> {
        let one = |s: &(u32, u32)| {
            let shown = domain.shown(&self.nodes[s.1 as usize].state)?;
            Some((s.0, self.paths(vec![(self.work, s.0, s.1)], 1).pop()?.1, shown))
        };
        self.stops.iter().filter_map(one).take(limit).collect()
    }

    /// 答えになる手順を、安い順に `limit` 個まで。[`Trace::listed`] と違い、同じ状態に着く別の手順も、それぞれ挙げる。
    pub fn spelled(&self, domain: &D, limit: usize) -> Vec<(u32, Program<D>)> {
        let ends = self.stops.iter().filter(|s| domain.shown(&self.nodes[s.1 as usize].state).is_some());
        self.paths(ends.map(|s| (self.work, s.0, s.1)).collect(), limit)
    }

    /// 答えとして選んだものを出す、最もありそうな手順
    pub fn chosen(&self, domain: &D) -> Option<Program<D>> {
        let best = self.best(domain)?;
        let same = |id: u32| domain.hits(&self.nodes[id as usize].state, &best);
        let ends = self.stops.iter().filter(|s| same(s.1)).map(|s| (self.work, s.0, s.1)).collect();
        self.paths(ends, 1).pop().map(|p| p.1)
    }

    /// 正解に着く手順を、安い順に `limit` 個まで挙げる。
    ///
    /// 節へ着く道は費用の順に記録してあるので、正解の節からさかのぼり、次に安い道だけを順に積む。
    pub fn programs(&self, limit: usize) -> Vec<(u32, Program<D>)> {
        self.paths(self.hits.clone(), limit)
    }

    fn paths(&self, ends: Ends, limit: usize) -> Vec<(u32, Program<D>)> {
        let mut paths: Vec<(u32, u32, Program<D>)> = Vec::new();
        let mut queue = BinaryHeap::new();
        let mut out: Vec<(u32, Program<D>)> = Vec::new();
        for (_, stop, node) in &ends {
            queue.push(Reverse((*stop, paths.len(), 0usize)));
            paths.push((stop - self.nodes[*node as usize].cost, *node, vec![]));
        }
        let mut turns = 0;
        while let Some(Reverse((total, i, rank))) = queue.pop() {
            turns += 1;
            let (tail, node, ref acts) = paths[i];
            if node == 0 {
                let acts: Program<D> = acts.iter().rev().copied().collect();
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
pub fn segment<O: Op>(prog: &[Act<O>], parts: &[Vec<Tok>]) -> Vec<(u16, usize)> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < prog.len() {
        let fits = |p: &&(usize, &Vec<Tok>)| {
            prog.len() >= i + p.1.len() && p.1.iter().zip(&prog[i..]).all(|(t, a)| *t == a.op.number() as Tok)
        };
        let best = parts.iter().enumerate().collect::<Vec<_>>();
        let best = best.iter().filter(fits).max_by_key(|p| p.1.len());
        let (token, len) = best.map_or((prog[i].op.number() as u16, 1), |(n, p)| ((O::ALL.len() + n) as u16, p.len()));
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

impl<D: Domain> Guide<'_, D> {
    fn replay(&mut self, prog: &[Act<D::Op>]) -> Option<Replay> {
        let mut r = Replay { log: 0.0, picks: vec![], stops: vec![] };
        let (mut state, mut c) = (D::State::default(), EMPTY);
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
            if let Some(f) = self.scene.stop(&state, &c) {
                let s = self.stop_score(&f);
                r.log += log_sigmoid(-s);
                r.stops.push((f, log_sigmoid(s).exp(), false));
            }
            pick(self, &mut r, Key::Token(c.last, c.kind, c.values), token)?;
            for act in &prog[i..i + len] {
                if act.op.hole() != Hole::None {
                    let key = self.fill_key(act.op, &c, &state);
                    pick(self, &mut r, key, act.hole)?;
                }
                state = self.scene.domain.step(&state, *act)?;
                c = self.scene.after(&c, *act, &state);
            }
            i += len;
        }
        let f = self.scene.stop(&state, &c)?;
        let s = self.stop_score(&f);
        r.log += log_sigmoid(s);
        r.stops.push((f, log_sigmoid(s).exp(), true));
        Some(r)
    }

    /// 手順ごとの確からしさの配分（和は1）
    pub fn shares(&mut self, progs: &[Program<D>]) -> Vec<f32> {
        let logs: Vec<f32> = progs.iter().map(|p| self.replay(p).map_or(f32::MIN, |r| r.log)).collect();
        shares(&logs)
    }

    /// 正解に着く手順の確からしさの和を上げる向き。(重みの場所, 傾き) の並び。
    pub fn slope(&mut self, progs: &[Program<D>]) -> Vec<(u32, f32)> {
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
        let (choices, keys) = (std::mem::take(&mut self.choices), std::mem::take(&mut self.keys));
        for (c, key) in choices.iter().zip(keys) {
            if c.seen == 0.0 {
                continue;
            }
            for (i, id) in c.ids.iter().enumerate() {
                let d = c.chosen[i] - c.seen * c.log[i].exp();
                if d.abs() < 1e-4 {
                    continue;
                }
                match key {
                    Key::Token(last, kind, values) => {
                        words[*id as usize] += d;
                        let n = self.names[*id as usize];
                        out.extend(token_context(last, kind, values).map(|f| (slot(n, f), d)));
                    }
                    Key::Fill(op, ..) => {
                        let n = feature(9, op as u64, 0);
                        out.extend(self.features(op, *id).iter().map(|f| (slot(n, *f), d)));
                        out.extend(self.more(key, *id).map(|f| (slot(n, f), d)));
                        out.push((slot(n, LINK), d * self.link(op, *id)));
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
    use crate::table::lang::Op;
    use crate::table::sheet::Sheet;
    use crate::table::{Table, score::Value};

    const TABLE: &str = "Year\tCity\tPoints\n1990\tParis\t3\n1994\tRome\t7\n1998\tParis\t5\n2002\tOslo\t9";

    /// たどり直して出した確からしさは、探索が付けた費用と合う（部品があっても）。
    #[test]
    fn 探索と学習で確からしさが一致する() {
        let table = Table::parse(TABLE).unwrap();
        let text = "how many times was paris listed?";
        let rarity = Rarity::new([text; 5]);
        let target = vec![Value::text("2")];
        let mut model = Model::blank::<Op>();
        model.weights.iter_mut().enumerate().for_each(|(i, w)| *w += ((i * 7919) % 13) as f32 * 0.02 - 0.12);
        model.parts = vec![vec![Op::Of as Tok, Op::Count as Tok]];
        let scene = Scene::new(text, Sheet::new(text, &table, &rarity), Some(&target), &rarity);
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
        let base = Op::ALL.len() as u16;
        assert_eq!(segment(&p, &parts), [(base + 1, 3)]);
        assert_eq!(segment(&p, &parts[..1]), [(base, 2), (2, 1)]);
    }
}
