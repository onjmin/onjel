//! 比べる相手（一から学ぶ小さな網）に、onjel と同じ探し方をさせる（research/22.5）。onjel の部品ではない。
//!
//! 網は別のプログラム（research/prototypes/m4_rival.py）で、標準入出力でつなぐ。ここが受け持つのは、素子の実行、
//! 候補の列挙、安い順の探索、答え合わせ。確からしさは、節ごとに網に聞く。手がかりは [`Scene`] のものを渡す。
//!
//! 探す順の決まりは [`Guide::search`] と同じ（部品は使わない）。網への質問をまとめて送れるよう、次に要りそうなものを
//! 先回りして聞くが、先回りは順を変えない。

use crate::domain::{Act, Domain, Hole, Op};
use crate::guide::{
    Context, EMPTY, Guide, Limit, Model, Node, Scene, Trace, bits, feature, log_sigmoid, token_context, word,
};
use crate::learn::{Config, Problem, Version};
use crate::words::{Rarity, is_year};
use crate::{kb, table};
use rayon::prelude::*;
use serde_json::{Value as Json, json};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::hash::{DefaultHasher, Hasher};
use std::io::{BufRead, Read, Write};
use std::sync::mpsc::{Receiver, sync_channel};

/// 同じ列を使う質問を見分ける番号
pub trait Shelf: Problem {
    fn shelf(&self) -> usize;
}

impl Shelf for table::sheet::Task<'_> {
    fn shelf(&self) -> usize {
        self.table as *const _ as usize
    }
}

impl Shelf for kb::view::Task<'_> {
    fn shelf(&self) -> usize {
        self.base as *const _ as usize
    }
}

/// 名前の付いた数の並びをまとめて送る。1行目に名前・型・個数、続けて中身。
#[derive(Default)]
struct Parcel {
    head: Vec<Json>,
    body: Vec<u8>,
}

impl Parcel {
    fn ints(&mut self, name: &str, all: &[i32]) {
        self.head.push(json!([name, "<i4", all.len()]));
        self.body.extend(all.iter().flat_map(|x| x.to_le_bytes()));
    }

    fn floats(&mut self, name: &str, all: &[f32]) {
        self.head.push(json!([name, "<f4", all.len()]));
        self.body.extend(all.iter().flat_map(|x| x.to_le_bytes()));
    }

    fn longs(&mut self, name: &str, all: &[u64]) {
        self.head.push(json!([name, "<i8", all.len()]));
        self.body.extend(all.iter().flat_map(|x| x.to_le_bytes()));
    }

    fn send(&self, out: &mut impl Write, more: Json) -> Result<(), String> {
        let line = json!({ "arrays": self.head, "more": more }).to_string();
        let sent = out.write_all(line.as_bytes()).and_then(|_| out.write_all(b"\n"));
        sent.and_then(|_| out.write_all(&self.body)).and_then(|_| out.flush()).map_err(|e| e.to_string())
    }
}

/// 語の種類：年、短い数、長い数、小数、英字、ほかの文字、その他
fn shape(w: &str) -> i32 {
    let digits = w.chars().all(|c| c.is_ascii_digit());
    match w.parse::<f64>() {
        Ok(n) if digits && w.len() == 4 && is_year(n) => 1,
        Ok(_) if digits => 2 + i32::from(w.len() > 2),
        Ok(_) if w.contains('.') => 4,
        _ if w.chars().all(char::is_alphabetic) => 5 + i32::from(!w.is_ascii()),
        _ => 7,
    }
}

/// 質問ごとに変わらないもの。手がかりのうち、質問の語と列の語の組（44・45番）は、語と列の語を別々に送る。
fn describe<P: Shelf>(tasks: &[&P], scenes: &[Scene<P::Domain>], rarity: &Rarity) -> Parcel {
    let mut p = Parcel::default();
    let mut shelves: HashMap<usize, (i32, i32)> = HashMap::new();
    let (mut sorts, mut places, mut tags, mut tag_ends) = (vec![], vec![], vec![], vec![]);
    let mut spots = vec![];
    for (t, s) in tasks.iter().zip(scenes) {
        spots.push(*shelves.entry(t.shelf()).or_insert_with(|| {
            let from = sorts.len() as i32;
            for i in 0..s.domain.columns() {
                let c = s.domain.column(i);
                sorts.push(c.sort as i32);
                places.push(c.place.min(3) as i32);
                tags.extend(c.tags.iter().map(|w| word(w)));
                tag_ends.push(tags.len() as i32);
            }
            (from, s.domain.columns() as i32)
        }));
    }
    let every = <P::Domain as Domain>::Op::ALL;
    let accepts = |kind: u8| every.iter().map(move |o| i32::from(P::Domain::accepts(*o, kind)));
    p.ints("accepts", &(0..KINDS).flat_map(accepts).collect::<Vec<_>>());
    p.ints("col_sort", &sorts);
    p.ints("col_place", &places);
    p.longs("col_tags", &tags);
    p.ints("col_tag_ends", &tag_ends);
    p.ints("q_pool", &spots.iter().map(|s| s.0).collect::<Vec<_>>());
    p.ints("q_cols", &spots.iter().map(|s| s.1).collect::<Vec<_>>());

    let (mut words, mut ends) = (vec![], vec![]);
    let (mut tokens, mut known, mut shapes, mut rare, mut token_ends) = (vec![], vec![], vec![], vec![], vec![]);
    let (mut own, mut at, mut cost, mut cues, mut cue_ends, mut value_ends) =
        (vec![], vec![], vec![], vec![], vec![], vec![]);
    let (mut l_at, mut l_cues, mut l_cue_ends, mut literal_ends) = (vec![], vec![], vec![], vec![]);
    let (mut n_col, mut n_at, mut n_cost, mut n_cues, mut named_ends, mut other) =
        (vec![], vec![], vec![], vec![], vec![], vec![]);
    for s in scenes {
        words.extend(&s.words);
        ends.push(words.len() as i32);
        for (w, near) in s.tokens.iter().zip(&s.near) {
            tokens.push(word(w));
            known.push(i32::from(*near == word(w)));
            shapes.push(shape(w));
            rare.push(rarity.bits(w) as f32);
        }
        token_ends.push(tokens.len() as i32);
        for (i, f) in s.values.iter().enumerate() {
            let v = s.domain.value(i);
            own.push(v.column as i32);
            at.push(s.value_at[i]);
            cost.push(v.cost as f32);
            cues.extend(f);
            cue_ends.push(cues.len() as i32);
        }
        value_ends.push(own.len() as i32);
        for (f, a) in s.literals.iter().zip(&s.literal_at) {
            l_at.push(*a);
            l_cues.extend(f);
            l_cue_ends.push(l_cues.len() as i32);
        }
        literal_ends.push(l_at.len() as i32);
        let mut rest = 0.0;
        for i in 0..s.domain.columns() {
            let c = s.domain.column(i);
            let Some(n) = s.named(i) else {
                rest = c.cost as f32;
                continue;
            };
            // 並びは Scene::column のとおり。2番目が名前の一致のしかたで、終わりの6つが前後の語
            let f = s.column(i);
            n_col.push(i as i32);
            n_at.push(n.at);
            n_cost.push(c.cost as f32);
            n_cues.push(f[1]);
            n_cues.extend(&f[f.len() - 6..]);
        }
        named_ends.push(n_col.len() as i32);
        other.push(rest);
    }
    p.longs("words", &words);
    p.ints("word_ends", &ends);
    p.longs("tokens", &tokens);
    p.ints("token_known", &known);
    p.ints("token_shape", &shapes);
    p.floats("token_bits", &rare);
    p.ints("token_ends", &token_ends);
    p.ints("value_col", &own);
    p.longs("value_at", &at);
    p.floats("value_cost", &cost);
    p.longs("value_cues", &cues);
    p.ints("value_cue_ends", &cue_ends);
    p.ints("value_ends", &value_ends);
    p.longs("literal_at", &l_at);
    p.longs("literal_cues", &l_cues);
    p.ints("literal_cue_ends", &l_cue_ends);
    p.ints("literal_ends", &literal_ends);
    p.ints("named_col", &n_col);
    p.longs("named_at", &n_at);
    p.floats("named_cost", &n_cost);
    p.longs("named_cues", &n_cues);
    p.ints("named_ends", &named_ends);
    p.floats("other_cost", &other);
    p
}

/// 状態の型の種類の数（どちらの領域でも、これより小さい）
const KINDS: u8 = 196;

/// 1つの節について網に送る数の個数
const NODE: usize = 19;
const FILL: usize = 6;

/// 網への質問
#[derive(Default)]
struct Asks {
    /// 問題、親の行、自分の行、直前の素子、その穴、穴の種類、型の種類、使った値の数、歩数、直前の列、
    /// 止まれるか、答えの種類、答えの数、残った語の割合、残った語の数、質問の語の繰り返しか、使った位置（2つに分ける）、予備
    nodes: Vec<[i32; NODE]>,
    /// 節の行、問題、素子、直前の列、穴の種類、候補の数
    fills: Vec<[i32; FILL]>,
    /// 候補の番号と、文脈による印（上の16ビット）
    picks: Vec<i32>,
}

/// 止まるかどうかに効く手がかりを、番号に戻す。[`Scene::stop`] の出すものをそのまま使い、数え方を二重に書かない。
struct Stops(HashMap<u64, [i32; 2]>);

impl Stops {
    fn new() -> Stops {
        let mut all = HashMap::new();
        for a in 0..16 {
            for b in 0..4 {
                all.insert(feature(80, a, b), [a as i32, b as i32]);
            }
        }
        for a in 0..5 {
            all.insert(feature(84, a, 0), [a as i32, 0]);
            all.insert(feature(85, a, 0), [a as i32, 0]);
            all.insert(feature(87, 0, a), [0, 0]);
            all.insert(feature(87, 1, a), [1, 0]);
        }
        Stops(all)
    }

    /// 答えの種類、答えの数、残った語の割合、残った語の数、質問の語の繰り返しか
    fn read(&self, f: &[u64]) -> [i32; 5] {
        let [class, size] = self.0[&f[2]];
        [class, size, self.0[&f[4]][0], self.0[&f[5]][0], self.0[&f[7]][0]]
    }
}

fn hole(h: Hole) -> i32 {
    match h {
        Hole::None => 0,
        Hole::Column => 1,
        Hole::Value => 2,
        Hole::Literal => 3,
    }
}

const ROOT: u8 = u8::MAX;

/// 節1つの手がかり
fn node<D: Domain>(
    scene: &Scene<D>,
    stops: &Stops,
    act: Option<Act<D::Op>>,
    state: &D::State,
    c: &Context,
) -> [i32; NODE] {
    let mut out = [0; NODE];
    let (op, at, kind) = act.map_or((ROOT, 0, 0), |a| (a.op.number(), a.hole, hole(a.op.hole())));
    out[3..10].copy_from_slice(&[
        op as i32,
        at as i32,
        kind,
        c.kind as i32,
        c.values as i32,
        c.steps.min(8) as i32,
        c.column as i32,
    ]);
    if let Some(f) = scene.stop(state, c) {
        out[10] = 1;
        out[11..16].copy_from_slice(&stops.read(&f));
    }
    out[16] = c.used as u32 as i32;
    out[17] = (c.used >> 32) as u32 as i32;
    out
}

/// 穴に入れられる候補
fn able<D: Domain>(scene: &Scene<D>, op: D::Op, state: &D::State) -> Vec<u16> {
    let count = match op.hole() {
        Hole::Column => scene.domain.columns(),
        Hole::Value => scene.values.len(),
        _ => scene.literals.len(),
    };
    scene.domain.fits(op, state).map_or_else(|| (0..count as u16).collect(), |ids| ids.to_vec())
}

/// 候補の、文脈による印。[`Scene::more`] の手がかりと同じ区別をする。
fn mark<D: Domain>(scene: &Scene<D>, op: D::Op, c: &Context, i: u16) -> i32 {
    let flag = match op.hole() {
        Hole::Column => i32::from(c.column == i),
        Hole::Value => {
            let own = scene.domain.value(i as usize).column as u16;
            i32::from(scene.value_at[i as usize] & c.used != 0) + 2 * i32::from(c.column == own)
        }
        _ => i32::from(scene.literal_at[i as usize] & c.used != 0),
    };
    i as i32 | flag << 16
}

/// 選択肢の確率（自然対数）と、高い順。[`Guide`] の中のものと同じ計算をする。
struct Choice {
    ids: Vec<u16>,
    log: Vec<f32>,
    order: Vec<u16>,
}

impl Choice {
    fn new(ids: Vec<u16>, mut score: Vec<f32>) -> Choice {
        let max = score.iter().copied().fold(f32::MIN, f32::max);
        let sum: f32 = score.iter().map(|s| (s - max).exp()).sum();
        let z = max + sum.ln();
        score.iter_mut().for_each(|s| *s -= z);
        let mut order: Vec<u16> = (0..ids.len() as u16).collect();
        order.sort_by(|a, b| score[*b as usize].total_cmp(&score[*a as usize]).then(a.cmp(b)));
        Choice { ids, log: score, order }
    }
}

/// 待ち行列の1つ。並べ方は [`Guide::search`] と同じ（費用、節、段、素子、順位）。段は 0:止まる 1:素子を選ぶ 2:穴を埋める
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Entry {
    cost: u32,
    id: u32,
    stage: u8,
    op: u8,
    choice: u32,
    rank: u16,
    base: u32,
}

/// 網に聞くことの見分け
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Key {
    /// 親の節から、素子（と穴）を実行した先の節
    Node(u32, u8, u16),
    /// 節で、その素子の穴を埋める候補
    Fill(u32, u8),
}

/// 実行した先の状態。実行できなければ None。
type Made<S> = Option<(S, Context, u64)>;

/// 1問の探索の途中
struct Hunt<'a, D: Domain> {
    question: usize,
    scene: &'a Scene<'a, D>,
    limit: Limit,
    learning: bool,
    trace: Trace<D>,
    seen: HashMap<u64, u32>,
    queue: BinaryHeap<Reverse<Entry>>,
    choices: Vec<Choice>,
    end: u32,
    /// 節ごとの、網の側での置き場所
    rows: Vec<u32>,
    /// 答えを待っている節や穴
    wait: Option<(Key, u32)>,
    asks: Asks,
    /// 聞いたこと（この回の分）。節なら `asks.nodes`、穴なら `asks.fills` と同じ順
    asked: (Vec<Key>, Vec<Key>),
    known: HashSet<Key>,
    /// 先回りして実行したもの、聞いた候補、置き場所、返ってきた答え
    made: HashMap<Key, Made<D::State>>,
    guessed: HashSet<u64>,
    fits: HashMap<Key, Vec<u16>>,
    row_of: HashMap<Key, u32>,
    answers: HashMap<Key, Vec<f32>>,
}

const START: Key = Key::Node(u32::MAX, ROOT, 0);

impl<'a, D: Domain> Hunt<'a, D> {
    fn new(question: usize, scene: &'a Scene<'a, D>, limit: Limit, learning: bool) -> Hunt<'a, D> {
        Hunt {
            question,
            scene,
            limit,
            learning,
            trace: Trace::default(),
            seen: HashMap::new(),
            queue: BinaryHeap::new(),
            choices: vec![],
            end: u32::MAX,
            rows: vec![],
            wait: None,
            asks: Asks::default(),
            asked: (vec![], vec![]),
            known: HashSet::new(),
            made: HashMap::new(),
            guessed: HashSet::new(),
            fits: HashMap::new(),
            row_of: HashMap::new(),
            answers: HashMap::new(),
        }
    }

    fn make(&self, id: u32, act: Act<D::Op>) -> Made<D::State> {
        let node = &self.trace.nodes[id as usize];
        let state = self.scene.domain.step(&node.state, act)?;
        let context = self.scene.after(&node.context, act, &state);
        let mut h = DefaultHasher::new();
        D::mark(&state, &mut h);
        Some((state, context, h.finish()))
    }

    fn ask_node(&mut self, key: Key, record: [i32; NODE]) {
        if self.known.insert(key) {
            let mut record = record;
            let Key::Node(parent, ..) = key else { unreachable!() };
            record[1] = if key == START { -1 } else { self.rows[parent as usize] as i32 };
            self.asks.nodes.push(record);
            self.asked.0.push(key);
        }
    }

    /// 候補が無ければ false
    fn ask_fill(&mut self, id: u32, op: D::Op) -> bool {
        let key = Key::Fill(id, op.number());
        if self.known.insert(key) {
            let node = &self.trace.nodes[id as usize];
            let ids = able(self.scene, op, &node.state);
            if !ids.is_empty() {
                let column = node.context.column as i32;
                let row = self.rows[id as usize] as i32;
                self.asks.fills.push([row, 0, op.number() as i32, column, hole(op.hole()), ids.len() as i32]);
                self.asks.picks.extend(ids.iter().map(|i| mark(self.scene, op, &node.context, *i)));
                self.asked.1.push(key);
            }
            self.fits.insert(key, ids);
        }
        self.fits.get(&key).is_none_or(|ids| !ids.is_empty())
    }

    /// 次に答えが要るところまで進む。終われば true。
    fn run(&mut self, stops: &Stops) -> bool {
        if self.trace.nodes.is_empty() {
            let state = D::State::default();
            let record = node(self.scene, stops, None, &state, &EMPTY);
            self.ask_node(START, record);
            self.trace.nodes.push(Node { state, context: EMPTY, cost: 0, plan: None });
            self.trace.ways.push(vec![]);
            self.wait = Some((START, 0));
        }
        loop {
            if let Some((key, at)) = self.wait {
                let Some(answer) = self.answers.remove(&key) else { return false };
                match key {
                    Key::Node(..) => {
                        self.rows.push(self.row_of[&key]);
                        self.settle(at, &answer);
                    }
                    Key::Fill(id, op) => self.fill(id, op, at, answer),
                }
                self.wait = None;
            }
            let Some(Reverse(e)) = self.queue.pop() else { return true };
            if e.cost > self.end || self.trace.work >= self.limit.budget {
                return true;
            }
            if e.stage == 0 {
                self.trace.stops.push((e.cost, e.id));
                if !self.learning || self.scene.hits(&self.trace.nodes[e.id as usize].state) {
                    self.end = self.end.min(e.cost.saturating_add((self.limit.margin * 256.0) as u32));
                }
                continue;
            }
            if let Some(next) = self.sibling(&e) {
                self.queue.push(Reverse(next));
            }
            let (op, value) = self.picked(&e);
            if e.stage == 1 && op.hole() != Hole::None {
                if self.ask_fill(e.id, op) {
                    self.wait = Some((Key::Fill(e.id, op.number()), e.cost));
                }
                continue;
            }
            let act = Act { op, hole: if e.stage == 2 { value } else { 0 } };
            self.advance(stops, e.id, act, e.cost);
        }
    }

    /// 聞いたことに、網の代わりに答える
    fn reply(&mut self, own: &Own) {
        let Own::Stand(stand) = own else {
            let nodes = std::mem::take(&mut self.asked.0).into_iter();
            self.answers.extend(nodes.map(|key| (key, vec![0.0; 1 + D::Op::ALL.len()])));
            let fills = std::mem::take(&mut self.asked.1).into_iter().zip(&self.asks.fills);
            self.answers.extend(fills.map(|(key, f)| (key, vec![0.0; f[5] as usize])));
            self.asks = Asks::default();
            return;
        };
        for key in std::mem::take(&mut self.asked.0) {
            let (state, context) = match (self.made.get(&key), self.wait) {
                (Some(Some((state, context, _))), _) => (state, context),
                (_, Some((_, id))) => (&self.trace.nodes[id as usize].state, &self.trace.nodes[id as usize].context),
                _ => unreachable!(),
            };
            let answer = stand.node(self.scene, state, context);
            self.answers.insert(key, answer);
        }
        for key in std::mem::take(&mut self.asked.1) {
            let Key::Fill(id, op) = key else { unreachable!() };
            let context = &self.trace.nodes[id as usize].context;
            let answer = stand.fill(self.scene, D::Op::ALL[op as usize], context, &self.fits[&key]);
            self.answers.insert(key, answer);
        }
        self.asks = Asks::default();
    }

    /// 選択肢のうち、次に確率の高いもの
    fn sibling(&self, e: &Entry) -> Option<Entry> {
        let c = &self.choices[e.choice as usize];
        let next = *c.order.get(e.rank as usize + 1)?;
        Some(Entry { cost: e.base + bits(c.log[next as usize]), rank: e.rank + 1, ..*e })
    }

    fn picked(&self, e: &Entry) -> (D::Op, u16) {
        let c = &self.choices[e.choice as usize];
        let value = c.ids[c.order[e.rank as usize] as usize];
        (D::Op::ALL[if e.stage == 1 { value as usize } else { e.op as usize }], value)
    }

    fn advance(&mut self, stops: &Stops, id: u32, act: Act<D::Op>, cost: u32) {
        let key = Key::Node(id, act.op.number(), act.hole);
        self.trace.work += 1;
        let made = self.made.remove(&key).unwrap_or_else(|| self.make(id, act));
        let Some((state, context, mark)) = made else { return };
        let new = self.trace.nodes.len() as u32;
        if let Some(old) = self.seen.get(&mark) {
            if *old != id {
                self.trace.ways[*old as usize].push((id, act, cost));
            }
            return;
        }
        self.seen.insert(mark, new);
        if !self.known.contains(&key) {
            self.ask_node(key, node(self.scene, stops, Some(act), &state, &context));
        }
        self.trace.nodes.push(Node { state, context, cost, plan: None });
        self.trace.ways.push(vec![(id, act, cost)]);
        self.wait = Some((key, new));
    }

    /// 節の答え（止まるか、次の素子）を、待ち行列に入れる
    fn settle(&mut self, id: u32, answer: &[f32]) {
        let node = &self.trace.nodes[id as usize];
        let (cost, kind) = (node.cost, node.context.kind);
        let mut onward = cost;
        if self.scene.domain.outcome(&node.state).is_some() {
            let stop = cost + bits(log_sigmoid(answer[0]));
            onward += bits(log_sigmoid(-answer[0]));
            self.queue.push(Reverse(Entry { cost: stop, id, stage: 0, op: 0, choice: 0, rank: 0, base: 0 }));
            if self.learning && self.scene.hits(&node.state) {
                self.trace.hits.push((self.trace.work, stop, id));
            }
        }
        let fits = |o: &u16| {
            let op = D::Op::ALL[*o as usize];
            D::accepts(op, kind) && self.scene.fillable(op)
        };
        let ids: Vec<u16> = (0..D::Op::ALL.len() as u16).filter(fits).collect();
        let score = ids.iter().map(|o| answer[1 + *o as usize]).collect();
        self.choose(ids, score, id, 1, 0, onward);
    }

    /// 穴の答えを、待ち行列に入れる。結び付け役の費用は、ここで足す。
    fn fill(&mut self, id: u32, op: u8, base: u32, mut answer: Vec<f32>) {
        let ids = self.fits.remove(&Key::Fill(id, op)).unwrap();
        let domain = &self.scene.domain;
        for (s, i) in answer.iter_mut().zip(&ids) {
            *s += match D::Op::ALL[op as usize].hole() {
                Hole::Column => -domain.column(*i as usize).cost as f32 * std::f32::consts::LN_2,
                Hole::Value => -domain.value(*i as usize).cost as f32 * std::f32::consts::LN_2,
                _ => 0.0,
            };
        }
        self.choose(ids, answer, id, 2, op, base);
    }

    fn choose(&mut self, ids: Vec<u16>, score: Vec<f32>, id: u32, stage: u8, op: u8, base: u32) {
        let c = Choice::new(ids, score);
        if let Some(first) = c.order.first() {
            let (cost, choice) = (base + bits(c.log[*first as usize]), self.choices.len() as u32);
            self.queue.push(Reverse(Entry { cost, id, stage, op, choice, rank: 0, base }));
        }
        self.choices.push(c);
    }

    /// 答えを待つ間に、次に要りそうなものを先に聞く。待ち行列は元に戻す。長く探している問題ほど、まとめて聞く
    /// （それまでに聞いた数の8分の1、`most` 個まで。無駄になるのは多くて1割ほど）。
    fn look_ahead(&mut self, stops: &Stops, most: usize) {
        let limit = (self.known.len() / 8).max(8).min(most);
        let mut aside = Vec::new();
        let mut more: BinaryHeap<Reverse<Entry>> = BinaryHeap::new();
        for _ in 0..limit * 4 {
            if self.asked.0.len() + self.asked.1.len() >= limit {
                break;
            }
            let own = match (self.queue.peek(), more.peek()) {
                (Some(a), Some(b)) => a.0 <= b.0,
                (a, _) => a.is_some(),
            };
            let Some(Reverse(e)) = (if own { self.queue.pop() } else { more.pop() }) else { break };
            if own {
                aside.push(Reverse(e));
            }
            if e.cost > self.end {
                break;
            }
            if e.stage == 0 {
                continue;
            }
            more.extend(self.sibling(&e).map(Reverse));
            let (op, value) = self.picked(&e);
            if e.stage == 1 && op.hole() != Hole::None {
                self.ask_fill(e.id, op);
                continue;
            }
            let act = Act { op, hole: if e.stage == 2 { value } else { 0 } };
            let key = Key::Node(e.id, op.number(), act.hole);
            if self.known.contains(&key) || self.made.contains_key(&key) {
                continue;
            }
            let made = self.make(e.id, act);
            if let Some((state, context, mark)) = &made
                && !self.seen.contains_key(mark)
                && self.guessed.insert(*mark)
            {
                self.ask_node(key, node(self.scene, stops, Some(act), state, context));
            }
            self.made.insert(key, made);
        }
        self.queue.extend(aside);
    }
}

/// 網に聞かずに答えるもの
enum Own {
    /// いつも0。学ぶ前の網と同じ
    Still,
    /// 経験なしの onjel の重みで、[`Guide`] と同じ点を付ける。探し方に差がないことを確かめるためのもの
    Stand(Stand),
}

struct Stand(Model);

impl Stand {
    fn new<O: Op>() -> Stand {
        Stand(Model::blank::<O>())
    }

    /// 重みの置き場所の決め方は、guide.rs の `slot` と同じ
    fn weight(&self, choice: u64, feature: u64) -> f32 {
        let mix = |a: u64, b: u64| {
            let x = (a ^ b.rotate_left(32)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let x = (x ^ (x >> 29)).wrapping_add(b).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x ^ (x >> 32)
        };
        self.0.weights[(mix(choice, feature) % self.0.weights.len() as u64) as usize]
    }

    fn sum(&self, choice: u64, features: &[u64]) -> f32 {
        features.iter().map(|f| self.weight(choice, *f)).sum()
    }

    fn node<D: Domain>(&self, scene: &Scene<D>, state: &D::State, c: &Context) -> Vec<f32> {
        let stop = scene.stop(state, c).map_or(0.0, |f| self.sum(8, &f));
        let context = token_context(c.last, c.kind, c.values);
        let one = |o: u64| self.sum(feature(10, o, 0), &scene.words) + self.sum(feature(10, o, 0), &context);
        std::iter::once(stop).chain((0..D::Op::ALL.len() as u64).map(one)).collect()
    }

    fn fill<D: Domain>(&self, scene: &Scene<D>, op: D::Op, c: &Context, ids: &[u16]) -> Vec<f32> {
        let name = feature(9, op.number() as u64, 0);
        let one = |i: &u16| {
            let own = match op.hole() {
                Hole::Column => self.sum(name, &scene.column(*i as usize)),
                Hole::Value => self.sum(name, &scene.values[*i as usize]),
                _ => self.sum(name, &scene.literals[*i as usize]),
            };
            let used = if op.hole() == Hole::Column { 0 } else { c.used };
            scene.more(op, c.column, used, *i).into_iter().fold(own, |s, f| s + self.weight(name, f))
        };
        ids.iter().map(one).collect()
    }
}

/// 学ぶための記録。見つけた手順を、共通の始まりをまとめた木にする。
#[derive(Default)]
struct Lesson {
    asks: Asks,
    /// 節ごとに、親から来た素子の穴（`asks.fills` の番号。無ければ -1）と、選んだ候補の位置
    steps: Vec<[i32; 2]>,
    /// 手順が終わる節と、探したときの費用（256で1ビット）
    ends: Vec<i32>,
    costs: Vec<i32>,
    seen: Seen,
}

/// onjel が見る手がかりの番号の写し。手がかりがすべて網に渡っているかを、網の側で確かめるため（確かめるときだけ）
#[derive(Default)]
struct Seen {
    /// 種類（0 素子を選ぶ、1 止まる、2 穴を埋める）、節か穴の番号、候補の位置
    at: Vec<[i32; 3]>,
    ids: Vec<u64>,
    ends: Vec<i32>,
}

impl Seen {
    fn put(&mut self, kind: i32, i: usize, j: usize, ids: &[u64]) {
        self.at.push([kind, i as i32, j as i32]);
        self.ids.extend(ids);
        self.ends.push(self.ids.len() as i32);
    }

    fn node<D: Domain>(&mut self, scene: &Scene<D>, i: usize, state: &D::State, c: &Context) {
        self.put(0, i, 0, &token_context(c.last, c.kind, c.values));
        if let Some(f) = scene.stop(state, c) {
            self.put(1, i, 0, &f);
        }
    }

    /// 候補は、初めの4つと、後はとびとびに見る
    fn fill<D: Domain>(&mut self, scene: &Scene<D>, i: usize, op: D::Op, c: &Context, ids: &[u16]) {
        for (j, id) in ids.iter().enumerate().filter(|x| x.0 < 4 || x.0 % 97 == 0) {
            let (mut own, used) = match op.hole() {
                Hole::Column => (scene.column(*id as usize), 0),
                Hole::Value => (scene.values[*id as usize].clone(), c.used),
                _ => (scene.literals[*id as usize].clone(), c.used),
            };
            own.extend(scene.more(op, c.column, used, *id));
            self.put(2, i, j, &own);
        }
    }
}

fn lesson<D: Domain>(scene: &Scene<D>, stops: &Stops, programs: &[(u32, Vec<Act<D::Op>>)], watch: bool) -> Lesson {
    let mut out = Lesson::default();
    let mut states: Vec<(D::State, Context)> = vec![(D::State::default(), EMPTY)];
    out.asks.nodes.push(node(scene, stops, None, &states[0].0, &EMPTY));
    out.asks.nodes[0][1] = -1;
    out.steps.push([-1, 0]);
    if watch {
        out.seen.node(scene, 0, &states[0].0, &EMPTY);
    }
    let mut next: HashMap<(usize, Act<D::Op>), usize> = HashMap::new();
    let mut fills: HashMap<(usize, D::Op), (i32, Vec<u16>)> = HashMap::new();
    for (cost, program) in programs {
        let mut at = 0;
        for act in program {
            at = *next.entry((at, *act)).or_insert_with(|| {
                let (state, context) = &states[at];
                let mut step = [-1, 0];
                if act.op.hole() != Hole::None {
                    let (i, ids) = fills.entry((at, act.op)).or_insert_with(|| {
                        let ids = able(scene, act.op, state);
                        let head = [at as i32, 0, act.op.number() as i32, context.column as i32];
                        let fill = [head[0], head[1], head[2], head[3], hole(act.op.hole()), ids.len() as i32];
                        out.asks.fills.push(fill);
                        out.asks.picks.extend(ids.iter().map(|i| mark(scene, act.op, context, *i)));
                        if watch {
                            out.seen.fill(scene, out.asks.fills.len() - 1, act.op, context, &ids);
                        }
                        (out.asks.fills.len() as i32 - 1, ids)
                    });
                    let place = ids.iter().position(|x| *x == act.hole).expect("見つけた手順の穴が、候補にありません");
                    step = [*i, place as i32];
                }
                let state = scene.domain.step(state, *act).expect("見つけた手順を実行できません");
                let context = scene.after(context, *act, &state);
                let mut record = node(scene, stops, Some(*act), &state, &context);
                record[1] = at as i32;
                out.asks.nodes.push(record);
                out.steps.push(step);
                if watch {
                    out.seen.node(scene, states.len(), &state, &context);
                }
                states.push((state, context));
                states.len() - 1
            });
        }
        out.ends.push(at as i32);
        out.costs.push(*cost as i32);
    }
    out
}

/// 最も安い手順より、これ以上高い手順は渡さない（256で1ビット）。同じ状態に何度も戻る遠回りがほとんどで、
/// 確からしさは1600万分の1より小さい。
const FAR: u32 = 24 * 256;

/// 1問の結果
struct Outcome<D: Domain> {
    question: usize,
    work: u64,
    nodes: usize,
    shown: Vec<String>,
    program: Vec<Act<D::Op>>,
    lesson: Option<Lesson>,
    /// 経験なしの onjel と、同じ節を同じ順で見つけたか（確かめるときだけ）
    same: bool,
}

fn finish<D: Domain>(hunt: Hunt<D>, stops: &Stops, config: &Config, own: Option<&Own>) -> Outcome<D> {
    let (t, domain) = (&hunt.trace, &hunt.scene.domain);
    let mut programs = if hunt.learning { t.programs(config.programs) } else { vec![] };
    let low = programs.iter().map(|p| p.0).min().unwrap_or(0);
    programs.retain(|p| p.0 <= low + FAR);
    let same = own.is_none_or(|own| {
        let Own::Stand(stand) = own else { return true };
        let own = Guide::new(&stand.0, hunt.scene).search(hunt.limit, hunt.learning);
        own.work == t.work && own.ways == t.ways && own.stops == t.stops && own.hits == t.hits
    });
    Outcome {
        question: hunt.question,
        work: t.work,
        nodes: t.nodes.len(),
        shown: if hunt.learning { vec![] } else { t.shown(domain).unwrap_or_default() },
        program: if hunt.learning { vec![] } else { t.chosen(domain).unwrap_or_default() },
        lesson: (!programs.is_empty())
            .then(|| lesson(hunt.scene, stops, &programs, matches!(own, Some(Own::Stand(_))))),
        same,
    }
}

/// 問題をまとめて探す単位。網が片方に答えている間に、もう片方を進める。
type Fleet<'a, D> = Vec<Option<Hunt<'a, D>>>;

struct Search<'a, D: Domain> {
    scenes: &'a [Scene<'a, D>],
    stops: Stops,
    config: Config,
    learning: bool,
    ahead: usize,
    /// 網に聞かずに答えるとき
    own: Option<Own>,
    todo: std::vec::IntoIter<usize>,
    /// 使っていない置き場所
    free: Vec<u32>,
    rows: u32,
    done: Vec<Outcome<D>>,
}

impl<'a, D: Domain> Search<'a, D> {
    /// 答えを受け取って進め、次に聞くことをまとめる。聞くことが無ければ None。
    fn turn(&mut self, fleet: &mut Fleet<'a, D>, answer: Option<Vec<f32>>) -> Option<Parcel> {
        let wide = 1 + D::Op::ALL.len();
        if let Some(own) = &self.own {
            fleet.par_iter_mut().flatten().for_each(|h| h.reply(own));
        } else if let Some(answer) = answer {
            // 答えは、節の分がすべて並んだ後に、穴の候補の分が並ぶ
            let nodes: usize = fleet.iter().flatten().map(|h| h.asked.0.len()).sum();
            let (mut at, mut pick) = (0, nodes * wide);
            for h in fleet.iter_mut().flatten() {
                for key in h.asked.0.drain(..) {
                    h.answers.insert(key, answer[at..at + wide].to_vec());
                    at += wide;
                }
                for (key, fill) in h.asked.1.drain(..).zip(&h.asks.fills) {
                    h.answers.insert(key, answer[pick..pick + fill[5] as usize].to_vec());
                    pick += fill[5] as usize;
                }
                h.asks = Asks::default();
            }
        }
        let (limit, learning) = (
            Limit {
                budget: self.config.budget,
                margin: if self.learning { self.config.margins.0 } else { self.config.margins.1 },
            },
            self.learning,
        );
        let start = |todo: &mut std::vec::IntoIter<usize>| {
            let question = todo.next()?;
            Some(Hunt::new(question, &self.scenes[question], limit, learning))
        };
        for h in fleet.iter_mut().filter(|h| h.is_none()) {
            *h = start(&mut self.todo);
        }
        let (stops, config, own) = (&self.stops, &self.config, self.own.as_ref());
        let ended: Vec<Option<(Vec<u32>, Outcome<D>)>> = fleet
            .par_iter_mut()
            .map(|slot| {
                let h = slot.as_mut()?;
                if h.run(stops) {
                    let h = slot.take()?;
                    let rows = h.row_of.values().copied().collect();
                    return Some((rows, finish(h, stops, config, own)));
                }
                h.look_ahead(stops, self.ahead);
                None
            })
            .collect();
        for (i, (mut rows, o)) in ended.into_iter().enumerate().filter_map(|(i, e)| Some((i, e?))) {
            // 置き場所の使い回しの順が、動かすたびに変わらないようにする
            rows.sort_unstable();
            self.free.extend(rows);
            self.done.push(o);
            // 空いた所で、次の問題を始める
            if let Some(mut h) = start(&mut self.todo) {
                h.run(stops);
                fleet[i] = Some(h);
            }
        }
        let mut all = Asks::default();
        for h in fleet.iter_mut().flatten() {
            for (key, record) in h.asked.0.iter().zip(&mut h.asks.nodes) {
                let row = self.free.pop().unwrap_or_else(|| {
                    self.rows += 1;
                    self.rows - 1
                });
                h.row_of.insert(*key, row);
                record[0] = h.question as i32;
                record[2] = row as i32;
            }
            h.asks.fills.iter_mut().for_each(|f| f[1] = h.question as i32);
            all.nodes.extend(&h.asks.nodes);
            all.fills.extend(&h.asks.fills);
            all.picks.append(&mut h.asks.picks);
        }
        if all.nodes.is_empty() && all.fills.is_empty() {
            return None;
        }
        let mut p = Parcel::default();
        p.ints("nodes", all.nodes.as_flattened());
        p.ints("fills", all.fills.as_flattened());
        p.ints("picks", &all.picks);
        Some(p)
    }
}

/// 網の答えを読み続ける。書くほうと同時に動かし、互いに待ち合って止まらないようにする。
fn listen() -> Receiver<Result<(String, Vec<f32>), String>> {
    let (send, receive) = sync_channel(4);
    std::thread::spawn(move || {
        let mut input = std::io::stdin().lock();
        loop {
            let mut line = String::new();
            let read = match input.read_line(&mut line) {
                Ok(0) => return,
                Ok(_) => line.trim().to_string(),
                Err(e) => {
                    let _ = send.send(Err(e.to_string()));
                    return;
                }
            };
            // 「数の個数」だけの行なら、続けて中身を読む。ほかは命令
            let floats = match read.parse::<usize>() {
                Ok(n) => {
                    let mut raw = vec![0u8; n * 4];
                    if let Err(e) = input.read_exact(&mut raw) {
                        let _ = send.send(Err(e.to_string()));
                        return;
                    }
                    raw.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
                }
                Err(_) => vec![],
            };
            if send.send(Ok((read, floats))).is_err() {
                return;
            }
        }
    });
    receive
}

/// 終わりの位置の並びから、1つずつの数
fn counts(ends: &[i32]) -> Vec<i32> {
    ends.iter().scan(0, |last, e| Some(e - std::mem::replace(last, *e))).collect()
}

/// 結果をまとめて送る。答えるときは答えと正誤、学ぶときは見つけた手順の木。
fn report<P: Problem>(
    tasks: &[&P],
    mut done: Vec<Outcome<P::Domain>>,
    rows: u32,
    out: &mut impl Write,
) -> Result<(), String> {
    done.sort_by_key(|o| o.question);
    let mut p = Parcel::default();
    let list = |f: &dyn Fn(&Outcome<P::Domain>) -> i32| done.iter().map(f).collect::<Vec<_>>();
    p.ints("question", &list(&|o| o.question as i32));
    p.ints("work", &list(&|o| o.work as i32));
    p.ints("nodes_made", &list(&|o| o.nodes as i32));
    p.ints("same", &list(&|o| o.same as i32));
    let right = |o: &Outcome<P::Domain>| P::Domain::correct(tasks[o.question].answer(), &P::Domain::read(&o.shown));
    p.ints("correct", &list(&|o| right(o) as i32));
    let own = || done.iter().filter_map(|o| Some((o.question as i32, o.lesson.as_ref()?)));
    // 問題ごとの、節・穴・候補・終わりの数
    let sizes =
        |l: &Lesson| [l.asks.nodes.len(), l.asks.fills.len(), l.asks.picks.len(), l.ends.len()].map(|n| n as i32);
    p.ints("lessons", &own().flat_map(|(q, l)| [&[q][..], &sizes(l)].concat()).collect::<Vec<_>>());
    p.ints("nodes", &own().flat_map(|l| l.1.asks.nodes.as_flattened().to_vec()).collect::<Vec<_>>());
    p.ints("steps", &own().flat_map(|l| l.1.steps.as_flattened().to_vec()).collect::<Vec<_>>());
    p.ints("fills", &own().flat_map(|l| l.1.asks.fills.as_flattened().to_vec()).collect::<Vec<_>>());
    p.ints("picks", &own().flat_map(|l| l.1.asks.picks.clone()).collect::<Vec<_>>());
    p.ints("ends", &own().flat_map(|l| l.1.ends.clone()).collect::<Vec<_>>());
    p.ints("costs", &own().flat_map(|l| l.1.costs.clone()).collect::<Vec<_>>());
    p.ints("seen_sizes", &own().map(|l| l.1.seen.at.len() as i32).collect::<Vec<_>>());
    p.ints("seen_at", &own().flat_map(|l| l.1.seen.at.as_flattened().to_vec()).collect::<Vec<_>>());
    p.ints("seen_counts", &own().flat_map(|l| counts(&l.1.seen.ends)).collect::<Vec<_>>());
    p.longs("seen_ids", &own().flat_map(|l| l.1.seen.ids.clone()).collect::<Vec<_>>());
    let ops = |o: &Outcome<P::Domain>| o.program.iter().map(|a| a.op.number()).collect::<Vec<_>>();
    let told: Vec<Json> = done.iter().map(|o| json!([o.shown, ops(o)])).collect();
    p.send(out, json!({ "done": true, "rows": rows, "answers": told }))
}

/// 網の求めに応じて探す。`names` は、一覧での問題の名前（学ぶ問題、測る問題の順）。
pub fn serve<P: Shelf>(
    learned: &[P],
    asked: &[P],
    names: &[String],
    ops: &[&str],
    config: &Config,
) -> Result<(), String> {
    let version =
        Version { rarity: Rarity::new(learned.iter().map(P::text)), ..Version::blank::<<P::Domain as Domain>::Op>() };
    let mut scenes: Vec<Scene<P::Domain>> = learned.par_iter().map(|t| version.scene(t)).collect();
    scenes.par_extend(asked.par_iter().map(|t| version.blind(t)));
    let tasks: Vec<&P> = learned.iter().chain(asked).collect();
    let mut out = std::io::BufWriter::with_capacity(1 << 20, std::io::stdout().lock());
    let holes: Vec<i32> = <P::Domain as Domain>::Op::ALL.iter().map(|o| hole(o.hole())).collect();
    let more =
        json!({ "ops": ops, "holes": holes, "learned": learned.len(), "names": names, "node": NODE, "fill": FILL });
    describe(&tasks, &scenes, &version.rarity).send(&mut out, more)?;

    let answers = listen();
    let hear = || answers.recv().map_err(|e| e.to_string())?;
    while let Ok((line, _)) = hear() {
        let order: Json = serde_json::from_str(&line).map_err(|e| format!("{line}: {e}"))?;
        if order["do"] == "quit" {
            break;
        }
        let number = |key: &str, or: u64| order[key].as_u64().unwrap_or(or) as usize;
        let (from, to) = (number("from", 0), number("to", scenes.len() as u64));
        let (slots, learning) = (number("slots", 256), order["learning"] == true);
        let mut todo: Vec<usize> = (from..to.min(scenes.len())).collect();
        if let Some(own) = order["only"].as_array() {
            todo = own.iter().filter_map(|i| Some(i.as_u64()? as usize)).collect();
        }
        let mut search = Search {
            scenes: &scenes,
            stops: Stops::new(),
            config: config.clone(),
            learning,
            ahead: number("ahead", 96),
            own: match order["do"].as_str() {
                Some("check") => Some(Own::Stand(Stand::new::<<P::Domain as Domain>::Op>())),
                Some("still") => Some(Own::Still),
                _ => None,
            },
            todo: todo.into_iter(),
            free: vec![],
            rows: 0,
            done: vec![],
        };
        let mut fleets: [Fleet<P::Domain>; 2] = [0; 2].map(|_| (0..slots).map(|_| None).collect());
        // 網に送って、まだ答えの来ていない組
        let mut sent = [false; 2];
        let alone = search.own.is_some();
        loop {
            for i in 0..2 {
                let answer = if sent[i] && !alone { Some(hear()?.1) } else { None };
                let ask = search.turn(&mut fleets[i], answer);
                sent[i] = ask.is_some();
                if let Some(p) = ask.filter(|_| !alone) {
                    p.send(&mut out, Json::Null)?;
                }
            }
            if sent == [false; 2] {
                break;
            }
        }
        report(&tasks, search.done, search.rows, &mut out)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::table::{Question, Table, lang, score::Value, sheet::Task};

    /// 同じ重みなら、[`Guide::search`] と同じ節を同じ順で見つける。先回りの数や、まとめて探す数は、結果を変えない。
    #[test]
    fn 同じ重みなら同じ順に探す() {
        let rows = "year\tcity\tpoints\n1990\tparis\t20\n1991\trome\t35\n1992\tparis\t50\n1993\toslo\t35";
        let table = Table::parse(rows).unwrap();
        let ask = |text: &str, answer: &str| Question {
            id: String::new(),
            text: text.into(),
            context: String::new(),
            answer: vec![Value::text(answer)],
        };
        let questions = [
            ask("how many times was paris listed?", "2"),
            ask("which city had the most points?", "paris"),
            ask("what year was rome listed?", "1991"),
        ];
        let tasks: Vec<Task> = questions.iter().map(|question| Task { question, table: &table }).collect();
        let version = Version::blank::<lang::Op>();
        let scenes: Vec<_> = tasks.iter().map(|t| version.scene(t)).collect();
        for (learning, ahead, slots) in [(true, 0, 1), (true, 24, 3), (false, 8, 2)] {
            let mut search = Search {
                scenes: &scenes,
                stops: Stops::new(),
                config: Config { budget: 2000, ..Config::default() },
                learning,
                ahead,
                own: Some(Own::Stand(Stand::new::<lang::Op>())),
                todo: vec![0, 1, 2].into_iter(),
                free: vec![],
                rows: 0,
                done: vec![],
            };
            let mut fleet: Fleet<_> = (0..slots).map(|_| None).collect();
            while search.turn(&mut fleet, None).is_some() {}
            assert_eq!(search.done.len(), 3);
            for o in &search.done {
                assert!(o.same && o.work > 0, "{}", o.question);
                assert_eq!(o.lesson.as_ref().map_or(0, |l| l.ends.len()) > 0, learning);
            }
        }
    }
}
