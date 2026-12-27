//! 書きかけの返事に、[`super::learn`] の選び方と同じ点を、1文字ずつ足しながら付ける。
//!
//! 選び方の点は、返事に含まれる並びごとの量の和からできている。並びごとの量を会話ごとに1回だけ計算しておけば、
//! 1文字足すごとに数えなおさずに済む。思い出しと話題の手がかりは、返事が全部そろわないと計算できないので使わない。

use super::clue::{
    CHARS, EDGES, FRAME, KNOWN, Keyed, LONGEST, PARTS, PLACES, Said, Word, bucket, frame, mix, slot, when,
};
use super::learn::Version;
use super::net::dot;
use std::cell::RefCell;
use unicode_normalization::UnicodeNormalization;

/// 並び1つが点に足す量。和も同じ形で持つ。
#[derive(Clone, Copy, Default)]
struct Gain {
    near: f32,
    square: f32,
    echo: f32,
    pair: f32,
    paired: f32,
    when: f32,
    timed: f32,
}

impl Gain {
    fn add(&mut self, g: &Gain) {
        self.near += g.near;
        self.square += g.square;
        self.echo += g.echo;
        self.pair += g.pair;
        self.paired += g.paired;
        self.when += g.when;
        self.timed += g.timed;
    }
}

/// 書きかけの返事
#[derive(Clone)]
pub struct Draft {
    seen: Vec<u32>,
    chars: usize,
    sum: Gain,
    /// 端の印も入れた、ここまでの文字
    text: Vec<char>,
    /// 相手の言葉が最初に出た場所（言葉のすぐ後の番号）
    used: [Option<u8>; MOST],
}

/// 見張る、相手の言葉の数の上限
pub const MOST: usize = 8;

/// 1つの会話での、返事の点の付け方
pub struct Judge<'a> {
    version: &'a Version,
    /// 会話に出てくる並びと、出てきた場所
    places: Keyed<u8>,
    asked: Vec<u32>,
    lean: Vec<f32>,
    when: u64,
    /// 前の2つの発言の長さ
    back: Vec<usize>,
    known: RefCell<Keyed<Gain>>,
    words: &'a [Word],
    framed: RefCell<Keyed<f32>>,
}

impl<'a> Judge<'a> {
    pub fn new(version: &'a Version, said: &[&Said], words: &'a [Word]) -> Judge<'a> {
        let mut places: Keyed<u8> = Keyed::default();
        for (back, s) in said.iter().rev().enumerate() {
            let place = if back < 4 { back } else { 4 + back % 2 };
            s.bits().for_each(|(k, _)| *places.entry(k).or_default() |= 1 << place);
        }
        let most = version.config.using.pairs;
        let when = when(said.len());
        Judge {
            places,
            asked: said.last().map(|s| s.paired(most)).unwrap_or_default(),
            lean: version.net.as_ref().map(|n| n.asked(said, when as usize)).unwrap_or_default(),
            when,
            back: said.iter().rev().take(2).map(|s| s.chars()).collect(),
            known: RefCell::default(),
            words: &words[..words.len().min(MOST)],
            framed: RefCell::default(),
            version,
        }
    }

    pub fn start(&self) -> Draft {
        Draft { seen: vec![], chars: 0, sum: Gain::default(), text: vec![EDGES[0]], used: [None; MOST] }
    }

    fn weight(&self, kind: u64, a: u64, b: u64) -> f32 {
        self.version.weights[slot(kind, a, b, self.version.config.slots) as usize]
    }

    fn gain(&self, key: u32, len: usize, edge: bool) -> Gain {
        if let Some(g) = self.known.borrow().get(&key) {
            return *g;
        }
        let (v, using) = (self.version, self.version.config.using);
        let (count, bits, rare) = v.memory.rarity(key);
        let mut g = Gain::default();
        if let Some(say) = v.net.as_ref().and_then(|n| n.say(key)) {
            (g.near, g.square) = (bits * dot(&self.lean, say), bits * bits);
        }
        if using.echo {
            let places = self.places.get(&key).copied().unwrap_or(1 << (PLACES - 1));
            let seen = (0..PLACES).filter(|p| places >> p & 1 == 1);
            g.echo = seen.map(|p| self.weight(1, (p * LONGEST + len - 1) as u64, u64::from(rare))).sum();
        }
        let short = len <= usize::from(using.pairs) || using.pairs > 0 && edge;
        if count >= KNOWN && len > 1 && short {
            let slots = v.config.slots;
            let pair = |a: &u32| v.weights[(mix(mix(6, u64::from(*a)), u64::from(key)) >> (64 - slots)) as usize];
            (g.pair, g.paired) = (self.asked.iter().map(pair).sum(), 1.0);
        }
        if using.shape && count >= KNOWN && (2..=3).contains(&len) {
            (g.when, g.timed) = (self.weight(4, self.when, u64::from(key)), 1.0);
        }
        self.known.borrow_mut().insert(key, g);
        g
    }

    /// 1文字足す。`None` は、返事の終わり。
    pub fn push(&self, draft: &mut Draft, c: Option<char>) {
        let body = c.into_iter().nfkc().flat_map(char::to_lowercase);
        for c in body.chain(c.is_none().then_some(EDGES[1])) {
            draft.chars += usize::from(c != EDGES[1]);
            draft.text.push(c);
            for (used, w) in draft.used.iter_mut().zip(self.words) {
                if used.is_none() && draft.text.ends_with(&w.text) {
                    *used = Some(draft.text.len() as u8);
                }
            }
            for i in draft.text.len().saturating_sub(LONGEST)..draft.text.len() {
                let w = &draft.text[i..];
                let edge = w.iter().any(|c| EDGES.contains(c));
                if w.len() == 1 && edge {
                    continue;
                }
                let key = w.iter().fold(w.len() as u64, |h, c| mix(h, *c as u64)) as u32;
                if !draft.seen.contains(&key) {
                    draft.sum.add(&self.gain(key, w.len(), edge));
                    draft.seen.push(key);
                }
            }
        }
    }

    /// 続けて足したときの点。書きかけは元に戻す
    pub fn peek(&self, draft: &mut Draft, more: impl Iterator<Item = Option<char>>) -> f32 {
        let (text, seen, was) = (draft.text.len(), draft.seen.len(), (draft.chars, draft.sum, draft.used));
        more.for_each(|c| self.push(draft, c));
        let score = self.score(draft);
        draft.text.truncate(text);
        draft.seen.truncate(seen);
        (draft.chars, draft.sum, draft.used) = was;
        score
    }

    /// 相手の言葉の使い方の点。まだ書いていないところは数えない
    fn framed(&self, i: usize, word: &Word, to: usize, text: &[char]) -> f32 {
        let at = to - word.text.len();
        let ended = text.last() == Some(&EDGES[1]);
        let after = if ended { 3 } else { (text.len() - to).min(3) };
        let char = |i: usize| text.get(i).copied().unwrap_or(EDGES[1]);
        let near = [char(at.saturating_sub(2)), char(at - 1), char(to), char(to + 1), char(to + 2)];
        let parts = [0, 0, 1, 2, 3, 2];
        let mut sum = 0.0;
        for part in (0..PARTS).filter(|p| parts[*p] <= after) {
            let known = near.iter().enumerate().filter(|(i, _)| *i < 2 + after);
            let key = known.fold(mix(i as u64, part as u64), |h, (_, c)| mix(h, *c as u64)) as u32;
            let make =
                || frame(word, near, part, self.version.config.slots).map(|s| self.version.weights[s as usize]).sum();
            sum += *self.framed.borrow_mut().entry(key).or_insert_with(make);
        }
        sum
    }

    /// いまの点。返事の終わりまで足してあれば、選び方の点と同じになる。
    pub fn score(&self, draft: &Draft) -> f32 {
        let (v, s) = (self.version, &draft.sum);
        let mut score = v.config.net.trust * s.near / s.square.sqrt().max(1e-6);
        score += s.echo / (0.25 + 0.75 * draft.chars as f32 / v.memory.usual);
        score += s.pair / (self.asked.len() as f32 * s.paired).max(1.0).sqrt();
        score += s.when / s.timed.max(1.0).sqrt();
        if v.config.using.frame && !self.words.is_empty() {
            let found = draft.used.iter().zip(self.words).enumerate().find_map(|(i, (at, w))| at.map(|at| (i, at, w)));
            score += match found {
                None => self.weight(9, 0, 0),
                Some((i, to, w)) => FRAME * self.framed(i, w, usize::from(to), &draft.text),
            };
        }
        if v.config.using.shape {
            let size = bucket(draft.chars, &CHARS);
            score += self.weight(2, size, self.when);
            for (back, chars) in self.back.iter().enumerate() {
                score += self.weight(3, size, bucket(*chars, &CHARS) * 2 + back as u64);
            }
        }
        score
    }
}
