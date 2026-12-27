//! 手がかり。返事の候補1つについて、会話に合いそうかを表す特徴を挙げる。
//!
//! 1. 一致：候補の文字の並びが、直前の発言や、もっと前の発言に出ているか。珍しい並びほど別に数える
//! 2. 形：候補の長さと、会話のどのあたりか
//! 3. 結び付き：直前の発言の並びと、候補の並びの組
//! 4. 記憶：経験した対話から似た発言を思い出し、そのときの返事と似ているか
//! 5. 話題：会話で思い出す対話と、候補で思い出す対話が、同じか
//! 6. 受け：相手の言葉を使った返事なら、その言葉の前後が、相手の発言と返事でどう変わったか
//!
//! どれが効くかは決めておかない。重みは [`super::learn`] が経験から決める。

use super::Talk;
use rayon::prelude::*;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::ops::Range;
use unicode_normalization::UnicodeNormalization;

/// 並びの長さの上限（文字）
pub const LONGEST: usize = 4;
/// 一致した場所の種類。直前の発言、その前…の6つと、どこにもない
pub const PLACES: usize = 7;
/// 珍しさの段の数と、1段の幅（ビット）
const RARES: usize = 8;
const STEP: f32 = 2.25;
/// 発言の始まりと終わりの印
pub const EDGES: [char; 2] = ['\u{2}', '\u{3}'];
/// 経験にこの回数以上現れた並びだけを、結び付きに使う
pub const KNOWN: u32 = 3;
/// 返事の長さの段（文字）
pub const CHARS: [usize; 7] = [5, 9, 13, 18, 25, 34, 45];
/// 思い出すときの手がかりに使わない、ありふれた並び（現れた発言の数）
const COMMON: u32 = 2000;
/// 話題の向きを表す数の個数と、向きの大きさがこれより小さいほど控えめに見る量
const WIDE: usize = 128;
const FAINT: f32 = 8.0;

/// 特徴の置き場所と値
pub type Clue = (u32, f32);

/// 文字の並び1つ
#[derive(Clone, Copy)]
struct Gram {
    key: u32,
    /// 珍しさ（ビット）と、その段
    bits: f32,
    rare: u8,
    /// 経験した発言のうち、これが現れた数
    count: u32,
    len: u8,
    /// 発言の始まりか終わりにかかるか
    edge: bool,
}

/// 話題の向きと、その大きさ
type Topic = (Vec<f32>, f32);

/// 発言1つ。並びは番号の順。
pub struct Said {
    grams: Vec<Gram>,
    /// 端の印も入れた文字
    text: Vec<char>,
    chars: usize,
    size: f32,
    topic: Topic,
}

impl Said {
    /// 並びの番号と珍しさ
    pub fn bits(&self) -> impl Iterator<Item = (u32, f32)> + '_ {
        self.grams.iter().map(|g| (g.key, g.bits))
    }

    pub fn chars(&self) -> usize {
        self.chars
    }

    /// 結び付きに使う並び。長さが `most` までのものと、発言の端にかかるもの
    pub fn paired(&self, most: u8) -> Vec<u32> {
        let fits = |g: &&Gram| g.count >= KNOWN && g.len > 1 && (g.len <= most || most > 0 && g.edge);
        self.grams.iter().filter(fits).map(|g| g.key).collect()
    }
}

/// 番号はすでに散らしてあるので、そのまま使う
#[derive(Default)]
pub struct Plain(u64);

impl Hasher for Plain {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, _: &[u8]) {
        unreachable!()
    }
    fn write_u32(&mut self, n: u32) {
        self.0 = u64::from(n).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
}

pub type Keyed<T> = HashMap<u32, T, BuildHasherDefault<Plain>>;

pub fn mix(a: u64, b: u64) -> u64 {
    let x = (a ^ b.rotate_left(32)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let x = (x ^ (x >> 29)).wrapping_add(b).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^ (x >> 32)
}

/// 発言に出てくる並び。番号・長さ・端にかかるか。同じものは1つにまとめる。
type Key = (u32, u8, bool);

fn keys(text: &str) -> (Vec<Key>, Vec<char>) {
    let s: Vec<char> = [EDGES[0]].into_iter().chain(plain(text)).chain([EDGES[1]]).collect();
    let mut out: Vec<Key> = (1..=LONGEST)
        .flat_map(|n| s.windows(n))
        .map(|w| {
            let key = w.iter().fold(w.len() as u64, |h, c| mix(h, *c as u64)) as u32;
            (key, w.len() as u8, w.iter().any(|c| EDGES.contains(c)))
        })
        .filter(|k| k.1 > 1 || !k.2)
        .collect();
    out.sort_unstable();
    out.dedup();
    (out, s)
}

/// 比べやすい形にした文字
fn plain(text: &str) -> impl Iterator<Item = char> + '_ {
    text.trim().nfkc().flat_map(char::to_lowercase)
}

/// 両方に出てくる並びの、`a` での番号
fn shared<'a>(a: &'a [Gram], b: &'a [Gram]) -> impl Iterator<Item = usize> + 'a {
    let mut j = 0;
    a.iter().enumerate().filter_map(move |(i, g)| {
        while b.get(j).is_some_and(|h| h.key < g.key) {
            j += 1;
        }
        b.get(j).is_some_and(|h| h.key == g.key).then_some(i)
    })
}

fn alike(a: &Said, b: &Said) -> f32 {
    let sum: f32 = shared(&a.grams, &b.grams).map(|i| a.grams[i].bits.powi(2)).sum();
    sum / (a.size * b.size).max(1e-6)
}

/// 対話1つに割り当てる、ばらばらな向き。どの2つも、ほぼ直角になる。
fn direction(talk: usize) -> impl Iterator<Item = (usize, f32)> {
    (0..8u64).map(move |i| {
        let h = mix(mix(77, talk as u64), i);
        (h as usize % WIDE, if h >> 40 & 1 == 0 { 1.0 } else { -1.0 })
    })
}

fn sized(v: Vec<f32>) -> Topic {
    let size = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    (v, size)
}

/// 話題の近さ。向きの近さを、どちらかの話題がはっきりしないときは控えめにする。
fn near(a: &Topic, b: &Topic) -> f32 {
    a.0.iter().zip(&b.0).map(|(a, b)| a * b).sum::<f32>() / ((a.1 + FAINT) * (b.1 + FAINT))
}

/// 会話のどのあたりか。`said` は、ここまでの発言の数。
pub fn when(said: usize) -> u64 {
    bucket(said, &[3, 5, 9, 17, 24, 27, 29])
}

pub fn bucket(n: usize, edges: &[usize]) -> u64 {
    edges.iter().filter(|e| n >= **e).count() as u64
}

/// どの手がかりを使うか
#[derive(Clone, Copy, Debug)]
pub struct Use {
    pub echo: bool,
    pub shape: bool,
    /// 結び付きに使う並びの長さの上限。0なら使わず、1なら発言の端にかかる並びだけを使う。
    pub pairs: u8,
    /// 思い出す発言の数
    pub recall: usize,
    pub topic: bool,
    pub frame: bool,
}

/// 返事でそのまま使えそうな、相手の言葉
pub struct Word {
    pub text: Vec<char>,
    /// 相手の発言での、その言葉の前後と、言葉の種類
    asked: [u64; 6],
}

impl Word {
    /// `known` は、その言葉が経験に現れた数
    pub fn new(word: &str, said: &Said, kind: u64, known: usize) -> Word {
        let text: Vec<char> = plain(word).collect();
        let at = said.text.windows(text.len().max(1)).position(|w| w == text).unwrap_or(0);
        let char = |i: usize| said.text.get(i).map_or(0, |c| *c as u64);
        let (next, end) = (at + text.len(), said.text.len());
        let pair = mix(char(next), char(next + 1));
        let last = mix(char(end.saturating_sub(3)), char(end.saturating_sub(2)));
        let asked = [char(next), pair, char(at.saturating_sub(1)), last, kind, u64::from((known as u32 + 1).ilog2())];
        Word { text, asked }
    }
}

/// 受けの手がかり。返事の中の言葉の、次の3文字までと、前の2文字と、両側。`near` は言葉の前の2文字と後の3文字
pub fn frame(word: &Word, near: [char; 5], part: usize, slots: u32) -> impl Iterator<Item = u32> + '_ {
    let [p2, p1, n1, n2, n3] = near.map(|c| c as u64);
    let own = match part {
        0 => mix(p1, 0),
        1 => mix(p1, p2),
        2 => mix(n1, 0),
        3 => mix(n1, n2),
        4 => mix(mix(n1, n2), n3),
        _ => mix(mix(p1, n1), n2),
    };
    let half = mix(mix(8, part as u64), own);
    let with = move |(i, a): (usize, &u64)| (mix(mix(half, i as u64 + 1), *a) >> (64 - slots)) as u32;
    [(half >> (64 - slots)) as u32].into_iter().chain(word.asked.iter().enumerate().map(with))
}

/// 受けの手がかりの値と、部分の数
pub const FRAME: f32 = 0.3;
pub const PARTS: usize = 6;

/// 並びが現れた対話の向きの和と、足すときに掛けた重み
struct Sense {
    weight: f32,
    sum: Vec<f32>,
}

/// 経験した対話
pub struct Memory {
    pub said: Vec<Said>,
    pub talks: Vec<Range<usize>>,
    /// 並びが現れた発言の数
    count: Keyed<u32>,
    /// 並びから、それが現れて返事も残っている発言へ
    index: Keyed<Vec<u32>>,
    sense: Keyed<Sense>,
    /// 発言の長さの平均
    pub usual: f32,
    /// 経験した発言の数
    pub total: usize,
}

impl Memory {
    pub fn new(talks: &[Talk], using: Use) -> Memory {
        let texts: Vec<&String> = talks.iter().flat_map(|t| &t.text).collect();
        let found: Vec<_> = texts.par_iter().map(|t| keys(t)).collect();
        let mut m = Memory {
            said: vec![],
            talks: vec![],
            count: Keyed::default(),
            index: Keyed::default(),
            sense: Keyed::default(),
            usual: found.iter().map(|f| f.1.len() as f32 - 2.0).sum::<f32>() / found.len().max(1) as f32,
            total: found.len(),
        };
        found.iter().flat_map(|f| &f.0).for_each(|k| *m.count.entry(k.0).or_default() += 1);
        for t in talks {
            let from = m.talks.last().map_or(0, |r| r.end);
            m.talks.push(from..from + t.text.len());
        }
        m.said = found.into_par_iter().map(|(k, text)| m.said(k, text)).collect();
        if using.recall > 0 {
            m.index();
        }
        if using.topic {
            m.senses();
            let own = m.talks.par_iter().enumerate().flat_map_iter(|(t, r)| r.clone().map(move |i| (t, i)));
            let topics: Vec<Topic> = own.map(|(t, i)| m.topic(&m.said[i].grams, Some(t))).collect();
            m.said.iter_mut().zip(topics).for_each(|(s, t)| s.topic = t);
        }
        m
    }

    /// 話すのに要るものだけを持つ、経験の控え
    pub fn light(count: impl Iterator<Item = (u32, u32)>, usual: f32, total: usize, talks: usize) -> Memory {
        Memory {
            said: vec![],
            talks: vec![0..0; talks],
            count: count.collect(),
            index: Keyed::default(),
            sense: Keyed::default(),
            usual,
            total,
        }
    }

    /// 並びと、それが現れた発言の数
    pub fn counts(&self) -> impl Iterator<Item = (u32, u32)> + '_ {
        self.count.iter().map(|(k, n)| (*k, *n))
    }

    fn index(&mut self) {
        for i in self.talks.iter().flat_map(|r| r.start..r.end.saturating_sub(1)) {
            let useful = |g: &&Gram| g.len > 1 && (2..=COMMON).contains(&g.count);
            self.said[i].grams.iter().filter(useful).for_each(|g| self.index.entry(g.key).or_default().push(i as u32));
        }
    }

    /// 並びごとに、現れた対話の向きを足す。同じ対話に出やすい並びどうしは、向きが近くなる。
    fn senses(&mut self) {
        let mut places: Keyed<Vec<u32>> = Keyed::default();
        for (t, r) in self.talks.iter().enumerate() {
            for g in
                self.said[r.clone()].iter().flat_map(|s| &s.grams).filter(|g| (2..=3).contains(&g.len) && g.count > 1)
            {
                let p = places.entry(g.key).or_default();
                if p.last() != Some(&(t as u32)) {
                    p.push(t as u32);
                }
            }
        }
        let all = self.talks.len() as f32;
        let add = |(key, p): (u32, Vec<u32>)| {
            // どの対話にも出る並びほど、話題を表さない
            let weight = (all / p.len() as f32).ln() / (p.len() as f32).sqrt();
            let mut sum = vec![0.0; WIDE];
            p.iter().flat_map(|t| direction(*t as usize)).for_each(|(at, x)| sum[at] += x * weight);
            (key, Sense { weight, sum })
        };
        let few = (all / 8.0) as usize;
        self.sense = places.into_par_iter().filter(|(_, p)| (2..=few).contains(&p.len())).map(add).collect();
    }

    /// 話題の向き。`own` を渡すと、その対話自身の分を除く（経験した対話で学ぶとき、答えを見たことにならないように）。
    fn topic(&self, grams: &[Gram], own: Option<usize>) -> Topic {
        let mut sum = vec![0.0f32; WIDE];
        let mut weight = 0.0;
        for s in grams.iter().filter_map(|g| self.sense.get(&g.key)) {
            sum.iter_mut().zip(&s.sum).for_each(|(a, b)| *a += b);
            weight += s.weight;
        }
        own.into_iter().flat_map(direction).for_each(|(at, x)| sum[at] -= x * weight);
        sized(sum)
    }

    /// 並びが現れた発言の数と、珍しさ（ビット）と、その段
    pub fn rarity(&self, key: u32) -> (u32, f32, u8) {
        let count = self.count.get(&key).copied().unwrap_or(0);
        let bits = ((self.total as f32 + 1.0) / (count as f32 + 0.5)).log2().max(0.0);
        (count, bits, ((bits / STEP) as usize).min(RARES - 1) as u8)
    }

    fn said(&self, keys: Vec<Key>, text: Vec<char>) -> Said {
        let gram = |(key, len, edge): Key| {
            let (count, bits, rare) = self.rarity(key);
            Gram { key, bits, rare, count, len, edge }
        };
        let grams: Vec<Gram> = keys.into_iter().map(gram).collect();
        let size = grams.iter().map(|g| g.bits * g.bits).sum::<f32>().sqrt();
        Said { grams, chars: text.len() - 2, text, size, topic: (vec![], 0.0) }
    }

    /// 長さが `long` までで、`least` 個以上の発言に現れた並び
    pub fn known(&self, long: u8, least: u32) -> Vec<u32> {
        let fits = |g: &&Gram| g.len <= long && g.count >= least;
        let mut out: Vec<u32> = self.said.iter().flat_map(|s| &s.grams).filter(fits).map(|g| g.key).collect();
        out.sort_unstable();
        out.dedup();
        out
    }

    /// 経験にない発言を聞く
    pub fn hear(&self, text: &str) -> Said {
        let (k, text) = keys(text);
        let mut s = self.said(k, text);
        s.topic = self.topic(&s.grams, None);
        s
    }

    /// 似た発言を、似ている順に思い出す。`skip` の範囲（いまの対話自身）は除く。
    pub fn recall(&self, to: &Said, most: usize, skip: &Range<usize>, sums: &mut Vec<f32>) -> Vec<(u32, f32)> {
        if most == 0 {
            return vec![];
        }
        sums.resize(self.said.len(), 0.0);
        let mut hit: Vec<u32> = Vec::new();
        for g in &to.grams {
            for i in self.index.get(&g.key).into_iter().flatten().filter(|i| !skip.contains(&(**i as usize))) {
                if sums[*i as usize] == 0.0 {
                    hit.push(*i);
                }
                sums[*i as usize] += g.bits * g.bits;
            }
        }
        let score = |i: u32| (i, sums[i as usize] / (to.size * self.said[i as usize].size).max(1e-6));
        let mut out: Vec<(u32, f32)> = hit.iter().map(|i| score(*i)).collect();
        hit.iter().for_each(|i| sums[*i as usize] = 0.0);
        let order = |a: &(u32, f32), b: &(u32, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
        if out.len() > most {
            out.select_nth_unstable_by(most, order);
            out.truncate(most);
        }
        out.sort_unstable_by(order);
        out
    }
}

/// 返事を待っている場面
pub struct Scene<'a> {
    memory: &'a Memory,
    /// ここまでの発言。最後が、返事をする相手の発言。
    context: &'a [&'a Said],
    like: &'a [(u32, f32)],
    /// 直前の発言の、返事で使えそうな言葉。長い順
    words: &'a [Word],
    using: Use,
    /// 重みの置き場所の数（2の何乗か）
    slots: u32,
    /// 相手の発言にある、結び付きに使う並び
    asked: Vec<u32>,
    /// 会話全体の話題。新しい発言ほど重く見る。
    topic: Topic,
}

/// 候補1つの特徴。結び付きは数が多いので、使うときに組にする。
pub struct View {
    clues: Vec<Clue>,
    own: Vec<u32>,
}

pub fn slot(kind: u64, a: u64, b: u64, slots: u32) -> u32 {
    (mix(mix(kind, a), b) >> (64 - slots)) as u32
}

impl<'a> Scene<'a> {
    pub fn new(
        memory: &'a Memory,
        context: &'a [&'a Said],
        like: &'a [(u32, f32)],
        words: &'a [Word],
        using: Use,
        slots: u32,
    ) -> Self {
        let mut s = Scene { memory, context, like, words, using, slots, asked: vec![], topic: (vec![], 0.0) };
        s.asked = context.last().map(|l| l.paired(using.pairs)).unwrap_or_default();
        if using.topic {
            let mut sum = vec![0.0f32; WIDE];
            for said in context {
                sum.iter_mut().zip(&said.topic.0).for_each(|(a, b)| *a = *a * 0.8 + b);
            }
            s.topic = sized(sum);
        }
        s
    }

    fn slot(&self, kind: u64, a: u64, b: u64) -> u32 {
        slot(kind, a, b, self.slots)
    }

    pub fn view(&self, reply: &Said) -> View {
        let mut clues = Vec::new();
        if self.using.echo {
            for (place, t) in self.echo(reply).iter().enumerate() {
                for (len, t) in t.iter().enumerate() {
                    for (rare, n) in t.iter().enumerate().filter(|(_, n)| **n > 0.0) {
                        clues.push((self.slot(1, (place * LONGEST + len) as u64, rare as u64), *n));
                    }
                }
            }
        }
        if self.using.shape {
            self.shape(reply, &mut clues);
        }
        let mut say = |kind: u64, values: &[f32]| {
            clues.extend(values.iter().enumerate().map(|(k, v)| (self.slot(kind, k as u64, 0), *v)));
        };
        if !self.like.is_empty() {
            say(5, &self.memory(reply));
        }
        if self.using.topic {
            say(7, &self.topics(reply));
        }
        if self.using.frame && !self.words.is_empty() {
            let found = |w: &'a Word| reply.text.windows(w.text.len()).position(|t| t == w.text).map(|at| (w, at));
            match self.words.iter().find_map(found) {
                None => clues.push((self.slot(9, 0, 0), 1.0)),
                Some((w, at)) => {
                    let char = |i: usize| reply.text.get(i).copied().unwrap_or(EDGES[1]);
                    let to = at + w.text.len();
                    let near = [char(at.saturating_sub(2)), char(at - 1), char(to), char(to + 1), char(to + 2)];
                    clues.extend((0..PARTS).flat_map(|p| frame(w, near, p, self.slots)).map(|s| (s, FRAME)));
                }
            }
        }
        View { clues, own: reply.paired(self.using.pairs) }
    }

    /// 候補の特徴を1つずつ渡す
    pub fn each(&self, view: &View, mut to: impl FnMut(u32, f32)) {
        view.clues.iter().for_each(|(s, v)| to(*s, *v));
        let value = 1.0 / ((self.asked.len() * view.own.len()).max(1) as f32).sqrt();
        for a in &self.asked {
            let half = mix(6, u64::from(*a));
            view.own.iter().for_each(|b| to((mix(half, u64::from(*b)) >> (64 - self.slots)) as u32, value));
        }
    }

    /// 一致。直前の発言、自分の前の発言、その前…の6通りと、どこにも出ていない並びを、長さと珍しさで分けて数える。
    fn echo(&self, reply: &Said) -> [[[f32; RARES]; LONGEST]; PLACES] {
        let mut seen = vec![0u8; reply.grams.len()];
        for (back, said) in self.context.iter().rev().enumerate() {
            let place = if back < 4 { back } else { 4 + back % 2 };
            shared(&reply.grams, &said.grams).for_each(|i| seen[i] |= 1 << place);
        }
        // 長い候補ほど偶然に一致しやすいので、長さで割り引く
        let one = 1.0 / (0.25 + 0.75 * reply.chars as f32 / self.memory.usual);
        let mut tally = [[[0.0; RARES]; LONGEST]; PLACES];
        for (g, s) in reply.grams.iter().zip(seen) {
            let places = if s == 0 { 1 << (PLACES - 1) } else { s };
            for (_, t) in tally.iter_mut().enumerate().filter(|(p, _)| places >> p & 1 == 1) {
                t[g.len as usize - 1][g.rare as usize] += one;
            }
        }
        tally
    }

    /// 形。候補の長さと、会話のどのあたりか、前の発言の長さとの組。候補の並びと、会話のどのあたりかの組。
    fn shape(&self, reply: &Said, out: &mut Vec<Clue>) {
        let size = bucket(reply.chars, &CHARS);
        let when = when(self.context.len());
        out.push((self.slot(2, size, when), 1.0));
        for (back, said) in self.context.iter().rev().take(2).enumerate() {
            out.push((self.slot(3, size, bucket(said.chars, &CHARS) * 2 + back as u64), 1.0));
        }
        let own = || reply.grams.iter().filter(|g| g.count >= KNOWN && (2..=3).contains(&g.len));
        let value = 1.0 / (own().count().max(1) as f32).sqrt();
        out.extend(own().map(|g| (self.slot(4, when, u64::from(g.key)), value)));
    }

    /// 記憶。思い出した発言への返事と、どれだけ似ているか。似ている順に1つ・4つ・16個・全部の平均と、最も似たもの。
    fn memory(&self, reply: &Said) -> [f32; 5] {
        let near: Vec<(f32, f32)> =
            self.like.iter().map(|(i, s)| (*s, alike(reply, &self.memory.said[*i as usize + 1]))).collect();
        let mean = |most: usize| {
            let some = &near[..most.min(near.len())];
            some.iter().map(|(s, a)| s * a).sum::<f32>() / some.iter().map(|n| n.0).sum::<f32>().max(1e-6)
        };
        let best = near.iter().map(|(s, a)| s.sqrt() * a).fold(0.0, f32::max);
        [mean(1) * 10.0, mean(4) * 10.0, mean(16) * 10.0, mean(usize::MAX) * 10.0, best * 4.0]
    }

    /// 話題。会話全体、直前の発言、自分の前の発言との近さ。
    fn topics(&self, reply: &Said) -> [f32; 3] {
        let back = |n: usize| self.context.iter().rev().nth(n).map(|s| &s.topic);
        [Some(&self.topic), back(0), back(1)].map(|t| t.map_or(0.0, |t| near(t, &reply.topic)) * 5.0)
    }

    /// 数で表せる手がかりを1列に並べる。比べる相手の網に、onjel と同じ手がかりを渡すのに使う。
    pub fn numbers(&self, reply: &Said) -> Vec<f32> {
        let chars = |s: Option<&Said>| s.map_or(0.0, |s| s.chars as f32 / 20.0);
        let mut back = self.context.iter().rev().copied();
        let mut out: Vec<f32> = self.echo(reply).into_iter().flatten().flatten().collect();
        out.extend(self.memory(reply));
        out.extend(self.topics(reply));
        out.extend([chars(Some(reply)), chars(back.next()), chars(back.next()), self.context.len() as f32 / 10.0]);
        out
    }

    /// 経験がないときに一致へ置いておく重み。珍しい並びの一致ほど、ありそうだとみなす。
    pub fn first(slots: u32, scale: f32) -> impl Iterator<Item = Clue> {
        let all =
            (0..6u64).flat_map(|p| (1..LONGEST as u64).flat_map(move |l| (0..RARES as u64).map(move |r| (p, l, r))));
        all.map(move |(place, len, rare)| {
            (slot(1, place * LONGEST as u64 + len, rare, slots), scale * rare as f32 / (1.0 + place as f32))
        })
    }
}
