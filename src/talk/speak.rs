//! 返事を作る。
//!
//! 経験した発言に何人もが使った言い回しを、1文字ずつつないでいく。どの続け方がよいかは、その言い回しの出やすさと、
//! 会話に合うか（[`super::draft`]）の両方で決める。1人しか使っていない言い回しは使わないので、
//! 誰かの返事の丸写しにはならない。
//!
//! 相手の言葉をそのまま返すところは、穴として覚える。「猫を飼っています → 猫いいですね」からは「◯いいですね」。

use super::Talk;
use super::clue::{Said, Word};
use super::draft::{Draft, Judge, MOST};
use super::learn::{self, GREETING, Spot, Study, Version};
use crate::rng::Rng;
use rayon::prelude::*;
use std::cell::OnceCell;
use std::collections::{HashMap, HashSet};
use std::ops::Range;
use std::rc::Rc;
use unicode_normalization::UnicodeNormalization;

/// 発言の始まりと終わり
const START: char = '\u{2}';
const END: char = '\u{3}';
/// 相手の言葉が入る穴。入る言葉の文字の種類で分ける（漢字1字、漢字、カタカナ、そのほか）
const HOLES: [char; 4] = ['\u{E000}', '\u{E001}', '\u{E002}', '\u{E003}'];
/// 続く文字を見込むのに見る、前の文字の数の上限
const LOOK: usize = 11;
/// 並べ替えるときに見る文字の数
const DEEP: usize = 16;

#[derive(Clone, Debug)]
pub struct Config {
    /// 続けて並ぶこの数の文字は、`people` 人以上が使ったものに限る
    pub window: usize,
    pub people: usize,
    /// 言い回しの出やすさを、会話に合うかに比べてどれだけ重く見るか
    pub usual: f32,
    /// 前の文字を短く見た見込みを、どれだけ混ぜるか
    pub blur: f32,
    /// 同時に育てる書きかけの数
    pub beam: usize,
    /// 返事の長さの上限（文字）
    pub most: usize,
}

impl Default for Config {
    fn default() -> Self {
        Config { window: 8, people: 3, usual: 0.5, blur: 3.0, beam: 200, most: 60 }
    }
}

type Span = Range<u32>;

/// 経験した言い回し
pub struct Phrases {
    /// 発言を1列に並べた文字と、それを話した人
    text: Vec<char>,
    who: Vec<u16>,
    /// `text` の位置を、そこから始まる並びの順に並べたもの
    order: Vec<u32>,
    /// 発言の始まる位置
    starts: Vec<u32>,
    /// 語の後に続きやすい文字の割合。カタカナの続きの後に来る文字から数える
    after: HashMap<char, f32>,
}

/// 見た目を揃える
pub fn tidy(text: &str) -> String {
    let s: String = text.nfkc().filter(|c| !c.is_control() && !HOLES.contains(c)).collect();
    s.trim().replace("...", "…").replace('!', "！").replace('?', "？").replace('~', "〜")
}

/// 文字の種類。漢字、カタカナ、英数字、そのほか
fn kind(c: char) -> u8 {
    match c {
        '\u{4E00}'..='\u{9FFF}' | '々' => 1,
        '\u{30A1}'..='\u{30FA}' | 'ー' => 2,
        c if c.is_ascii_alphanumeric() => 3,
        _ => 0,
    }
}

/// 言葉が入る穴
fn hole(word: &str) -> char {
    let kinds: Vec<u8> = word.chars().map(kind).collect();
    match kinds.as_slice() {
        [1] => HOLES[0],
        k if k.iter().all(|k| *k < 2) => HOLES[1],
        k if k.iter().all(|k| *k == 2) => HOLES[2],
        _ => HOLES[3],
    }
}

/// よく出る並びが、語として切れているか。調べたものを控える
#[derive(Default)]
pub struct Ends(HashMap<String, Option<bool>>);

impl Phrases {
    pub fn new(talks: &[Talk]) -> Phrases {
        let mut people: HashMap<&str, u16> = HashMap::new();
        let mut lines: Vec<(u16, String)> = vec![];
        let mut asked: Vec<String> = vec![];
        for t in talks {
            let said: Vec<String> = t.text.iter().map(|s| tidy(s)).collect();
            // 最初の挨拶は、選び方の学習でも除いてある
            for i in GREETING..said.len() {
                let next = people.len() as u16;
                let who =
                    t.who.get(i % 2).map_or(t.id as u16 * 2 + (i % 2) as u16, |w| *people.entry(w).or_insert(next));
                lines.push((who, said[i].clone()));
                asked.push(said[i - 1].clone());
            }
        }
        let plain = Phrases::of(&lines);
        let holed = |ends: &mut Ends, ((who, reply), asked): (&(u16, String), &String)| {
            // 前後に同じ種類の文字や丁寧の「お」「ご」が付いたところは、別の言葉の一部かもしれないので、穴にしない
            let clean = |w: &str| {
                let (first, end) = (w.chars().next().map(kind), w.chars().last().map(kind));
                reply.match_indices(w).all(|(i, _)| {
                    let (before, after) = (reply[..i].chars().last(), reply[i + w.len()..].chars().next());
                    before.is_none_or(|c| Some(kind(c)) != first && c != 'お' && c != 'ご')
                        && after.is_none_or(|c| Some(kind(c)) != end)
                })
            };
            let word = plain.words(asked, ends).into_iter().find(|w| reply.contains(w.as_str()))?;
            clean(&word).then(|| (*who, reply.replace(&word, &hole(&word).to_string())))
        };
        let holed: Vec<Option<(u16, String)>> = lines.par_iter().zip(&asked).map_init(Ends::default, holed).collect();
        let holed: Vec<(u16, String)> = holed.into_iter().flatten().collect();
        lines.extend(holed);
        Phrases::of(&lines)
    }

    /// 話した人と発言。[`Phrases::of`] に渡すと元に戻る
    pub fn lines(&self) -> Vec<(u16, String)> {
        let mut out = vec![];
        let mut from = 0;
        for (i, _) in self.text[..self.who.len()].iter().enumerate().filter(|(_, c)| **c == END) {
            out.push((self.who[i], self.text[from + 1..i].iter().collect()));
            from = i + 1;
        }
        out
    }

    pub fn of(lines: &[(u16, String)]) -> Phrases {
        let (mut text, mut who, mut starts) = (vec![], vec![], vec![]);
        for (w, s) in lines {
            starts.push(text.len() as u32);
            text.extend([START].into_iter().chain(s.chars()).chain([END]));
            who.resize(text.len(), *w);
        }
        let mut order: Vec<u32> = (0..text.len() as u32).collect();
        text.extend([END; DEEP]);
        let key = |i: &u32| &text[*i as usize..*i as usize + DEEP];
        order.par_sort_unstable_by(|a, b| key(a).cmp(key(b)).then(a.cmp(b)));
        let mut after: HashMap<char, f32> = HashMap::new();
        for w in text.windows(2).filter(|w| kind(w[0]) == 2 && kind(w[1]) != 2) {
            *after.entry(w[1]).or_default() += 1.0;
        }
        let size = after.values().map(|x| x * x).sum::<f32>().sqrt().max(1.0);
        after.values_mut().for_each(|x| *x /= size);
        Phrases { text, who, order, starts, after }
    }

    fn all(&self) -> Span {
        0..self.order.len() as u32
    }

    /// `r` の並びのうち、`deep` 文字目が `c` のもの
    fn narrow(&self, r: &Span, deep: usize, c: char) -> Span {
        let some = &self.order[r.start as usize..r.end as usize];
        let at = |i: &u32| self.text[*i as usize + deep];
        let from = some.partition_point(|i| at(i) < c);
        let to = from + some[from..].partition_point(|i| at(i) == c);
        r.start + from as u32..r.start + to as u32
    }

    fn find(&self, s: &str) -> Span {
        s.chars().take(DEEP).enumerate().fold(self.all(), |r, (i, c)| self.narrow(&r, i, c))
    }

    /// `r` の並びの、`deep` 文字目に来る文字と、その並び
    fn next(&self, r: &Span, deep: usize) -> Vec<(char, Span)> {
        let mut out = vec![];
        let mut from = r.start;
        while from < r.end {
            let c = self.text[self.order[from as usize] as usize + deep];
            let some = &self.order[from as usize..r.end as usize];
            let to = from + some.partition_point(|i| self.text[*i as usize + deep] == c) as u32;
            out.push((c, from..to));
            from = to;
        }
        out
    }

    /// `n` 人以上が使ったか
    fn shared(&self, r: &Span, n: usize) -> bool {
        let mut seen: Vec<u16> = Vec::with_capacity(n);
        for i in &self.order[r.start as usize..r.end as usize] {
            let w = self.who[*i as usize];
            if !seen.contains(&w) {
                seen.push(w);
                if seen.len() >= n {
                    return true;
                }
            }
        }
        false
    }

    /// 語の始まりとみなせる場所に出た並びの、すぐ後の文字ごとの数。同じ種類の文字が前に続くところは、語の途中かもしれないので除く
    fn followed(&self, s: &str) -> HashMap<char, f32> {
        const MANY: usize = 2000;
        let r = self.find(s);
        let (first, long) = (s.chars().next().map_or(0, kind), s.chars().count());
        let mut out = HashMap::new();
        for i in self.order[r.start as usize..r.end as usize].iter().step_by(r.len().div_ceil(MANY).max(1)) {
            let i = *i as usize;
            if i == 0 || first == 0 || kind(self.text[i - 1]) != first {
                *out.entry(self.text[i + long]).or_default() += 1.0;
            }
        }
        out
    }

    /// 語として切れているか。よく出る並びなら後に続く文字の散らばり方で、珍しい並びならすぐ後の文字で見る
    fn closed(&self, s: &str, next: char, ends: &mut Ends) -> bool {
        self.known(s, ends).unwrap_or_else(|| {
            next == END || !next.is_alphanumeric() || self.after.get(&next).is_some_and(|x| *x > 0.03)
        })
    }

    /// よく出る並びなら、語として切れているか
    fn known(&self, s: &str, ends: &mut Ends) -> Option<bool> {
        if let Some(known) = ends.0.get(s) {
            return *known;
        }
        let found = self.followed(s);
        let known = (found.values().sum::<f32>() >= 8.0).then(|| {
            let size = found.values().map(|x| x * x).sum::<f32>().sqrt();
            found.iter().map(|(c, n)| n * self.after.get(c).copied().unwrap_or(0.0)).sum::<f32>() / size > 0.4
        });
        ends.0.insert(s.to_string(), known);
        known
    }

    /// 並びの終わりが、語の切れ目か。全体が珍しいときは、終わりの、よく出る部分で見る
    fn ends(&self, s: &[char], next: char, ends: &mut Ends) -> bool {
        let known = (0..s.len()).find_map(|i| self.known(&s[i..].iter().collect::<String>(), ends));
        known.unwrap_or_else(|| self.closed(&s.iter().collect::<String>(), next, ends))
    }

    /// 返事でそのまま使えそうな、相手の言葉。長い順
    pub fn words(&self, said: &str, ends: &mut Ends) -> Vec<String> {
        let s: Vec<char> = said.chars().chain([END]).collect();
        let text = |r: Range<usize>| s[r].iter().collect::<String>();
        let mut out: Vec<String> = vec![];
        let mut from = 0;
        while from < s.len() {
            // ひらがなの後の「ー」は、語の始まりではない
            if kind(s[from]) == 0 || s[from] == 'ー' {
                from += 1;
                continue;
            }
            let to = from + s[from..].iter().take_while(|c| kind(**c) != 0).count();
            for i in from..to {
                if i > from && kind(s[i - 1]) == kind(s[i]) && !self.closed(&text(from..i), s[i], ends) {
                    continue;
                }
                for j in (i + 1..=to.min(i + DEEP - 2)).rev().collect::<Vec<_>>() {
                    if !self.ends(&s[i..j], s[j], ends) {
                        continue;
                    }
                    // いつも前に同じ字が付くなら、それも語の一部とみなす（お腹、ご飯）
                    let own = self.find(&text(i..j)).len();
                    let wide =
                        i > 0 && kind(s[i - 1]) == 0 && own >= 8 && self.find(&text(i - 1..j)).len() * 10 > own * 6;
                    out.push(text(i - usize::from(wide)..j));
                }
            }
            from = to;
        }
        out.retain(|w| !w.chars().all(|c| c.is_ascii_digit()));
        let mut seen = HashSet::new();
        out.retain(|w| seen.insert(w.clone()));
        out.sort_by_key(|w| std::cmp::Reverse(w.chars().count()));
        out.truncate(MOST);
        out
    }

    /// 同じ言葉を含む発言を、偏りなく `most` 個まで選ぶ。初めの `lines` 個の発言の中の番号で返す
    fn same(&self, words: &[String], most: usize, lines: usize, mut rng: Rng) -> Vec<usize> {
        let mut out: Vec<usize> = vec![];
        for r in words.iter().map(|w| self.find(w)).filter(|r| !r.is_empty()) {
            for _ in 0..most.div_ceil(words.len()) {
                let at = self.order[r.start as usize + rng.below(r.len())];
                let line = self.starts.partition_point(|s| *s <= at) - 1;
                if line < lines && !out.contains(&line) {
                    out.push(line);
                }
            }
        }
        out.truncate(most);
        out
    }

    /// 相手の言葉に、受けの手がかりに要ることを添える
    fn held(&self, words: &[String], said: &Said) -> Vec<Word> {
        words.iter().map(|w| Word::new(w, said, u64::from(u32::from(hole(w))), self.find(w).len())).collect()
    }
}

/// ある並びの後に続く文字と、続けた並び（文字の順）
struct Next {
    all: Vec<(char, Span)>,
    /// 何人もが使った続き方の番号
    best: OnceCell<Vec<usize>>,
}

impl Next {
    fn get(&self, c: char) -> Option<&Span> {
        self.all.binary_search_by_key(&c, |x| x.0).ok().map(|i| &self.all[i].1)
    }

    fn best(&self, p: &Phrases, people: usize) -> &[usize] {
        self.best.get_or_init(|| (0..self.all.len()).filter(|i| p.shared(&self.all[*i].1, people)).collect())
    }
}

/// 調べた続き方の控え。会話が変わっても使える。言い回しと `Config::people` が変わったら、作り直す
#[derive(Default)]
pub struct Look {
    next: HashMap<(u32, u32, u8), Rc<Next>>,
    ends: Ends,
}

impl Look {
    fn next(&mut self, p: &Phrases, r: &Span, deep: usize) -> Rc<Next> {
        let make = || {
            let all = p.next(r, deep);
            Rc::new(Next { all, best: OnceCell::new() })
        };
        self.next.entry((r.start, r.end, deep as u8)).or_insert_with(make).clone()
    }
}

/// 書きかけの返事
struct Path {
    /// `next[n]` は、終わりの `n` 文字の後の続き方。相手の言葉が入ったところは、穴を1文字と数える
    next: Vec<Rc<Next>>,
    out: String,
    long: usize,
    /// 言い回しの出やすさ（自然対数）
    usual: f32,
    draft: Draft,
    word: Option<usize>,
}

/// 書きかけに1文字足した案
struct Step {
    from: usize,
    c: char,
    word: Option<usize>,
    usual: f32,
    score: f32,
}

/// 返事の案
#[derive(Clone, Debug)]
pub struct Reply {
    pub text: String,
    pub score: f32,
    pub usual: f32,
}

/// 会話の続きの返事を、よい順に挙げる。`last` は、返事をする相手の発言
fn say(v: &Version, p: &Phrases, said: &[&Said], last: &str, config: &Config, look: &mut Look) -> Vec<Reply> {
    if look.next.len() > 100_000 {
        look.next.clear();
    }
    let words = p.words(&tidy(last), &mut look.ends);
    let held = said.last().map(|s| p.held(&words, s)).unwrap_or_default();
    let judge = Judge::new(v, said, &held);
    let words: Vec<(char, String)> = words.into_iter().map(|w| (hole(&w), w)).collect();
    let first = p.narrow(&p.all(), 0, START);
    let next = vec![look.next(p, &p.all(), 0), look.next(p, &first, 1)];
    let mut paths = vec![Path { next, out: String::new(), long: 1, usual: 0.0, draft: judge.start(), word: None }];
    let mut done: Vec<Reply> = vec![];
    for _ in 0..config.most {
        let mut steps: Vec<Step> = vec![];
        for (from, path) in paths.iter_mut().enumerate() {
            let deep = path.long.min(config.window - 1).min(path.next.len() - 1);
            for i in path.next[deep].best(p, config.people) {
                let c = path.next[deep].all[*i].0;
                let fits = |w: &usize| words[*w].0 == c && path.word.is_none_or(|own| own == *w);
                let fill: Vec<Option<usize>> =
                    if HOLES.contains(&c) { (0..words.len()).filter(fits).map(Some).collect() } else { vec![None] };
                if fill.is_empty() {
                    continue;
                }
                // 前の文字を短く見た見込みから順に、長く見た見込みへ寄せていく
                let chance = path.next.iter().fold(1e-4, |chance, n| {
                    let all = n.all.last().unwrap().1.end - n.all[0].1.start;
                    (n.get(c).map_or(0, |r| r.len()) as f32 + config.blur * chance) / (all as f32 + config.blur)
                });
                for word in fill {
                    let same = word.map_or(0.0, |_| if path.word.is_none() { (words.len() as f32).ln() } else { 0.0 });
                    let usual = path.usual + chance.ln() - same;
                    let score = match word {
                        Some(w) => judge.peek(&mut path.draft, words[w].1.chars().map(Some)),
                        None => judge.peek(&mut path.draft, [(c != END).then_some(c)].into_iter()),
                    };
                    let score = config.usual * usual + score;
                    if c == END {
                        done.push(Reply { text: path.out.clone(), score, usual });
                    } else {
                        steps.push(Step { from, c, word, usual, score });
                    }
                }
            }
        }
        let order =
            |a: &Step, b: &Step| b.score.total_cmp(&a.score).then((a.from, a.c, a.word).cmp(&(b.from, b.c, b.word)));
        if steps.len() > config.beam {
            steps.select_nth_unstable_by(config.beam, order);
            steps.truncate(config.beam);
        }
        steps.sort_unstable_by(order);
        let grow = |s: &Step| {
            let path = &paths[s.from];
            let (mut out, mut draft) = (path.out.clone(), path.draft.clone());
            match s.word {
                Some(w) => out.push_str(&words[w].1),
                None => out.push(s.c),
            }
            out[path.out.len()..].chars().for_each(|c| judge.push(&mut draft, Some(c)));
            let mut next = vec![path.next[0].clone()];
            for (n, r) in path.next.iter().take(LOOK).map_while(|n| n.get(s.c)).enumerate() {
                next.push(look.next(p, r, n + 1));
            }
            Path { next, out, long: path.long + 1, usual: s.usual, draft, word: s.word.or(path.word) }
        };
        paths = steps.iter().map(grow).collect();
        if paths.is_empty() {
            break;
        }
    }
    done.sort_unstable_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.text.cmp(&b.text)));
    let mut seen = HashSet::new();
    done.retain(|r| seen.insert(r.text.clone()));
    done
}

/// 話し始めの挨拶。経験した対話はどれも挨拶から始まるので、話しかけられたときも同じ形にそろえる
pub const HELLO: [&str; 2] = ["こんにちは。", "こんにちは。よろしくお願いします。"];

/// 自分で返事を作ってみて、本物と見分けることから学ぶ、その量
#[derive(Clone, Debug)]
pub struct Practice {
    /// 繰り返す回数、1回に返事を作ってみる場面の数、1つの場面で比べる返事の数
    pub rounds: usize,
    pub spots: usize,
    pub each: usize,
    /// 1つの場面で見分ける、同じ言葉を含む別の会話の発言の数
    pub akin: usize,
    /// 話し始めの場面の割合。経験を見直すときと、返事を作ってみるとき
    pub short: [f32; 2],
    /// 練習を始めるときに、重みの動きにくさをどれだけ残すか
    pub keep: f32,
    pub config: Config,
}

impl Default for Practice {
    fn default() -> Self {
        let config = Config { beam: 40, ..Config::default() };
        Practice { rounds: 10, spots: 4000, each: 5, akin: 4, short: [0.25, 0.5], keep: 0.05, config }
    }
}

pub struct Voice {
    pub version: Version,
    pub phrases: Phrases,
}

/// 最後の文だけにする。相手の発言が長くても、返事はたいてい最後の文に向けたものなので
fn last(text: &str) -> &str {
    const STOPS: [char; 9] = ['。', '！', '？', '!', '?', '♪', '…', '\n', '\r'];
    let body = text.trim_end_matches(|c: char| !c.is_alphanumeric());
    let from = body.char_indices().rev().find(|(_, c)| STOPS.contains(c)).map_or(0, |(i, c)| i + c.len_utf8());
    text[from..].trim()
}

impl Voice {
    /// 対話から、返事の選び方と言い回しを学ぶ。
    ///
    /// 経験を見直した後、経験した会話の途中から自分でも返事を作ってみて、それを本物と見分けられるように学ぶ。
    /// これを繰り返す。本物どうししか見分けたことがないと、自分の作る変な返事を、変だと気づけない。
    /// 思い出しと話題の手がかりは、書きかけの返事に点を付けられないので使わない。
    /// `tell` には、進み具合を渡す。
    pub fn learn(
        talks: &[Talk],
        config: &learn::Config,
        practice: &Practice,
        seed: u64,
        mut tell: impl FnMut(&str),
    ) -> Voice {
        let mut config = config.clone();
        (config.using.recall, config.using.topic, config.using.frame) = (0, false, true);
        let (mut study, phrases) = rayon::join(|| Study::new(talks, &config, seed), || Phrases::new(talks));
        let texts: Vec<&str> = talks.iter().flat_map(|t| &t.text).map(String::as_str).collect();
        let ends: Vec<&str> = texts.iter().map(|t| last(t)).collect();
        let own: Vec<usize> = talks_from(&study.version);
        // 発言、挨拶、最後の文の順に、返事で使えそうな言葉を挙げておく
        let all: Vec<&str> = texts.iter().chain(&HELLO).chain(&ends).copied().collect();
        let words: Vec<Vec<String>> =
            all.par_iter().map_init(Ends::default, |ends, t| phrases.words(&tidy(t), ends)).collect();
        study.open(&HELLO, &ends);
        let held = |(i, w): (usize, &Vec<String>)| phrases.held(w, &study.version.memory.said[i]);
        let held: Vec<Vec<Word>> = words.par_iter().enumerate().map(held).collect();
        let akin = |(i, w): (usize, &Vec<String>)| {
            let rng = Rng::new(seed ^ 0x616b696e ^ ((i as u64) << 20));
            phrases.same(w, practice.akin, own.len(), rng).iter().map(|n| own[*n]).collect()
        };
        study.akin = words.par_iter().enumerate().map(akin).collect();
        study.words = held;
        study.short = practice.short[0];
        for epoch in 0..config.epochs.max(config.net.epochs) {
            if epoch < config.epochs {
                study.weights();
            }
            if epoch < config.net.epochs {
                study.net();
            }
        }
        tell("経験を見直し終えました。返事を作る練習をします");
        study.loosen(practice.keep);
        let mut rng = Rng::new(seed ^ 0x7072616374);
        let mut spots = own.clone();
        rng.shuffle(&mut spots);
        for some in spots.chunks(practice.spots.max(1)).take(practice.rounds) {
            let some: Vec<Spot> = some
                .iter()
                .map(|at| Spot { at: *at, short: rng.below(1000) < (practice.short[1] * 1000.0) as usize })
                .collect();
            let attempt = |look: &mut Look, spot: &Spot| {
                let v = &study.version;
                let context: Vec<&Said> = study.context(*spot).iter().map(|i| &v.memory.said[*i]).collect();
                let last = if spot.short { ends[spot.at - 1] } else { texts[spot.at - 1] };
                let made = say(v, &phrases, &context, last, &practice.config, look);
                pick(made, texts[spot.at], practice.each, Rng::new(seed ^ (spot.at as u64) << 8))
            };
            let made: Vec<Vec<String>> =
                some.par_iter().with_min_len(practice.spots / 64).map_init(Look::default, attempt).collect();
            let mean = |all: &mut dyn Iterator<Item = &str>| {
                let long: Vec<usize> = all.map(|t| tidy(t).chars().count()).collect();
                long.iter().sum::<usize>() as f32 / long.len().max(1) as f32
            };
            tell(&format!(
                "作った返事の長さ {:.1}文字（本物 {:.1}）、違う返事 {}/{}",
                mean(&mut made.iter().filter_map(|m| m.first()).map(String::as_str)),
                mean(&mut some.iter().map(|s| texts[s.at])),
                made.iter().filter_map(|m| m.first()).collect::<HashSet<_>>().len(),
                made.len(),
            ));
            some.iter().zip(&made).for_each(|(spot, made)| study.tried(*spot, made));
            const TRUSTS: [f32; 5] = [0.0, 0.15, 0.25, 0.4, 0.7];
            let fresh = study.gauge(some.len(), &TRUSTS);
            let fresh: Vec<String> = TRUSTS.iter().zip(fresh).map(|(t, r)| format!("{t}:{:.1}", 100.0 * r)).collect();
            let right = study.practice();
            tell(&format!(
                "初めての返事と本物を見分けた割合（網を足す強さごと） {}、これまでの全部で {:.1}",
                fresh.join(" "),
                100.0 * right
            ));
        }
        Voice { version: study.version, phrases }
    }

    /// 会話の続きの返事を、よい順に挙げる
    pub fn say(&self, context: &[String], config: &Config, look: &mut Look) -> Vec<Reply> {
        let said: Vec<Said> = context.iter().map(|t| self.version.memory.hear(t)).collect();
        let last = context.last().map_or("", String::as_str);
        say(&self.version, &self.phrases, &said.iter().collect::<Vec<_>>(), last, config, look)
    }

    /// 候補ごとの点。高いほど、ありそうな返事
    pub fn weigh(&self, context: &[String], choices: &[String]) -> Vec<f32> {
        let said: Vec<Said> = context.iter().map(|t| self.version.memory.hear(t)).collect();
        let words = context.last().map(|t| self.phrases.words(&tidy(t), &mut Ends::default())).unwrap_or_default();
        let held = said.last().map(|s| self.phrases.held(&words, s)).unwrap_or_default();
        self.version.weigh(&said, &held, choices)
    }
}

/// 返事をする場面になりうる発言
fn talks_from(v: &Version) -> Vec<usize> {
    v.memory.talks.iter().flat_map(|r| r.start + GREETING..r.end).collect()
}

/// 作ってみた返事から、本物と見分ける相手を選ぶ。よいものから半分と、その下から残り。本物と同じものは除く
fn pick(made: Vec<Reply>, real: &str, each: usize, mut rng: Rng) -> Vec<String> {
    let bare = |s: &str| tidy(s).chars().filter(|c| c.is_alphanumeric()).collect::<String>();
    let mut seen = HashSet::from([bare(real)]);
    let mut own: Vec<String> =
        made.into_iter().map(|r| r.text).filter(|t| seen.insert(bare(t))).take(each * 8).collect();
    let mut rest = own.split_off(own.len().min(each.div_ceil(2)));
    rng.shuffle(&mut rest);
    own.extend(rest.into_iter().take(each / 2));
    own
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::talk::learn::tests::talks;

    pub fn voice() -> Voice {
        let config = learn::Config { slots: 18, epochs: 3, ..learn::Config::default() };
        let practice = Practice { rounds: 4, spots: 40, ..Practice::default() };
        Voice::learn(&talks(80, 1), &config, &practice, 1, |_| ())
    }

    fn own(s: &[&str]) -> Vec<String> {
        s.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn a_finished_draft_scores_the_same_as_choosing() {
        let v = voice();
        let context = own(&["こんにちは", "どうも", "すいかが好きです"]);
        let made = v.say(&context, &Config { usual: 0.0, ..Config::default() }, &mut Look::default());
        assert!(!made.is_empty());
        let texts: Vec<String> = made.iter().map(|r| r.text.clone()).collect();
        for (r, w) in made.iter().zip(v.weigh(&context, &texts)) {
            assert!((r.score - w).abs() < 1e-3, "{} {} {w}", r.text, r.score);
        }
    }

    #[test]
    fn answers_with_the_word_it_was_told() {
        let v = voice();
        // 経験していない物の名前でも、穴に入れて返せる
        let made =
            v.say(&own(&["こんにちは", "どうも", "サボテンが好きです"]), &Config::default(), &mut Look::default());
        assert_eq!(made[0].text, "サボテンはおいしいですね");
    }

    #[test]
    fn keeps_only_wording_many_people_used() {
        let v = voice();
        let p = &v.phrases;
        let made = v.say(&own(&["こんにちは", "どうも", "メロンが好きです"]), &Config::default(), &mut Look::default());
        let all: Vec<char> = made[0].text.chars().collect();
        assert!(all.windows(6).all(|w| p.shared(&p.find(&w.iter().collect::<String>()), 3)));
    }

    #[test]
    fn a_kept_voice_says_the_same() {
        let v = voice();
        let again = Voice::from_bytes(&v.to_bytes()).unwrap();
        let context = own(&["こんにちは", "どうも", "りんごが好きです"]);
        let [a, b] = [&v, &again].map(|v| v.say(&context, &Config::default(), &mut Look::default()));
        assert_eq!(format!("{a:?}"), format!("{b:?}"));
    }
}
