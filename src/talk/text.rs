//! 文字と言葉の扱い。文に分け、文字の並びを数え、言葉の切れ目を記録から見つける。

use rayon::prelude::*;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};
use std::ops::Range;
use unicode_normalization::UnicodeNormalization;

/// 文の始まりと終わりの印
const EDGES: [char; 2] = ['\u{2}', '\u{3}'];
/// 文の終わりの記号
const STOPS: [char; 5] = ['。', '！', '？', '♪', '…'];
/// 言葉が入る穴。漢字1字、漢字、カタカナ、そのほか
pub const HOLES: [char; 4] = ['\u{E000}', '\u{E001}', '\u{E002}', '\u{E003}'];
/// 向きを持たせる並びの長さの上限
const LONG: usize = 3;
/// 言葉とみなす長さの上限と、1つの発言から挙げる言葉の数の上限
const DEEP: usize = 14;
const MOST: usize = 8;
/// 切れ目を、後に続く文字の散らばり方で見るのに要る、出てきた回数
const OFTEN: u32 = 8;
/// 言葉ごとの割合を、ふつうの言葉の割合に寄せる強さ
const DOUBT: f32 = 8.0;

/// 番号がもう散らばっているので、そのまま置き場所に使う
#[derive(Clone, Default)]
pub struct Plain(u64);

impl Hasher for Plain {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, _: &[u8]) {
        unreachable!("番号だけを置く")
    }
    fn write_u64(&mut self, n: u64) {
        self.0 = n;
    }
}

pub type Keyed<T> = HashMap<u64, T, BuildHasherDefault<Plain>>;

fn mix(a: u64, b: u64) -> u64 {
    let x = (a ^ b.rotate_left(32)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let x = (x ^ (x >> 29)).wrapping_add(b).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^ (x >> 32)
}

fn key(s: &[char]) -> u64 {
    s.iter().fold(s.len() as u64, |h, c| mix(h, *c as u64))
}

/// 見た目を揃える
pub fn tidy(text: &str) -> String {
    let s: String = text.nfkc().filter(|c| !c.is_control() && !HOLES.contains(c)).collect();
    s.trim().replace("...", "…").replace('!', "！").replace('?', "？").replace('~', "〜")
}

/// 文に分ける。「！！」のように続く記号は1つにする
pub fn sentences(text: &str) -> Vec<String> {
    let mut out = vec![];
    for line in text.lines() {
        let mut s = String::new();
        for c in tidy(line).chars() {
            let stop = STOPS.contains(&c);
            if !(s.is_empty() && (stop || c.is_whitespace())) {
                s.push(c);
            }
            if stop {
                out.push(std::mem::take(&mut s));
            }
        }
        out.push(s);
    }
    out.retain(|s| s.chars().any(char::is_alphanumeric));
    if out.is_empty() {
        out.push(tidy(text));
    }
    out
}

/// 文をつなぐ。途中の文が記号で終わっていなければ、「。」を足す
pub fn join<'a>(all: impl Iterator<Item = &'a str>) -> String {
    let mut out = String::new();
    for s in all {
        if out.chars().last().is_some_and(char::is_alphanumeric) {
            out.push('。');
        }
        out.push_str(s);
    }
    out
}

/// 質問の印で終わるか
pub fn asks(text: &str) -> bool {
    tidy(text).ends_with('？')
}

/// 記号を除いた中身。同じ文かどうかを比べるときに使う
pub fn bare(text: &str) -> String {
    text.chars().filter(|c| c.is_alphanumeric() || HOLES.contains(c)).flat_map(char::to_lowercase).collect()
}

/// 端の印を付けた、`LONG` 文字までの並び
pub fn grams(text: &str) -> Vec<u64> {
    let own = text.chars().flat_map(char::to_lowercase);
    let s: Vec<char> = [EDGES[0]].into_iter().chain(own).chain([EDGES[1]]).collect();
    let some = |w: &&[char]| w.len() > 1 || !EDGES.contains(&w[0]);
    let mut out: Vec<u64> = (1..=LONG).flat_map(|n| s.windows(n)).filter(some).map(key).collect();
    out.sort_unstable();
    out.dedup();
    out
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
pub fn hole(word: &str) -> char {
    let kinds: Vec<u8> = word.chars().map(kind).collect();
    match kinds.as_slice() {
        [1] => HOLES[0],
        k if k.iter().all(|k| *k < 2) => HOLES[1],
        k if k.iter().all(|k| *k == 2) => HOLES[2],
        _ => HOLES[3],
    }
}

/// `text` の中の `word` が、どこも別の言葉の一部でないなら、穴にする。
/// 前後に同じ種類の文字や、丁寧の「お」「ご」が付いたところは、別の言葉の一部かもしれない
pub fn dig(text: &str, word: &str) -> Option<String> {
    let (first, end) = (kind(word.chars().next()?), kind(word.chars().last()?));
    let clean = |(i, _): (usize, &str)| {
        let (before, after) = (text[..i].chars().last(), text[i + word.len()..].chars().next());
        before.is_none_or(|c| kind(c) != first && c != 'お' && c != 'ご') && after.is_none_or(|c| kind(c) != end)
    };
    (text.contains(word) && text.match_indices(word).all(clean)).then(|| text.replace(word, &hole(word).to_string()))
}

/// 言葉の切れ目。記録に出た並びの後に、どんな文字が続いたかから見つける
#[derive(Default)]
pub struct Words {
    /// よく出る並びが、語として切れているか。いつも前に付く文字（お腹、ご飯）
    pub seen: Keyed<(bool, Option<char>)>,
    /// 語の後に続きやすい文字の割合。カタカナの続きの後に来る文字から数える
    pub after: BTreeMap<char, f32>,
    /// 相手がその言葉を言ったとき、返事でもくり返された割合の、ふつうの言葉との比（対数）
    pub echo: Keyed<f32>,
}

/// 語の始まりとみなせる場所と、そこからひらがなや記号の手前までの範囲
fn starts(s: &[char]) -> impl Iterator<Item = Range<usize>> + '_ {
    (0..s.len()).filter(|i| kind(s[*i]) != 0 && s[*i] != 'ー' && (*i == 0 || kind(s[i - 1]) != kind(s[*i]))).map(|i| {
        let to = i + s[i..].iter().take_while(|c| kind(**c) != 0).count();
        i..to.min(i + DEEP)
    })
}

impl Words {
    pub fn new(texts: &[String]) -> Words {
        let texts: Vec<Vec<char>> = texts.iter().map(|t| t.chars().chain([EDGES[1]]).collect()).collect();
        let mut after: BTreeMap<char, f32> = BTreeMap::new();
        let mut count: Keyed<u32> = Keyed::default();
        for s in &texts {
            for w in s.windows(2).filter(|w| kind(w[0]) == 2 && kind(w[1]) != 2) {
                *after.entry(w[1]).or_default() += 1.0;
            }
            for r in starts(s) {
                (r.start + 1..=r.end).for_each(|j| *count.entry(key(&s[r.start..j])).or_default() += 1);
            }
        }
        let size = after.values().map(|x| x * x).sum::<f32>().sqrt().max(1.0);
        after.values_mut().for_each(|x| *x /= size);
        // よく出る並びの、すぐ後と、すぐ前の文字
        let mut near: Keyed<[BTreeMap<char, f32>; 2]> = Keyed::default();
        for s in &texts {
            for r in starts(s) {
                for j in r.start + 1..=r.end {
                    let k = key(&s[r.start..j]);
                    if count[&k] >= OFTEN {
                        let n = near.entry(k).or_default();
                        *n[0].entry(s[j]).or_default() += 1.0;
                        if r.start > 0 && kind(s[r.start - 1]) == 0 {
                            *n[1].entry(s[r.start - 1]).or_default() += 1.0;
                        }
                    }
                }
            }
        }
        let look = |(k, [next, lead]): (u64, [BTreeMap<char, f32>; 2])| {
            let size = next.values().map(|x| x * x).sum::<f32>().sqrt();
            let same: f32 = next.iter().map(|(c, n)| n * after.get(c).copied().unwrap_or(0.0)).sum();
            let lead = lead.into_iter().find(|(_, n)| *n > 0.6 * count[&k] as f32).map(|x| x.0);
            (k, (same / size > 0.4, lead))
        };
        let seen = near.into_iter().map(look).collect();
        Words { seen, after, echo: Keyed::default() }
    }

    /// 相手の発言と返事の組から、言葉ごとに、返事でくり返されやすいかを数える
    pub fn listen(&mut self, pairs: &[(String, &str)]) {
        let find = |(said, reply): &(String, &str)| -> Vec<(u64, bool)> {
            self.find(said).iter().map(|w| (key(&w.chars().collect::<Vec<_>>()), reply.contains(w.as_str()))).collect()
        };
        let mut count: Keyed<[f32; 2]> = Keyed::default();
        for (k, echoed) in pairs.par_iter().map(find).collect::<Vec<_>>().into_iter().flatten() {
            let n = count.entry(k).or_default();
            n[0] += 1.0;
            n[1] += f32::from(echoed);
        }
        let sum = |i: usize| count.values().map(|n| f64::from(n[i])).sum::<f64>();
        let usual = (sum(1) / sum(0).max(1.0)).max(1e-6) as f32;
        let rate = |n: &[f32; 2]| ((n[1] + DOUBT * usual) / (n[0] + DOUBT) / usual).ln();
        self.echo = count.iter().filter(|x| x.1[0] >= OFTEN as f32).map(|(k, n)| (*k, rate(n))).collect();
    }

    /// 返事でくり返されやすい順の、相手の言葉
    pub fn told(&self, said: &str) -> Vec<(String, f32)> {
        let rate = |w: &String| self.echo.get(&key(&w.chars().collect::<Vec<_>>())).copied().unwrap_or(0.0);
        let mut out: Vec<(String, f32)> =
            self.find(said).into_iter().map(|w| (rate(&w), w)).map(|(r, w)| (w, r)).collect();
        out.sort_by(|a, b| b.1.total_cmp(&a.1));
        out
    }

    /// 語として切れているか。珍しい並びなら、すぐ後の文字で見る
    fn closed(&self, s: &[char], next: char) -> bool {
        let known = self.seen.get(&key(s)).map(|x| x.0);
        known.unwrap_or(!next.is_alphanumeric() || self.after.get(&next).is_some_and(|x| *x > 0.03))
    }

    /// 並びの終わりが、語の切れ目か。全体が珍しいときは、終わりの、よく出る部分で見る
    fn ends(&self, s: &[char], next: char) -> bool {
        let known = (0..s.len()).find_map(|i| self.seen.get(&key(&s[i..])).map(|x| x.0));
        known.unwrap_or_else(|| self.closed(s, next))
    }

    /// 返事でそのまま使えそうな、相手の言葉。長い順
    pub fn find(&self, said: &str) -> Vec<String> {
        let s: Vec<char> = said.chars().chain([EDGES[1]]).collect();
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
                if i > from && kind(s[i - 1]) == kind(s[i]) && !self.closed(&s[from..i], s[i]) {
                    continue;
                }
                for j in (i + 1..=to.min(i + DEEP)).filter(|j| self.ends(&s[i..*j], s[*j])) {
                    let lead = self.seen.get(&key(&s[i..j])).and_then(|x| x.1);
                    let wide = i > 0 && lead == Some(s[i - 1]);
                    out.push(s[i - usize::from(wide)..j].iter().collect());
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
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_sentences_and_keeps_their_marks() {
        assert_eq!(sentences("京都!!いいですね。どうでしたか?"), ["京都！", "いいですね。", "どうでしたか？"]);
        assert_eq!(sentences("(^^)"), ["(^^)"]);
    }

    #[test]
    fn digs_a_hole_only_where_the_word_stands_alone() {
        assert_eq!(dig("猫はかわいいですね", "猫"), Some(format!("{}はかわいいですね", HOLES[0])));
        assert_eq!(dig("子猫はかわいいですね", "猫"), None);
        assert_eq!(dig("お茶いいですね", "茶"), None);
    }

    #[test]
    fn finds_words_by_what_follows_them() {
        let some = [
            "カメラが好き",
            "カメラは高い",
            "ゲームは楽しい",
            "ゲームが好き",
            "ゲームを買う",
            "カレーを食べた",
            "カレーが好き",
        ];
        let texts: Vec<String> = some.iter().cycle().take(120).map(|s| s.to_string()).collect();
        let words = Words::new(&texts);
        assert_eq!(words.find("昨日はゲームをした"), ["ゲーム", "昨日"]);
        assert_eq!(words.find("カレー"), ["カレー"]);
    }
}
