//! 自己記述。系が自分について持つものは、すべてここにデータとして入る。

use crate::improve::{Lesson, Measure};
use crate::lang::{KINDS, Prim, State, parse_prog, show};
use crate::search::{Compiled, Tok};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// よく出る手順に付けた名前。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Word {
    pub name: String,
    pub body: String,
}

/// 学び方。経験から語彙と「出やすさ」を作る手順の設定。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Learner {
    /// 一度も使っていない語を、何回分使ったとみなすか
    pub alpha: f64,
    /// 直前の語ごとの統計を、全体の統計より信じるまでに要る回数
    pub kappa: f64,
    /// 語彙の上限
    pub max_words: usize,
    /// 1つの名前にまとめる長さの上限
    pub max_len: usize,
    /// 名前を付けて何ビット短くなれば採用するか
    pub min_gain: f64,
    /// 何件前の経験を半分の重みにするか（0なら忘れない）
    pub half_life: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Mind {
    pub version: u32,
    pub words: Vec<Word>,
    /// 解けた手順を、語彙を使って書いたもの。古い順。
    pub memory: Vec<String>,
    pub learner: Learner,
    pub judge: Judge,
    pub improve: Improver,
    pub audit: Audit,
}

/// 採点。学び方の案どうしを比べるときの重み。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Judge {
    pub example: f64,
    pub fail: f64,
    pub work: f64,
}

impl Judge {
    /// 小さいほど良い
    pub fn loss(&self, m: &Measure) -> f64 {
        self.example * m.examples + self.fail * (1.0 - m.solved) + self.work * m.work
    }
}

/// 自己記述のうち、改善手順が書き換える場所。
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Target {
    Alpha,
    Kappa,
    MaxWords,
    MaxLen,
    MinGain,
    HalfLife,
    Judge,
    Improve,
    Audit,
}

impl Target {
    pub const ALL: [Target; 9] = {
        use Target::*;
        [Alpha, Kappa, MaxWords, MaxLen, MinGain, HalfLife, Judge, Improve, Audit]
    };

    pub fn is_learner(self) -> bool {
        !matches!(self, Target::Judge | Target::Improve | Target::Audit)
    }
}

/// 改善手順。自分自身も書き換え対象に含められる。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Improver {
    /// 書き換える場所。同じ場所を重ねて書くと、選ばれやすくなる。
    pub targets: Vec<Target>,
    /// 並べて進める系統の数
    pub lines: usize,
    /// 1系統が試す案の数
    pub tries: usize,
    /// 1回に変える倍率の目安
    pub step: f64,
    /// 学び方以外の場所を、系統ごとに書き換える確率
    pub self_rate: f64,
}

/// 監査票に載せる項目。
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Item {
    Measure,
    Words,
    Changes,
}

impl Item {
    pub const ALL: [Item; 3] = [Item::Measure, Item::Words, Item::Changes];
}

/// 監査。変更しても、いま有効な監査を通るまでは効力を持たない。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Audit {
    /// 何版ごとに人間の判断を待つか
    pub every: u32,
    pub require_approval: bool,
    pub items: Vec<Item>,
}

impl Audit {
    /// この版を公開する前に、人間の判断を待つか。
    pub fn stops_at(&self, version: u32) -> bool {
        self.require_approval && version % self.every.max(1) == 0
    }
}

impl Default for Mind {
    fn default() -> Self {
        Mind {
            version: 0,
            words: vec![],
            memory: vec![],
            learner: Learner { alpha: 0.5, kappa: 5.0, max_words: 64, max_len: 6, min_gain: 2.0, half_life: 0.0 },
            judge: Judge { example: 1.0, fail: 5.0, work: 1.0 },
            improve: Improver { targets: Target::ALL.to_vec(), lines: 4, tries: 8, step: 2.0, self_rate: 0.2 },
            audit: Audit { every: 1, require_approval: true, items: Item::ALL.to_vec() },
        }
    }
}

impl Learner {
    fn weight(&self, age: usize) -> f64 {
        if self.half_life > 0.0 { 0.5f64.powf(age as f64 / self.half_life) } else { 1.0 }
    }

    /// 経験の記述が最も短くなるように、繰り返す部分へ名前を付ける。
    ///
    /// 手順は素子の番号（`base` 未満）の並びで受け取る。語の番号は `base` から始まる。
    /// 語の本体（素子まで開いたもの）と、語を使って書き直した手順を返す。
    pub fn name_repeats(&self, base: usize, mut texts: Vec<Vec<Tok>>) -> (Vec<Vec<Tok>>, Vec<Vec<Tok>>) {
        let weights: Vec<f64> = (0..texts.len()).map(|i| self.weight(texts.len() - 1 - i)).collect();
        let mut words: Vec<Vec<Tok>> = Vec::new();
        while words.len() < self.max_words {
            let vocab = base + words.len();
            let mut n = vec![self.alpha; vocab];
            for (t, w) in texts.iter().zip(&weights) {
                t.iter().for_each(|t| n[*t as usize] += w);
            }
            let total = n.iter().sum::<f64>().log2();
            let bits = |t: &[Tok]| t.iter().map(|t| total - n[*t as usize].log2()).sum::<f64>();

            // 部分列 → (重みの合計, 最後に数えた場所)。重なる出現は数えない。
            let mut found: HashMap<&[Tok], (f64, usize, usize)> = HashMap::new();
            for (i, t) in texts.iter().enumerate() {
                for len in 2..=self.max_len.min(t.len()) {
                    for at in 0..=t.len() - len {
                        let e = found.entry(&t[at..at + len]).or_insert((0.0, i, 0));
                        if e.1 != i || at >= e.2 {
                            *e = (e.0 + weights[i], i, at + len);
                        }
                    }
                }
            }
            let best = found
                .iter()
                .map(|(t, (w, ..))| (w * (bits(t) - (total - (w + self.alpha).log2())) - bits(t), *t))
                .filter(|(gain, _)| *gain > self.min_gain)
                .max_by(|a, b| a.0.total_cmp(&b.0).then_with(|| b.1.cmp(a.1)));
            let Some((_, body)) = best else { break };
            let body = body.to_vec();
            texts.iter_mut().for_each(|t| *t = replace(t, &body, vocab as Tok));
            words.push(body);
        }
        // 他の語の中だけで使われる語は外し、本体は素子まで開いて持つ
        let mut open: Vec<Vec<Tok>> = Vec::new();
        for w in &words {
            let body = w.iter().flat_map(|t| match (*t as usize).checked_sub(base) {
                Some(i) => open[i].clone(),
                None => vec![*t],
            });
            let body = body.collect();
            open.push(body);
        }
        let used: Vec<usize> =
            (0..words.len()).filter(|i| texts.iter().flatten().any(|t| *t as usize == base + i)).collect();
        for t in texts.iter_mut().flatten() {
            if let Some(i) = (*t as usize).checked_sub(base) {
                *t = (base + used.binary_search(&i).unwrap()) as Tok;
            }
        }
        (used.iter().map(|i| open[*i].clone()).collect(), texts)
    }
}

fn replace(t: &[Tok], body: &[Tok], with: Tok) -> Vec<Tok> {
    let mut out = Vec::with_capacity(t.len());
    let mut i = 0;
    while i < t.len() {
        if t[i..].starts_with(body) {
            out.push(with);
            i += body.len();
        } else {
            out.push(t[i]);
            i += 1;
        }
    }
    out
}

impl Mind {
    /// 解けた手順（古い順）から、語彙と記憶を作り直す。学び方は変えない。
    pub fn learn(&self, progs: &[Vec<Prim>]) -> Mind {
        let base = Prim::ALL.len();
        let texts = progs.iter().map(|p| p.iter().map(|p| *p as Tok).collect()).collect();
        let (bodies, texts) = self.learner.name_repeats(base, texts);
        let body = |b: &Vec<Tok>| show(&b.iter().map(|t| Prim::ALL[*t as usize]).collect::<Vec<_>>());
        let words: Vec<Word> =
            bodies.iter().enumerate().map(|(i, b)| Word { name: format!("w{}", i + 1), body: body(b) }).collect();
        let name = |t: &Tok| match (*t as usize).checked_sub(base) {
            Some(i) => words[i].name.as_str(),
            None => Prim::ALL[*t as usize].name(),
        };
        let memory = texts.iter().map(|t| t.iter().map(name).collect::<Vec<_>>().join(" ")).collect();
        Mind { words, memory, ..self.clone() }
    }

    /// 人間が名前を付けて教えた手順と同じ語は、その名前で呼ぶ。
    pub fn adopt_names(&mut self, lessons: &[Lesson]) {
        for i in 0..self.words.len() {
            let same = |l: &&Lesson| l.name.is_some() && l.program == self.words[i].body;
            let Some(new) = lessons.iter().rev().find(same).and_then(|l| l.name.clone()) else { continue };
            if self.words.iter().any(|w| w.name == new) {
                continue;
            }
            let old = std::mem::replace(&mut self.words[i].name, new.clone());
            for m in &mut self.memory {
                *m = m.split(' ').map(|t| if t == old { new.as_str() } else { t }).collect::<Vec<_>>().join(" ");
            }
        }
    }

    /// 語の番号に対応する名前
    pub fn name(&self, t: Tok) -> &str {
        match (t as usize).checked_sub(Prim::ALL.len()) {
            Some(i) => &self.words[i].name,
            None => Prim::ALL[t as usize].name(),
        }
    }

    pub fn compile(&self) -> Result<Compiled, String> {
        let base = Prim::ALL.len();
        let mut bodies: Vec<Vec<Prim>> = Prim::ALL.iter().map(|p| vec![*p]).collect();
        let mut index: HashMap<&str, Tok> = Prim::ALL.iter().map(|p| (p.name(), *p as Tok)).collect();
        for (i, w) in self.words.iter().enumerate() {
            let body = parse_prog(&w.body)?;
            if body.is_empty() || index.insert(&w.name, (base + i) as Tok).is_some() {
                return Err(format!("語彙が壊れています: {}", w.name));
            }
            bodies.push(body);
        }
        // 全体の統計と、直前の語ごとの統計（最後の行は「先頭」）
        let v = bodies.len();
        let l = &self.learner;
        let mut uni = vec![l.alpha; v];
        let mut bi = vec![vec![0.0; v]; v + 1];
        for (i, text) in self.memory.iter().enumerate() {
            let w = l.weight(self.memory.len() - 1 - i);
            let mut prev = v;
            for name in text.split_whitespace() {
                let t = *index.get(name).ok_or(format!("記憶に知らない語があります: {name}"))? as usize;
                uni[t] += w;
                bi[prev][t] += w;
                prev = t;
            }
        }
        let total: f64 = uni.iter().sum();
        let valid: Vec<Vec<usize>> =
            (0..KINDS).map(|k| (0..v).filter(|t| State::accepts(k, bodies[*t][0])).collect()).collect();
        let mut order = Vec::with_capacity((v + 1) * KINDS);
        for row in &bi {
            let seen: f64 = row.iter().sum();
            let p: Vec<f64> = (0..v).map(|t| (row[t] + l.kappa * uni[t] / total) / (seen + l.kappa)).collect();
            for ts in &valid {
                // 型の合う語だけで、確率の合計を1にする
                let sum: f64 = ts.iter().map(|t| p[*t]).sum();
                let bits = |t: &usize| (((sum / p[*t]).log2() * 256.0).round().max(1.0) as u32, *t as Tok);
                let mut o: Vec<(u32, Tok)> = ts.iter().map(bits).collect();
                o.sort_unstable();
                order.push(o);
            }
        }
        Ok(Compiled { bodies, order })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lang::run;
    use crate::search::{Example, search};

    fn ex(i: &str, o: &str) -> Example {
        (i.to_string(), o.to_string()).try_into().unwrap()
    }

    #[test]
    fn 例から手順を見つける() {
        let c = Mind::default().compile().unwrap();
        let exs = [ex("[1,2,3]", "[6,4,2]"), ex("[5,0]", "[0,10]")];
        let (found, work) = search(&c, &exs, 1_000_000);
        let prog = found.expect("見つかる").prog;
        assert!(work > 0);
        for e in &exs {
            assert_eq!(run(&prog, &e.input).as_ref(), Some(&e.output));
        }
    }

    #[test]
    fn 予算で止まる() {
        let c = Mind::default().compile().unwrap();
        let (found, work) = search(&c, &[ex("[1]", "[7,77,777]")], 5_000);
        assert!(found.is_none() && (5_000..5_100).contains(&work));
    }

    #[test]
    fn 繰り返しに名前が付き_意味は変わらない() {
        let texts = ["[ 2 * ]map rev", "[ 2 * ]map sum", "sort [ 2 * ]map", "[ 2 * ]map len", "uniq [ 2 * ]map"];
        let progs: Vec<_> = texts.iter().map(|t| parse_prog(t).unwrap()).collect();
        let m = Mind::default().learn(&progs);
        assert!(m.words.iter().any(|w| w.body == "[ 2 * ]map"), "{:?}", m.words);
        // 記憶を素子まで開くと、元の手順に戻る
        for (text, prog) in m.memory.iter().zip(&progs) {
            let open = text.split(' ').flat_map(|n| match m.words.iter().find(|w| w.name == n) {
                Some(w) => parse_prog(&w.body).unwrap(),
                None => parse_prog(n).unwrap(),
            });
            assert_eq!(&open.collect::<Vec<_>>(), prog);
        }
        // 学ぶと、似た課題を少ない仕事量で解ける
        let e = [ex("[1,2,3]", "6"), ex("[4,1]", "8")]; // 2倍して最大値
        let before = search(&Mind::default().compile().unwrap(), &e, 5_000_000);
        let after = search(&m.compile().unwrap(), &e, 5_000_000);
        assert!(before.0.is_some() && after.0.is_some() && after.1 < before.1, "{} → {}", before.1, after.1);
    }
}
