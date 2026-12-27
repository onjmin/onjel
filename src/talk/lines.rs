//! 言う文の持ち合わせ。記録で何人もが返事に使った文だけを残す。1人しか言っていないことは言わないので、誰かの返事の
//! 丸写しにはならない。相手の言葉をそのまま使った文は、そこを穴にして覚える（「猫いいですね」→「◯いいですね」）。

use super::record::Record;
use super::text::{HOLES, Words, asks, bare, dig, hole};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};

/// 残すのに要る、使った人の数
const PEOPLE: usize = 3;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Line {
    pub text: String,
    pub people: usize,
    pub uses: usize,
    /// そのうち、返事の最初の文だった回数と、最後の文だった回数
    pub firsts: usize,
    pub ends: usize,
    /// そのうち、相手の質問への返事だった回数
    pub answers: usize,
}

/// 記録から、何人もが使った文を集める
pub fn gather(record: &Record, words: &Words) -> Vec<Line> {
    #[derive(Default)]
    struct Used {
        who: HashSet<u32>,
        forms: BTreeMap<String, usize>,
        firsts: usize,
        ends: usize,
        answers: usize,
    }
    let found = |i: usize| -> Vec<(String, bool, bool)> {
        let own = &record.said[i];
        let asked: String = record.texts[record.said[i - 1].clone()].concat();
        let words = words.find(&asked);
        let mut out = vec![];
        for (k, s) in record.texts[own.clone()].iter().enumerate() {
            let (first, last) = (k == 0, k + 1 == own.len());
            out.push((s.clone(), first, last));
            out.extend(words.iter().find_map(|w| dig(s, w)).map(|h| (h, first, last)));
        }
        out
    };
    let open: Vec<usize> = (0..record.said.len()).filter(|i| record.middle(*i)).collect();
    let all: Vec<Vec<(String, bool, bool)>> = open.par_iter().map(|i| found(*i)).collect();
    let mut used: HashMap<String, Used> = HashMap::new();
    for (i, own) in open.iter().zip(all) {
        let asked = asks(&record.texts[record.said[i - 1].end - 1]);
        for (text, first, last) in own {
            let u = used.entry(bare(&text)).or_default();
            u.who.insert(record.who[*i]);
            *u.forms.entry(text).or_default() += 1;
            u.firsts += usize::from(first);
            u.ends += usize::from(last);
            u.answers += usize::from(asked);
        }
    }
    let line = |(own, u): (String, Used)| {
        let rest = own.chars().filter(|c| !HOLES.contains(c)).count();
        let uses = u.forms.values().sum();
        let (text, _) = u.forms.into_iter().max_by_key(|x| x.1)?;
        // 返事の初めに一度も来ないものは、「って。」のような、前の文の切れ端
        let fits = u.who.len() >= PEOPLE && rest >= 2 && u.firsts > 0;
        fits.then_some(Line { text, people: u.who.len(), uses, firsts: u.firsts, ends: u.ends, answers: u.answers })
    };
    let mut out: Vec<Line> = used.into_iter().filter_map(line).collect();
    out.sort_by(|a, b| b.uses.cmp(&a.uses).then(a.text.cmp(&b.text)));
    out
}

/// 人に見せる形
pub fn shown(text: &str) -> String {
    text.replace(HOLES, "◯")
}

/// 穴に、`words` のうち種類の合う、最初のものを入れる。その言葉のくり返されやすさも返す。穴がなければそのまま
pub fn fill(text: &str, words: &[(String, f32)]) -> Option<(String, f32)> {
    if !text.contains(HOLES) {
        return Some((text.to_string(), 0.0));
    }
    let (word, echo) = words.iter().find(|w| text.contains(hole(&w.0)))?;
    Some((text.replace(HOLES, word), *echo))
}

impl Line {
    /// 穴があるか
    pub fn open(&self) -> bool {
        self.text.contains(HOLES)
    }

    /// 人に見せる形
    pub fn shown(&self) -> String {
        shown(&self.text)
    }
}
