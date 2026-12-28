//! 学んだもの一式。場面を読み、何を言うかを決め、言う文を選ぶ。

use super::Talk;
use super::decide::Scene;
use super::form::{Form, Usual, group, unit};
use super::lent::{Ask, Job, Lent, Trial};
use super::lines::{Line, fill, gather};
use super::net::{self, Net, dot};
use super::record::{Record, seats};
use super::sense::{Judge, Sense};
use super::text::{Words, asks, bare, sentences};
use super::weigh::{LOOKS, Weigh};
use crate::rng::Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::sync::Mutex;

/// ふだんの値を測るのに使う、記録の場面の数
const VIEWS: usize = 6000;
/// 穴のある文のふだんの値を測るのに使う、場面の数の上限
const TRIES: usize = 400;
/// 1つの返事の文の数の上限
const MOST: usize = 2;

#[derive(Clone, Debug)]
pub struct Config {
    pub net: net::Config,
    /// 印の数
    pub marks: usize,
    pub weigh: Weigh,
}

impl Default for Config {
    fn default() -> Self {
        Config { net: net::Config::default(), marks: 200, weigh: Weigh::default() }
    }
}

/// 記録の場面。直前までの発言と、同じ返事でもう言った文と、次に言った文
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct View {
    pub before: Vec<String>,
    pub own: Vec<String>,
    pub say: String,
}

/// 返し方の種類ごとに、LLM に見せる見本の数
const LIKE: usize = 3;

/// 返し方の案の、1文ぶん
#[derive(Clone, Debug)]
pub struct Step {
    /// 返し方の種類（印の番号）
    pub act: usize,
    /// その種類の文のうち、この場面に合う順の見本
    pub says: Vec<String>,
    /// いちばん合う文
    pub best: Idea,
}

/// 調査者が点を付けた返事。`before` は直前までの発言、`points` は `says` のそれぞれへの点
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Rated {
    pub before: Vec<String>,
    pub says: Vec<String>,
    pub points: Vec<f32>,
}

/// 借りた LLM と、その読みを onjel の向きに直す対応
pub struct Loan {
    lent: Mutex<Lent>,
    pub sense: Sense,
    pub judge: Judge,
    /// もう読んだ場面、もう書いた文、もう測った合い具合
    known: Mutex<HashMap<Ask, Vec<f32>>>,
    wrote: Mutex<HashMap<Job, String>>,
    fits: Mutex<HashMap<Trial, Vec<f32>>>,
}

/// 言う文の案。`line` は持ち合わせの番号
#[derive(Clone, Debug)]
pub struct Idea {
    pub text: String,
    pub score: f32,
    /// 点のうち、その場面で呼ばれている分
    pub called: f32,
    pub line: usize,
}

pub struct Voice {
    pub net: Net,
    pub words: Words,
    pub lines: Vec<Line>,
    /// 文ごとの印の番号と、印の名前
    pub own: Vec<usize>,
    pub names: Vec<String>,
    pub views: Vec<View>,
    pub weigh: Weigh,
    pub loan: Option<Loan>,
    // ここから下は、上から計算し直せる
    pub form: Form,
    /// 読んだ記録の場面
    pub seen: Vec<Scene>,
    leans: Vec<Vec<f32>>,
    usual: Vec<Usual>,
    /// 持ち合わせの文が、質問への返事だった割合
    answers: f32,
}

impl Voice {
    pub fn learn(talks: &[Talk], config: &Config, seed: u64, mut tell: impl FnMut(&str)) -> Voice {
        let record = Record::new(talks);
        let (net, _) = Net::learn(&record, &config.net, seed);
        tell("読む網を学びました");
        let mut words = Words::new(&record.texts);
        let open: Vec<usize> = (0..record.said.len()).filter(|i| record.open[*i]).collect();
        let whole = |i: usize| record.texts[record.said[i].clone()].concat();
        let replies: Vec<String> = open.iter().map(|i| whole(*i)).collect();
        let pairs: Vec<(String, &str)> = open.iter().zip(&replies).map(|(i, r)| (whole(i - 1), r.as_str())).collect();
        words.listen(&pairs);
        let lines = gather(&record, &words);
        tell(&format!("何人もが使った文を {} 個集めました", lines.len()));
        let mut spots: Vec<_> = record.spots().into_iter().filter(|s| record.middle(s.said)).collect();
        let mut rng = Rng::new(seed ^ 0x76696577);
        rng.shuffle(&mut spots);
        spots.truncate(VIEWS);
        let view = |s: &super::record::Spot| {
            let from = record.talks[record.home[s.said]].start.max(s.said.saturating_sub(4));
            let own = record.said[s.said].start..record.sentence(*s);
            let say = record.texts[record.sentence(*s)].clone();
            View { before: (from..s.said).map(whole).collect(), own: record.texts[own].to_vec(), say }
        };
        let views: Vec<View> = spots.iter().map(view).collect();
        let asked: Vec<Vec<f32>> = views.par_iter().map(|v| read(&net, &v.before, &v.own)).collect();
        let leans: Vec<Vec<f32>> = lines.par_iter().map(|l| net.said(&net.bag(&l.text))).collect();
        let (own, names) = group(&lines, &leans, &asked, config.marks, seed);
        tell("似た場面で使われる文をまとめました");
        Voice::ready(net, words, lines, own, names, views, config.weigh.clone(), None)
    }

    /// 学んだものから、使うときに要る値を計算する。`felt` は、借りた LLM の読みを直した向き（場面ごと）
    #[allow(clippy::too_many_arguments)]
    pub fn ready(
        net: Net,
        words: Words,
        lines: Vec<Line>,
        own: Vec<usize>,
        names: Vec<String>,
        views: Vec<View>,
        weigh: Weigh,
        felt: Option<&[Vec<f32>]>,
    ) -> Voice {
        let mut asked: Vec<Vec<f32>> = views.par_iter().map(|v| read(&net, &v.before, &v.own)).collect();
        if let Some(felt) = felt {
            asked.iter_mut().zip(felt).for_each(|(a, f)| add(a, f));
        }
        let leans: Vec<Vec<f32>> = lines.par_iter().map(|l| net.said(&net.bag(&l.text))).collect();
        let form = Form::new(&lines, &leans, &own, &names, &asked);
        let told: Vec<Vec<(String, f32)>> =
            views.par_iter().map(|v| v.before.last().map_or(vec![], |s| words.told(s))).collect();
        // 穴のある文は、その場面の言葉を入れたときの値で比べる。同じ言葉が出てくるだけで高くなる分を差し引ける
        let usual = |(l, lean): (&Line, &Vec<f32>)| {
            let scores: Vec<f32> = if l.open() {
                let filled = asked.iter().zip(&told).filter_map(|(a, t)| Some((a, fill(&l.text, t)?.0)));
                filled.take(TRIES).map(|(a, s)| dot(a, &net.said(&net.bag(&s)))).collect()
            } else {
                asked.iter().map(|a| dot(a, lean)).collect()
            };
            Usual::of(&scores)
        };
        let usual = lines.par_iter().zip(&leans).map(usual).collect();
        let scene = |asked: Vec<f32>| {
            let calls = form.calls(&asked);
            Scene { marks: form.strong(&calls), calls, asked }
        };
        let seen = asked.into_par_iter().map(scene).collect();
        let sum = |of: fn(&Line) -> usize| lines.iter().map(of).sum::<usize>() as f32;
        let answers = (sum(|l| l.answers) / sum(|l| l.uses).max(1.0)).clamp(0.01, 0.99);
        Voice { net, words, lines, own, names, views, weigh, loan: None, form, seen, leans, usual, answers }
    }

    /// 場面を読む。`before` はこれまでの発言（最後が相手の発言）、`own` はこの返事でもう言った文
    pub fn read(&self, before: &[String], own: &[String]) -> Scene {
        let mut asked = read(&self.net, before, own);
        if let Some(loan) = &self.loan {
            let ask = ask(before, own);
            self.ahead(std::slice::from_ref(&ask));
            add(&mut asked, &loan.known.lock().unwrap()[&ask]);
        }
        let calls = self.form.calls(&asked);
        Scene { marks: self.form.strong(&calls), calls, asked }
    }

    /// 小さな LLM を借りる。`sense` は読みを直す対応、`felt` は記録の場面を読ませて直した向き
    pub fn borrow(self, lent: Lent, sense: Sense, felt: &[Vec<f32>], judge: Judge) -> Voice {
        let (known, wrote, fits) = Default::default();
        let loan = Some(Loan { lent: Mutex::new(lent), sense, judge, known, wrote, fits });
        let v = self;
        Voice { loan, ..Voice::ready(v.net, v.words, v.lines, v.own, v.names, v.views, v.weigh, Some(felt)) }
    }

    /// 記録の場面を LLM に読ませ、人が次に何と言ったかから、読みを直す対応を学ぶ
    pub fn sense(&self, lent: &mut Lent, tell: impl FnMut(usize)) -> Result<(Sense, Vec<Vec<f32>>), String> {
        let asks: Vec<Ask> = self.views.iter().map(|v| ask(&v.before, &v.own)).collect();
        let felt = lent.feel(&asks, tell)?;
        let says: Vec<Vec<f32>> = self.views.par_iter().map(|v| self.net.said(&self.net.bag(&v.say))).collect();
        let own: Vec<Vec<f32>> = self.views.par_iter().map(|v| read(&self.net, &v.before, &v.own)).collect();
        Ok(Sense::learn(&felt, &says, &own))
    }

    /// 借りた LLM に、場面をまとめて読ませておく。1つずつ読ませるより速い
    pub fn ahead(&self, asks: &[Ask]) {
        let Some(loan) = &self.loan else { return };
        let mut new: Vec<Ask> = {
            let known = loan.known.lock().unwrap();
            asks.iter().filter(|a| !known.contains_key(*a)).cloned().collect()
        };
        new.sort_unstable();
        new.dedup();
        if new.is_empty() {
            return;
        }
        let felt = loan.lent.lock().unwrap().feel(&new, |_| ()).unwrap_or_else(|e| panic!("{e}"));
        let placed: Vec<Vec<f32>> = felt.par_iter().map(|f| loan.sense.place(f)).collect();
        loan.known.lock().unwrap().extend(new.into_iter().zip(placed));
    }

    /// 借りた LLM に、決めた返し方を文にさせる。借りていなければ、なし
    pub fn write(&self, jobs: &[Job]) -> Option<Vec<String>> {
        let loan = self.loan.as_ref()?;
        let mut new: Vec<Job> = {
            let wrote = loan.wrote.lock().unwrap();
            jobs.iter().filter(|j| !wrote.contains_key(*j)).cloned().collect()
        };
        new.sort_unstable();
        new.dedup();
        if !new.is_empty() {
            let texts = loan.lent.lock().unwrap().write(&new).unwrap_or_else(|e| panic!("{e}"));
            loan.wrote.lock().unwrap().extend(new.into_iter().zip(texts));
        }
        let wrote = loan.wrote.lock().unwrap();
        Some(jobs.iter().map(|j| wrote[j].clone()).collect())
    }

    /// 返事の合い具合を見る目を、調査者が点を付けた返事から学ぶ。先に LLM を借りておく
    pub fn judge(&mut self, rated: &[Rated], tell: impl FnMut(usize)) -> Result<(), String> {
        let Some(loan) = &mut self.loan else { return Err("LLM を借りていません".into()) };
        let trials: Vec<Trial> = rated.iter().map(|r| (r.before.clone(), r.says.clone())).collect();
        let felt = loan.lent.get_mut().unwrap().weigh(&trials, tell)?;
        loan.judge = Judge::learn(&felt, &rated.iter().map(|r| r.points.clone()).collect::<Vec<_>>());
        Ok(())
    }

    /// 場面と、そこで言うかもしれない返事を、借りた LLM に続けて読ませ、学んだ目で合い具合を測る。借りていなければ、なし
    pub fn fits(&self, trials: &[Trial]) -> Option<Vec<Vec<f32>>> {
        let loan = self.loan.as_ref()?;
        let mut new: Vec<Trial> = {
            let fits = loan.fits.lock().unwrap();
            trials.iter().filter(|t| !t.1.is_empty() && !fits.contains_key(*t)).cloned().collect()
        };
        new.sort_unstable();
        new.dedup();
        if !new.is_empty() {
            let felt = loan.lent.lock().unwrap().weigh(&new, |_| ()).unwrap_or_else(|e| panic!("{e}"));
            let score = |f: &Vec<Vec<f32>>| f.iter().map(|f| loan.judge.score(f)).collect::<Vec<f32>>();
            loan.fits.lock().unwrap().extend(new.into_iter().zip(felt.iter().map(score)));
        }
        let fits = loan.fits.lock().unwrap();
        Some(trials.iter().map(|t| fits.get(t).cloned().unwrap_or_default()).collect())
    }

    /// 言う文の向き
    pub fn lean(&self, text: &str) -> Vec<f32> {
        let all: Vec<Vec<f32>> = sentences(text).iter().map(|s| self.net.said(&self.net.bag(s))).collect();
        (0..all[0].len()).map(|i| all.iter().map(|v| v[i]).sum::<f32>() / all.len() as f32).collect()
    }

    /// 記録の場面での呼ばれ方。長さを1に揃える
    pub fn profile(&self, lean: &[f32]) -> Vec<f32> {
        let scores: Vec<f32> = self.seen.iter().take(800).map(|s| dot(&s.asked, lean)).collect();
        let usual = Usual::of(&scores);
        unit(scores.into_iter().map(|x| usual.call(x)).collect())
    }

    /// どの返し方に近い文か。呼ばれ方がいちばん似ている印と、その似かた（1が同じ）
    pub fn act(&self, profile: &[f32]) -> (usize, f32) {
        let mark = |k: usize| unit(self.seen.iter().take(800).map(|s| s.calls[k]).collect());
        let fits = (0..self.names.len()).map(|k| (k, dot(profile, &mark(k))));
        fits.fold((0, f32::MIN), |a, b| if b.1 > a.1 { b } else { a })
    }

    /// 持ち合わせの文を、その場面で言うとしたら、どう見えるか。`first` は返事の1文目か、`asked` は質問への返事か
    pub fn look(
        &self,
        scene: &Scene,
        words: &[(String, f32)],
        first: bool,
        asked: bool,
        i: usize,
    ) -> Option<(String, [f32; LOOKS])> {
        let l = &self.lines[i];
        let (text, echo) = fill(&l.text, words)?;
        let score = match l.open() {
            true => dot(&scene.asked, &self.net.said(&self.net.bag(&text))),
            false => dot(&scene.asked, &self.leans[i]),
        };
        let own = if first { l.firsts } else { l.uses - l.firsts };
        let (fits, usual) = match asked {
            true => (l.answers as f32, self.answers),
            false => ((l.uses - l.answers) as f32, 1.0 - self.answers),
        };
        let looks = [
            scene.calls[self.own[i]],
            self.usual[i].call(score),
            ((own as f32 + 0.5) / (l.uses as f32 + 1.0)).ln(),
            echo,
            f32::from(l.open()),
            self.form.marks[self.own[i]].used.ln(),
            (l.people as f32).ln(),
            ((fits + usual) / (l.uses as f32 + 1.0) / usual).ln(),
        ];
        Some((text, looks))
    }

    /// 言う文の案を、よい順に。`own` は、この返事でもう言ったこと。`told` にある文（記号を除いた形）は除く
    pub fn ideas(&self, scene: &Scene, said: &str, own: &[Idea], told: &HashSet<String>) -> Vec<Idea> {
        let words = self.words.told(said);
        let weight = self.weigh.looks;
        let acts: Vec<usize> = own.iter().map(|i| self.own[i.line]).collect();
        let echoed = own.iter().any(|i| self.lines[i.line].open());
        let idea = |i: usize| {
            // 同じ返し方と、相手の言葉のくり返しは、1つの返事に1回だけ
            if acts.contains(&self.own[i]) || (echoed && self.lines[i].open()) {
                return None;
            }
            let (text, looks) = self.look(scene, &words, own.is_empty(), asks(said), i)?;
            let score = looks.iter().zip(weight).map(|(x, w)| x * w).sum();
            let called = looks[0] * weight[0] + looks[1] * weight[1];
            (!told.contains(&bare(&text))).then_some(Idea { text, score, called, line: i })
        };
        let mut out: Vec<Idea> = (0..self.lines.len()).into_par_iter().filter_map(idea).collect();
        out.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.line.cmp(&b.line)));
        out
    }

    /// 案を、返し方の種類ごとにまとめる。よい順に `count` 種類まで
    fn steps(&self, ideas: Vec<Idea>, count: usize) -> Vec<Step> {
        let mut out: Vec<Step> = vec![];
        for idea in ideas {
            let act = self.own[idea.line];
            let room = out.len() < count;
            match out.iter_mut().find(|s| s.act == act) {
                Some(s) if s.says.len() < LIKE => s.says.push(idea.text),
                None if room => out.push(Step { act, says: vec![idea.text.clone()], best: idea }),
                _ => (),
            }
        }
        out
    }

    /// 返し方の案を、よい順に `count` 個まで。1文目の種類は、どれも違う。続けて言うほどのことがあれば、2文目の種類も決める
    pub fn ways(&self, before: &[String], told: &HashSet<String>, count: usize) -> Vec<Vec<Step>> {
        let said = before.last().map_or("", String::as_str);
        let firsts = self.steps(self.ideas(&self.read(before, &[]), said, &[], told), count);
        let own = |s: &Step| vec![s.best.text.clone()];
        self.ahead(&firsts.iter().map(|s| ask(before, &own(s))).collect::<Vec<_>>());
        let whole = |first: Step| {
            let scene = self.read(before, &own(&first));
            let mut told = told.clone();
            told.insert(bare(&first.best.text));
            let next = self.steps(self.ideas(&scene, said, std::slice::from_ref(&first.best), &told), 1);
            let next = next.into_iter().filter(|s| s.best.called >= self.weigh.more);
            std::iter::once(first).chain(next).collect()
        };
        firsts.into_par_iter().map(whole).collect()
    }

    /// 返事をする。文を1つずつ選び、続けて言うほどのことがなくなったら終える
    pub fn reply(&self, before: &[String], told: &HashSet<String>) -> Vec<Idea> {
        let mut told = told.clone();
        let mut out: Vec<Idea> = vec![];
        while out.len() < MOST {
            let own: Vec<String> = out.iter().map(|i| i.text.clone()).collect();
            let scene = self.read(before, &own);
            let said = before.last().map_or("", String::as_str);
            let Some(best) = self.ideas(&scene, said, &out, &told).into_iter().next() else { break };
            if !out.is_empty() && best.called < self.weigh.more {
                break;
            }
            told.insert(bare(&best.text));
            out.push(best);
        }
        out
    }
}

fn add(to: &mut [f32], from: &[f32]) {
    to.iter_mut().zip(from).for_each(|(a, b)| *a += b);
}

/// 借りた LLM に読ませる場面。網と同じく、直前の4つの発言までを見せる
pub fn ask(before: &[String], own: &[String]) -> Ask {
    (before[before.len().saturating_sub(4)..].to_vec(), own.to_vec())
}

fn read(net: &Net, before: &[String], own: &[String]) -> Vec<f32> {
    let bags = |texts: &[String]| -> Vec<net::Bag> { texts.iter().map(|s| net.bag(s)).collect() };
    let from = before.len().saturating_sub(4);
    let said: Vec<Vec<net::Bag>> = before[from..].iter().map(|t| bags(&sentences(t))).collect();
    let said: Vec<Vec<&net::Bag>> = said.iter().map(|u| u.iter().collect()).collect();
    let said: Vec<&[&net::Bag]> = said.iter().map(Vec::as_slice).collect();
    let own = bags(own);
    net.asked(&seats(&said, &own.iter().collect::<Vec<_>>()))
}

#[cfg(test)]
pub mod tests {
    use super::*;

    const AILS: [&str; 6] =
        ["頭が痛いです", "腰が痛いです", "足が痛いです", "歯が痛いです", "熱が出て痛いです", "風邪で頭が痛いです"];
    const TRIPS: [&str; 6] = [
        "京都に行きました",
        "沖縄に行きました",
        "北海道に行きました",
        "広島に行きました",
        "ハワイに行きました",
        "東京に行きました",
    ];

    /// 体の話には気づかい、旅行の話には感想を返す、作り物の対話
    pub fn voice() -> Voice {
        let mut rng = Rng::new(5);
        let talk = |id: u32, rng: &mut Rng| {
            let mut text = vec!["こんにちは。".to_string(), "こんにちは。".to_string()];
            for _ in 0..6 {
                let (said, reply) = match rng.below(2) {
                    0 => (*rng.pick(&AILS), *rng.pick(&["大変ですね。", "お大事に。", "それは大変ですね。"])),
                    _ => (*rng.pick(&TRIPS), *rng.pick(&["楽しそうですね。", "観光ですか？", "いいですね！"])),
                };
                text.extend([said.to_string(), reply.to_string()]);
            }
            text.extend(["ありがとうございました。"; 4].map(String::from));
            let who = [format!("聞{}", rng.below(9)), format!("話{}", rng.below(9))].to_vec();
            Talk { id, who, text, hide: vec![] }
        };
        let talks: Vec<Talk> = (0..150).map(|id| talk(id, &mut rng)).collect();
        let net = net::Config { wide: 16, least: 3, epochs: 3, ..net::Config::default() };
        Voice::learn(&talks, &Config { net, marks: 6, ..Config::default() }, 1, |_| ())
    }

    pub fn own(s: &str) -> Vec<String> {
        vec![s.to_string()]
    }

    #[test]
    fn answers_by_what_the_talk_is_about() {
        let v = voice();
        let say = |s: &str| v.reply(&own(s), &HashSet::new())[0].text.clone();
        assert!(["大変ですね。", "お大事に。", "それは大変ですね。"].contains(&say("腰が痛いです").as_str()));
        assert!(["楽しそうですね。", "観光ですか？", "いいですね！"].contains(&say("沖縄に行きました").as_str()));
        // 終わりの挨拶は、持ち合わせに入らない
        assert!(v.lines.iter().all(|l| !l.text.contains("ありがとう")));
    }

    #[test]
    fn a_kept_voice_says_the_same() {
        let v = voice();
        let kept = Voice::from_bytes(&v.to_bytes()).unwrap();
        for s in ["歯が痛いです", "ハワイに行きました", "知らない言葉です"] {
            let (a, b) = (v.reply(&own(s), &HashSet::new()), kept.reply(&own(s), &HashSet::new()));
            assert_eq!((&a[0].text, a[0].score), (&b[0].text, b[0].score));
        }
        assert!(Voice::from_bytes(&v.to_bytes()[..9000]).is_err());
    }
}
