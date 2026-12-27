//! 雑談の相手をする。これまでのやり取りを覚え、直されたら、次から似た場面でもそう返す。

use super::decide::{Rule, Scene};
use super::lines::{fill, shown};
use super::net::dot;
use super::text::{bare, dig, join, sentences};
use super::voice::Voice;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::path::Path;

/// 会話を始めるときの挨拶
pub const HELLO: &str = "こんにちは。よろしくお願いします。";
/// これより短い文（「そうですね」など）は、くり返してもよい
const SHORT: usize = 6;

/// 呼ばれ方がこれ以上似ている文は、同じことを言っているとみなす。「大変ですね」と「つらいですね」は0.90、
/// 「頑張ってください」と「お大事にしてください」は0.82だった
const ALIKE: f32 = 0.85;

/// 人が直した例。`before` は直前までの発言、`say` は言うべきだったこと
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Lesson {
    pub before: Vec<String>,
    pub say: String,
}

/// 似た返し方を教わった例の集まりと、そこから作った規則
pub struct Habit {
    /// 記録にも似た返し方があれば、その印の番号
    pub act: Option<usize>,
    /// もとになった例の番号
    pub lessons: Vec<usize>,
    pub rule: Rule,
    /// 規則の点がこれ以上の場面で使う
    pub least: f32,
}

/// 人に直されたこと、全部
#[derive(Default)]
pub struct Taught {
    pub lessons: Vec<Lesson>,
    pub habits: Vec<Habit>,
}

/// 直しを受け入れると、何が変わるか
pub struct Change {
    pub habit: usize,
    /// 記録の場面のうち、この返し方をするようになる割合
    pub share: f32,
    /// 返事が変わる、記録の場面の例。相手の発言と、いまの返事、新しい返事
    pub cases: Vec<(String, String, String)>,
}

impl Taught {
    pub fn new(voice: &Voice, lessons: Vec<Lesson>) -> Taught {
        let scenes: Vec<Scene> = lessons.par_iter().map(|l| voice.read(&l.before, &[])).collect();
        let leans: Vec<Vec<f32>> = lessons.par_iter().map(|l| voice.lean(&l.say)).collect();
        let profiles: Vec<Vec<f32>> = leans.par_iter().map(|v| voice.profile(v)).collect();
        // 似た返事を教わった例は、1つの規則にまとめる
        let mut groups: Vec<Vec<usize>> = vec![];
        for i in 0..lessons.len() {
            match groups.iter_mut().find(|g| dot(&profiles[g[0]], &profiles[i]) >= ALIKE) {
                Some(g) => g.push(i),
                None => groups.push(vec![i]),
            }
        }
        let starts: Vec<&Scene> =
            voice.views.iter().zip(&voice.seen).filter(|v| v.0.own.is_empty()).map(|v| v.1).collect();
        let habit = |own: Vec<usize>| {
            let some: Vec<(&Scene, &Vec<f32>)> = own.iter().map(|j| (&scenes[*j], &leans[*j])).collect();
            let rule = Rule::new(&voice.form, &some, &voice.seen);
            let mut scores: Vec<f32> = starts.par_iter().map(|s| rule.score(s)).collect();
            scores.sort_by(|a, b| b.total_cmp(a));
            let least = scores[((scores.len() as f32 * voice.weigh.share) as usize).min(scores.len() - 1)];
            let (act, near) = voice.act(&profiles[own[0]]);
            Habit { act: (near >= ALIKE).then_some(act), lessons: own, rule, least }
        };
        let habits = groups.into_iter().map(habit).collect();
        Taught { lessons, habits }
    }

    /// その場面で使う規則。教わったときと同じことを言われたら必ず使い、ほかでは、いちばん強く当てはまるものを使う
    pub fn find(&self, scene: &Scene, said: &str) -> Option<usize> {
        let said = bare(said);
        let same = |l: &Lesson| l.before.last().is_some_and(|s| bare(s) == said);
        if let Some(i) = self.lessons.iter().rposition(same) {
            return self.habits.iter().position(|h| h.lessons.contains(&i));
        }
        let over = |h: &Habit| h.rule.score(scene) - h.least;
        let all = (0..self.habits.len()).map(|i| (i, over(&self.habits[i]))).filter(|x| x.1 >= 0.0);
        all.max_by(|a, b| a.1.total_cmp(&b.1)).map(|x| x.0)
    }

    /// 教わった返事のうち、この場面にいちばん合うもの。相手の言葉を使った返事は、いまの相手の言葉に入れ替える。
    /// どれももう言ったなら、同じ返し方の、何人もが使った別の文を選ぶ
    pub fn say(
        &self,
        voice: &Voice,
        habit: usize,
        scene: &Scene,
        said: &str,
        told: &HashSet<String>,
    ) -> Option<String> {
        let words = voice.words.told(said);
        let h = &self.habits[habit];
        let ways = h.lessons.iter().rev().filter_map(|i| {
            let l = &self.lessons[*i];
            let own = voice.words.find(l.before.last().map_or("", String::as_str));
            let open = own.iter().find_map(|w| dig(&l.say, w)).unwrap_or(l.say.clone());
            fill(&open, &words).map(|x| x.0).filter(|s| !told.contains(&bare(s)))
        });
        let best = ways.map(|s| (dot(&scene.asked, &voice.lean(&s)), s)).max_by(|a, b| a.0.total_cmp(&b.0));
        // 似た返し方が記録になければ、ふだんの決め方に任せる
        let same = || voice.ideas(scene, said, &[], told).into_iter().find(|i| Some(voice.own[i.line]) == h.act);
        best.map(|x| x.1).or_else(|| same().map(|i| i.text))
    }
}

/// 返事と、そう返したわけ
#[derive(Clone, Debug)]
pub struct Reply {
    pub text: String,
    /// 使った規則の番号。ふだんの決め方なら、なし
    pub habit: Option<usize>,
    /// ふだんの決め方で選んだ、文ごとの返し方
    pub acts: Vec<usize>,
}

/// 直されたことを使って返事をする
pub fn reply(voice: &Voice, taught: &Taught, before: &[String], told: &HashSet<String>) -> Reply {
    let scene = voice.read(before, &[]);
    let last = before.last().map_or("", String::as_str);
    if let Some(h) = taught.find(&scene, last) {
        if let Some(text) = taught.say(voice, h, &scene, last, told) {
            return Reply { text, habit: Some(h), acts: vec![] };
        }
    }
    let ideas = voice.reply(before, told);
    let text = join(ideas.iter().map(|i| i.text.as_str()));
    let acts = ideas.iter().map(|i| voice.own[i.line]).collect();
    Reply { text: if text.is_empty() { "…".into() } else { text }, habit: None, acts }
}

#[derive(Default)]
pub struct Chat {
    /// 交互の発言。最後は onjel の発言
    said: Vec<String>,
    /// もう言った文
    told: HashSet<String>,
    /// 最後の返事
    pub last: Option<Reply>,
}

impl Chat {
    /// 返事をして、やり取りを覚える
    pub fn answer(&mut self, voice: &Voice, taught: &Taught, message: &str) -> Reply {
        self.said.push(message.to_string());
        let out = reply(voice, taught, &self.said, &self.told);
        self.keep(out.clone());
        out
    }

    fn keep(&mut self, r: Reply) {
        let all = sentences(&r.text).iter().map(|s| bare(s)).chain([bare(&r.text)]).collect::<Vec<_>>();
        self.told.extend(all.into_iter().filter(|s| s.chars().count() >= SHORT));
        self.said.push(r.text.clone());
        self.last = Some(r);
    }

    /// 最後の返事を直してもらったときの例
    pub fn lesson(&self, say: &str) -> Option<Lesson> {
        let before = self.said.split_last().filter(|x| !x.1.is_empty())?.1;
        let from = before.len().saturating_sub(4);
        Some(Lesson { before: before[from..].to_vec(), say: say.to_string() })
    }

    /// 最後の返事を、直してもらった言い方に差し替える
    pub fn mend(&mut self, say: &str) {
        self.said.pop();
        self.keep(Reply { text: say.to_string(), habit: None, acts: vec![] });
    }

    /// 最後の返事の、わけ
    pub fn why(&self, voice: &Voice, taught: &Taught) -> String {
        let Some((reply, before)) = self.last.as_ref().zip(self.said.split_last()).map(|(r, x)| (r, x.1)) else {
            return "先に、何か話しかけてください。".into();
        };
        let scene = voice.read(before, &[]);
        let name = |k: &usize| shown(&voice.names[*k]);
        let marks: Vec<String> = scene.marks.iter().take(5).map(name).collect();
        let how = match reply.habit.and_then(|h| taught.habits.get(h)) {
            Some(h) => {
                let why: Vec<String> =
                    h.rule.why(&scene).iter().take(3).map(|(k, x)| format!("{} {x:+.1}", name(k))).collect();
                format!("あなたに教わった返し方です。決め手：{}", why.join("、"))
            }
            None if reply.acts.is_empty() => "あなたに直してもらった返事です。".into(),
            None => {
                let acts: Vec<String> = reply.acts.iter().map(|k| format!("「{}」", name(k))).collect();
                format!("記録で、こういう話によく返されていた言い方から選びました：{}の仲間", acts.join("と"))
            }
        };
        format!("こう返されやすい話だと読みました：{}\n{how}", marks.join("／"))
    }
}

/// 教わったことを読む。まだなければ空
pub fn lessons(from: &Path) -> Result<Vec<Lesson>, String> {
    let fail = |e: &dyn std::fmt::Display| format!("{}: {e}", from.display());
    match std::fs::read_to_string(from) {
        Ok(text) => text.lines().map(|l| serde_json::from_str(l).map_err(|e| fail(&e))).collect(),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(vec![]),
        Err(e) => Err(fail(&e)),
    }
}

/// 教わったことを、1行に1つずつ書く
pub fn keep(to: &Path, lessons: &[Lesson]) -> Result<(), String> {
    let text: String = lessons.iter().map(|l| serde_json::to_string(l).unwrap() + "\n").collect();
    std::fs::write(to, text).map_err(|e| format!("{}: {e}", to.display()))
}

impl Change {
    /// 人が確かめて決めるための説明
    pub fn shown(&self, voice: &Voice, taught: &Taught) -> String {
        let cases: String = self.cases.iter().map(|(s, a, b)| format!("\n  「{s}」\n     いま {a}　→　{b}")).collect();
        format!(
            "{}\n記録の場面の {:.1}% で、この返し方になります。変わる例：{cases}",
            taught.shown(voice, self.habit),
            100.0 * self.share
        )
    }
}

impl Taught {
    /// `lesson` を足すと何が変わるかを、記録の場面で確かめる
    pub fn change(&self, voice: &Voice, lesson: Lesson, most: usize) -> (Taught, Change) {
        let new = Taught::new(voice, self.lessons.iter().cloned().chain([lesson]).collect());
        let last = new.lessons.len() - 1;
        let habit = new.habits.iter().position(|h| h.lessons.contains(&last)).unwrap();
        let starts: Vec<usize> = (0..voice.views.len()).filter(|i| voice.views[*i].own.is_empty()).collect();
        let said = |i: usize| voice.views[i].before.last().map_or("", String::as_str);
        let used: Vec<usize> =
            starts.par_iter().copied().filter(|i| new.find(&voice.seen[*i], said(*i)) == Some(habit)).collect();
        let mut best = used.clone();
        let score = |i: &usize| new.habits[habit].rule.score(&voice.seen[*i]);
        best.sort_by(|a, b| score(b).total_cmp(&score(a)));
        let none = HashSet::new();
        let case = |i: &usize| {
            let before = &voice.views[*i].before;
            let (a, b) = (reply(voice, self, before, &none).text, reply(voice, &new, before, &none).text);
            (a != b).then(|| (before.last().cloned().unwrap_or_default(), a, b))
        };
        let cases = best.iter().filter_map(case).take(most).collect();
        (new, Change { habit, share: used.len() as f32 / starts.len().max(1) as f32, cases })
    }

    /// 規則を人が読める形で
    pub fn shown(&self, voice: &Voice, habit: usize) -> String {
        let h = &self.habits[habit];
        let says: Vec<String> = h.lessons.iter().map(|i| format!("「{}」", self.lessons[*i].say)).collect();
        let marks: Vec<String> =
            h.rule.key().iter().take(5).map(|(k, x)| format!("{} {x:+.1}", shown(&voice.names[*k]))).collect();
        format!("{}と返す話の、決め手：{}", says.join(""), marks.join("、"))
    }

    pub fn list(&self, voice: &Voice) -> String {
        if self.lessons.is_empty() {
            return "まだ何も教わっていません。".into();
        }
        let lesson = |(i, l): (usize, &Lesson)| {
            format!("{}. 「{}」に「{}」", i + 1, l.before.last().map_or("", String::as_str), l.say)
        };
        let lessons = self.lessons.iter().enumerate().map(lesson);
        lessons.chain((0..self.habits.len()).map(|h| self.shown(voice, h))).collect::<Vec<_>>().join("\n")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::talk::voice::tests::{own, voice};

    #[test]
    fn a_correction_reaches_scenes_like_it_and_can_be_undone() {
        let mut v = voice();
        // 作り物の対話では、体の話をされる場面が、4つに1つある
        v.weigh.share = 0.2;
        let none = HashSet::new();
        let say = |t: &Taught, s: &str| reply(&v, t, &own(s), &none).text;
        let plain = Taught::default();
        let lesson = Lesson { before: own("頭が痛いです"), say: "無理しないでくださいね。".into() };
        let (new, change) = plain.change(&v, lesson, 3);
        assert_eq!(say(&new, "頭が痛いです"), "無理しないでくださいね。");
        assert_eq!(say(&new, "腰が痛いです"), "無理しないでくださいね。");
        assert_eq!(say(&new, "沖縄に行きました"), say(&plain, "沖縄に行きました"));
        assert!(change.share > 0.0 && change.shown(&v, &new).contains("無理しないでくださいね。"));
        assert!(new.habits[0].rule.key()[0].1 > 0.0);
        // 例を消して作り直すと、元に戻る
        assert_eq!(say(&Taught::new(&v, vec![]), "頭が痛いです"), say(&plain, "頭が痛いです"));
    }

    #[test]
    fn does_not_say_the_same_thing_twice() {
        let (v, mut chat) = (voice(), Chat::default());
        let taught =
            Taught::new(&v, vec![Lesson { before: own("頭が痛いです"), say: "無理しないでくださいね。".into() }]);
        let replies = [(); 3].map(|_| chat.answer(&v, &taught, "頭が痛いです").text);
        assert_eq!(replies[0], "無理しないでくださいね。");
        assert!(replies[1] != replies[0] && replies[2] != replies[0]);
    }

    #[test]
    fn keeps_lessons_as_lines_people_can_read() {
        let file = std::env::temp_dir().join(format!("onjel-lessons-{}.jsonl", std::process::id()));
        assert_eq!(lessons(&file).unwrap(), vec![]);
        let some = vec![Lesson { before: own("頭が痛いです"), say: "お大事に。".into() }];
        keep(&file, &some).unwrap();
        assert!(std::fs::read_to_string(&file).unwrap().contains("お大事に。"));
        assert_eq!(lessons(&file).unwrap(), some);
        std::fs::remove_file(&file).unwrap();
    }
}
