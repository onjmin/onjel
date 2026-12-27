//! 版の保存と監査。
//!
//! ```text
//! live.json      いま有効な版（公開済み）
//! draft.json     監査待ちの版
//! lessons.jsonl  教わった課題の記録
//! audit.jsonl    監査の記録（追記のみ）
//! versions/      公開した版の控え
//! ```
//!
//! 監査の要否や項目は自己記述の側にあるが、参照するのは常に live の設定なので、
//! draft で監査が書き換わっていても、いまの監査を通るまで効力を持たない。

use crate::improve::{ENOUGH, Lesson, Measure, propose, replay, weaker};
use crate::lang::parse_prog;
use crate::mind::{Item, Mind};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

type Res<T> = Result<T, String>;

pub struct Store {
    dir: PathBuf,
}

/// 監査待ちの版と、その根拠になった測定。
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Draft {
    pub mind: Mind,
    /// (いまの学び方, 新しい学び方)。経験が足りなければ測らない。
    pub measured: Option<(Measure, Measure)>,
}

#[derive(Serialize)]
struct Entry<'a> {
    unix_time: u64,
    decision: &'a str,
    reason: &'a str,
    from: u32,
    draft: &'a Draft,
}

fn read<T: DeserializeOwned>(p: &Path) -> Res<Option<T>> {
    match fs::read_to_string(p) {
        Ok(s) => serde_json::from_str(&s).map(Some).map_err(|e| format!("{} を読めません: {e}", p.display())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(format!("{} を開けません: {e}", p.display())),
    }
}

/// 途中で止まっても壊れたファイルが残らないように、別名で書いてから置き換える。
fn write<T: Serialize>(p: &Path, v: &T) -> Res<()> {
    let tmp = p.with_extension("tmp");
    let text = serde_json::to_string_pretty(v).map_err(|e| e.to_string())?;
    fs::write(&tmp, text + "\n")
        .and_then(|_| fs::rename(&tmp, p))
        .map_err(|e| format!("{} に書けません: {e}", p.display()))
}

fn append<T: Serialize>(p: &Path, v: &T) -> Res<()> {
    let line = serde_json::to_string(v).map_err(|e| e.to_string())? + "\n";
    let mut f = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(p)
        .map_err(|e| format!("{} を開けません: {e}", p.display()))?;
    f.write_all(line.as_bytes()).map_err(|e| e.to_string())
}

impl Store {
    pub fn open(dir: impl Into<PathBuf>) -> Res<Store> {
        let dir = dir.into();
        fs::create_dir_all(dir.join("versions")).map_err(|e| format!("{} を作れません: {e}", dir.display()))?;
        Ok(Store { dir })
    }

    fn at(&self, name: &str) -> PathBuf {
        self.dir.join(name)
    }

    pub fn live(&self) -> Res<Mind> {
        Ok(read(&self.at("live.json"))?.unwrap_or_default())
    }

    pub fn draft(&self) -> Res<Option<Draft>> {
        read(&self.at("draft.json"))
    }

    pub fn lessons(&self) -> Res<Vec<Lesson>> {
        let p = self.at("lessons.jsonl");
        let text = match fs::read_to_string(&p) {
            Ok(s) => s,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(vec![]),
            Err(e) => return Err(format!("{} を開けません: {e}", p.display())),
        };
        let parse = |(i, line): (usize, &str)| {
            let bad = |e: String| format!("{} の{}行目を読めません: {e}", p.display(), i + 1);
            let l: Lesson = serde_json::from_str(line).map_err(|e| bad(e.to_string()))?;
            parse_prog(&l.program).map_err(bad)?;
            Ok(l)
        };
        text.lines().enumerate().filter(|(_, l)| !l.trim().is_empty()).map(parse).collect()
    }

    pub fn add_lesson(&self, l: &Lesson) -> Res<()> {
        append(&self.at("lessons.jsonl"), l)
    }

    /// 経験から次の版を作る。監査で止まるなら Some、自動で公開したなら None を返す。
    pub fn build(&self, improve: bool, budget: u64) -> Res<Option<Draft>> {
        if self.draft()?.is_some() {
            return Err("監査待ちの版があります。approve か reject をするまで、次の版は作れません".into());
        }
        let live = self.live()?;
        let draft = draft(&live, &self.lessons()?, improve, budget)?;
        if live.audit.stops_at(draft.mind.version) {
            write(&self.at("draft.json"), &draft)?;
            return Ok(Some(draft));
        }
        self.publish(&live, &draft, "自動", "いまの監査の設定では、この版に承認は不要")?;
        Ok(None)
    }

    fn publish(&self, live: &Mind, draft: &Draft, decision: &str, reason: &str) -> Res<()> {
        self.log(live, draft, decision, reason)?;
        write(&self.at("versions").join(format!("v{}.json", draft.mind.version)), &draft.mind)?;
        write(&self.at("live.json"), &draft.mind)
    }

    fn log(&self, live: &Mind, draft: &Draft, decision: &str, reason: &str) -> Res<()> {
        let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
        append(&self.at("audit.jsonl"), &Entry { unix_time: now, decision, reason, from: live.version, draft })
    }

    pub fn decide(&self, approve: bool, reason: &str) -> Res<u32> {
        let draft = self.draft()?.ok_or("監査待ちの版はありません")?;
        if reason.trim().is_empty() {
            return Err("判断の理由を書いてください".into());
        }
        let live = self.live()?;
        if approve {
            self.publish(&live, &draft, "承認", reason)?;
        } else {
            self.log(&live, &draft, "却下", reason)?;
        }
        fs::remove_file(self.at("draft.json")).map_err(|e| format!("draft.json を消せません: {e}"))?;
        Ok(if approve { draft.mind.version } else { live.version })
    }
}

/// 経験から次の版の案を作る。保存も公開もしない。
pub fn draft(live: &Mind, lessons: &[Lesson], improve: bool, budget: u64) -> Res<Draft> {
    if lessons.is_empty() {
        return Err("まだ経験がありません。先に teach で教えてください".into());
    }
    let enough = lessons.len() >= ENOUGH;
    if improve && !enough {
        return Err(format!("学び方の改善には、教わった課題が{ENOUGH}件以上必要です（いま{}件）", lessons.len()));
    }
    let (mind, measured) = if improve {
        let p = propose(live, lessons, budget, live.version as u64 + 1);
        (p.mind, Some((p.before, p.after)))
    } else {
        let m = enough.then(|| replay(live, lessons, budget).0);
        (live.clone(), m.map(|m| (m, m)))
    };
    let progs: Vec<_> = lessons.iter().map(|l| parse_prog(&l.program)).collect::<Res<_>>()?;
    let mut mind = mind.learn(&progs);
    mind.version = live.version + 1;
    mind.adopt_names(lessons);
    mind.compile()?;
    Ok(Draft { mind, measured })
}

/// 監査票。いま有効な版が定めた項目だけを載せる。
pub fn ticket(live: &Mind, draft: &Draft) -> String {
    let new = &draft.mind;
    let mut out = vec![format!("監査票　v{} → v{}", live.version, new.version)];
    if live.audit.items.contains(&Item::Measure) {
        out.push("\n■ 測定（過去の課題の再演。選ぶのに使った課題なので、実際より良く出やすい）".into());
        match &draft.measured {
            None => out.push(format!("  経験が{ENOUGH}件未満のため、測っていません")),
            Some((a, b)) if a == b => out.push(format!("  学び方は変えていません。{}", line(a))),
            Some((a, b)) => {
                out.extend([format!("  いまの学び方　{}", line(a)), format!("  新しい学び方　{}", line(b))])
            }
        }
    }
    if live.audit.items.contains(&Item::Words) {
        out.push("\n■ 語彙".into());
        let has = |m: &Mind, body: &str| m.words.iter().any(|w| w.body == body);
        let added = new.words.iter().filter(|w| !has(live, &w.body)).map(|w| format!("  ＋ {} = {}", w.name, w.body));
        let lost = live.words.iter().filter(|w| !has(new, &w.body)).map(|w| format!("  － {} = {}", w.name, w.body));
        out.extend(added.chain(lost));
        out.push(format!("  合計 {} 語（前の版は {} 語）", new.words.len(), live.words.len()));
    }
    if live.audit.items.contains(&Item::Changes) {
        out.push("\n■ 自分についての設定".into());
        let diff = |name: &str, a: String, b: String| (a != b).then(|| format!("  {name}\n    前 {a}\n    後 {b}"));
        let changes: Vec<String> = [
            diff("学び方", json(&live.learner), json(&new.learner)),
            diff("採点", json(&live.judge), json(&new.judge)),
            diff("改善手順", json(&live.improve), json(&new.improve)),
            diff("監査", json(&live.audit), json(&new.audit)),
        ]
        .into_iter()
        .flatten()
        .collect();
        if changes.is_empty() {
            out.push("  変更なし".into());
        }
        out.extend(changes);
        if weaker(&live.audit, &new.audit) {
            out.push("  ※ この版を承認すると、次から監査が弱くなります".into());
        }
    }
    out.join("\n")
}

fn line(m: &Measure) -> String {
    format!(
        "例の数 {:.2}　解けた割合 {:.0}%　仕事量 予算の{:.0}%（{}課題）",
        m.examples,
        m.solved * 100.0,
        m.work * 100.0,
        m.tasks
    )
}

fn json<T: Serialize>(v: &T) -> String {
    serde_json::to_string(v).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn store(name: &str) -> Store {
        let dir = std::env::temp_dir().join(format!("onjel-test-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        Store::open(dir).unwrap()
    }

    fn lesson(name: Option<&str>, program: &str) -> Lesson {
        let e = ("[3,1,2]".to_string(), "[1]".to_string()).try_into().unwrap();
        Lesson { name: name.map(Into::into), program: program.into(), examples: vec![e] }
    }

    #[test]
    fn 承認するまで有効にならず_却下で消える() {
        let s = store("gate");
        assert!(s.build(false, 1000).is_err(), "経験なし");
        for (n, p) in
            [(Some("倍"), "[ 2 * ]map"), (None, "[ 2 * ]map rev"), (None, "sort [ 2 * ]map"), (None, "[ 2 * ]map sum")]
        {
            s.add_lesson(&lesson(n, p)).unwrap();
        }
        let d = s.build(false, 1000).unwrap().expect("監査で止まる");
        assert_eq!(d.mind.words[0].name, "倍", "教わった名前を語彙に使う");
        assert_eq!(s.live().unwrap(), Mind::default());
        assert!(s.build(false, 1000).is_err(), "監査待ちの間は進めない");
        assert!(s.decide(true, " ").is_err(), "理由が要る");

        assert_eq!(s.decide(false, "試し").unwrap(), 0);
        assert!(s.draft().unwrap().is_none() && s.live().unwrap() == Mind::default());
        assert!(s.decide(true, "x").is_err(), "待っている版がない");

        s.build(false, 1000).unwrap();
        assert_eq!(s.decide(true, "良い").unwrap(), 1);
        assert_eq!(s.live().unwrap(), d.mind);
        assert_eq!(fs::read_to_string(s.at("audit.jsonl")).unwrap().lines().count(), 2);
        fs::remove_dir_all(&s.dir).unwrap();
    }

    #[test]
    fn 監査の変更は承認後の版から効く() {
        let s = store("audit");
        s.add_lesson(&lesson(None, "rev")).unwrap();
        let mut d = s.build(false, 1000).unwrap().unwrap();
        d.mind.audit.require_approval = false;
        d.mind.audit.items.clear();
        write(&s.at("draft.json"), &d).unwrap();
        // まだ今の監査が使われるので、弱体化が監査票に載る
        assert!(ticket(&s.live().unwrap(), &d).contains("監査が弱くなります"));
        s.decide(true, "弱体化を承知で承認").unwrap();
        assert!(s.build(false, 1000).unwrap().is_none(), "次の版からは止まらない");
        assert_eq!(s.live().unwrap().version, 2);
        fs::remove_dir_all(&s.dir).unwrap();
    }
}
