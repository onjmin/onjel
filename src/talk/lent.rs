//! 他者が作った小さな LLM を借りて、言葉の出し入れだけに使う（research/21 の 21.13）。
//!
//! 頼むのは2つだけ。会話や返事を読ませて、意味の向き（数の並び）を受け取ることと、onjel が決めた返し方を、相手の話に合う文に
//! してもらうこと。何を言うかは決めさせない。部品は別のプログラムとして動かし、JSON を1行ずつやり取りする。
//! 部品は research/prototypes/talk_words.py。

use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Read, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

/// 一度に読ませる場面の数
const ONCE: usize = 512;

/// 読んでもらう場面。これまでの発言（最後が相手）と、この返事でもう言った文
pub type Ask = (Vec<String>, Vec<String>);
/// 文にしてもらう頼み。これまでの発言は、最後が相手
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Job {
    /// 返し方の、1文ごとの見本に沿って書く
    Like(Vec<String>, Vec<Vec<String>>),
    /// 決めた1文目に続けて書く
    After(Vec<String>, String),
}
/// 返事を読んでもらう頼み。これまでの発言（最後が相手）と、そこで言うかもしれない返事
pub type Trial = (Vec<String>, Vec<String>);

pub struct Lent {
    child: Child,
    to: Option<ChildStdin>,
    from: BufReader<ChildStdout>,
}

impl Lent {
    /// 部品を動かす。`command` は空白で区切る
    pub fn start(command: &str) -> Result<Lent, String> {
        let mut words = command.split_whitespace();
        let program = words.next().ok_or("--lent に、部品を動かすコマンドを書いてください")?;
        let made = Command::new(program).args(words).stdin(Stdio::piped()).stdout(Stdio::piped()).spawn();
        let mut child = made.map_err(|e| format!("言葉の部品（{program}）を動かせません：{e}"))?;
        let (to, from) = (child.stdin.take(), BufReader::new(child.stdout.take().unwrap()));
        Ok(Lent { child, to, from })
    }

    fn ask(&mut self, what: &Value) -> Result<Value, String> {
        let stopped = |e: String| format!("言葉の部品が止まりました：{e}");
        let to = self.to.as_mut().unwrap();
        writeln!(to, "{what}").and_then(|_| to.flush()).map_err(|e| stopped(e.to_string()))?;
        let mut line = String::new();
        self.from.read_line(&mut line).map_err(|e| stopped(e.to_string()))?;
        serde_json::from_str(&line)
            .map_err(|_| stopped(if line.is_empty() { "答えがありません".into() } else { line }))
    }

    /// 数の並びで答えが返る頼み。`count` は、返ってくるはずの並びの数
    fn vectors(&mut self, what: &Value, count: usize) -> Result<Vec<Vec<f32>>, String> {
        let head = self.ask(what)?;
        let size = |k: &str| head[k].as_u64().map(|n| n as usize).ok_or(format!("読めない答えです：{head}"));
        let (n, wide) = (size("n")?, size("wide")?);
        if n != count {
            return Err(format!("{count}個を頼んで、{n}個の答えが来ました"));
        }
        let mut bytes = vec![0; n * wide * 4];
        self.from.read_exact(&mut bytes).map_err(|e| format!("言葉の部品が止まりました：{e}"))?;
        let all: Vec<f32> = bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
        Ok(all.chunks_exact(wide).map(<[f32]>::to_vec).collect())
    }

    /// 場面ごとの、意味の向き
    pub fn feel(&mut self, scenes: &[Ask], mut tell: impl FnMut(usize)) -> Result<Vec<Vec<f32>>, String> {
        let mut out = Vec::with_capacity(scenes.len());
        for some in scenes.chunks(ONCE) {
            let all: Vec<Value> = some.iter().map(|s| json!({ "before": s.0, "own": s.1 })).collect();
            out.extend(self.vectors(&json!({ "feel": all }), some.len())?);
            tell(out.len());
        }
        Ok(out)
    }

    /// そこでその返事を言い終えたときの、意味の向き。頼みごとに、返事の数だけ返す
    pub fn weigh(&mut self, trials: &[Trial], mut tell: impl FnMut(usize)) -> Result<Vec<Vec<Vec<f32>>>, String> {
        let mut out = Vec::with_capacity(trials.len());
        for some in trials.chunks(ONCE) {
            let all: Vec<Value> = some.iter().map(|t| json!({ "before": t.0, "says": t.1 })).collect();
            let mut got = self.vectors(&json!({ "weigh": all }), some.iter().map(|t| t.1.len()).sum())?.into_iter();
            out.extend(some.iter().map(|t| got.by_ref().take(t.1.len()).collect::<Vec<_>>()));
            tell(out.len());
        }
        Ok(out)
    }

    /// 頼みごとに、返事の全体。書けなければ空
    pub fn write(&mut self, jobs: &[Job]) -> Result<Vec<String>, String> {
        let mut out = vec![String::new(); jobs.len()];
        for what in ["write", "more"] {
            let one = |(i, j): (usize, &Job)| match j {
                Job::Like(before, way) if what == "write" => {
                    Some((i, String::new(), json!({ "before": before, "way": way })))
                }
                Job::After(before, first) if what == "more" => {
                    Some((i, first.clone(), json!({ "before": before, "first": first })))
                }
                _ => None,
            };
            let own: Vec<(usize, String, Value)> = jobs.iter().enumerate().filter_map(one).collect();
            if own.is_empty() {
                continue;
            }
            let got = self.ask(&json!({ what: own.iter().map(|x| &x.2).collect::<Vec<_>>() }))?;
            let texts: Vec<(String, f32)> =
                serde_json::from_value(got["texts"].clone()).map_err(|_| format!("読めない答えです：{got}"))?;
            if texts.len() != own.len() {
                return Err(format!("{}個を頼んで、{}個の答えが来ました", own.len(), texts.len()));
            }
            own.iter().zip(texts).for_each(|((i, first, _), (text, _))| out[*i] = format!("{first}{text}"));
        }
        Ok(out)
    }
}

impl Drop for Lent {
    fn drop(&mut self) {
        // 入り口を閉じると、部品は自分で終わる
        self.to = None;
        let _ = self.child.wait();
    }
}
