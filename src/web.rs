//! ブラウザーの画面（`web/`）からの入口。端末からの入口は `main.rs`。
//!
//! 画面が状態をすべて持ち、発言のたびに渡してくる。こちらは何も覚えない。
//! [`answer`] が、1回分の受け答えを JSON の文字列で行う。

use crate::human::vary;
use crate::improve::Lesson;
use crate::lab::BUDGET;
use crate::lang::{Prim, Val, parse_prog, parse_vals, run, show};
use crate::mind::Mind;
use crate::rng::Rng;
use crate::search::{Example, search};
use crate::store::{Draft, draft, ticket};
use serde::{Deserialize, Serialize};
use unicode_normalization::UnicodeNormalization;

/// ほかの入力で試して見せる数
const TRIES: usize = 3;

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum Ask {
    /// 発言を読んで答える
    Say { chat: Chat, message: String },
    /// これまでの例で、いまの版に考え直させる
    Think { chat: Chat },
    /// 手順に付ける名前として使えるか
    Name { name: String },
    /// 経験から次の版の案を作る
    Build { mind: Option<Mind>, lessons: Vec<Lesson> },
}

/// 1つのチャットの状態
#[derive(Deserialize)]
struct Chat {
    /// いまの版。まだ何も学んでいなければ無い。
    mind: Option<Mind>,
    lessons: Vec<Lesson>,
    examples: Vec<Example>,
    /// 文字列で教わっているか
    text: bool,
    /// いま考えている手順
    program: Option<String>,
    budget: u64,
}

#[derive(Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum Reply {
    /// 例から手順を考えた
    Thought {
        examples: Vec<Example>,
        text: bool,
        /// 画面に出す形の例
        shown: Vec<(String, String)>,
        /// 新しい出力に直したので、使わなくなった例
        replaced: Vec<(String, String)>,
        work: u64,
        found: Option<Guess>,
    },
    /// 手順を使った結果。動かなければ output は無い。
    Ran {
        name: Option<String>,
        input: String,
        output: Option<String>,
    },
    /// 名前として使える
    Named {
        name: String,
    },
    Built {
        draft: Box<Draft>,
        ticket: String,
    },
    /// 例でも値でもない文章
    Unread,
    /// 形が違うなどで、受け付けられない
    Refused {
        reason: String,
    },
}

#[derive(Serialize)]
struct Guess {
    program: String,
    /// 1つ目の例での動き。値が1つに定まるところで区切った、(語の並び, 値)。
    steps: Vec<(Vec<String>, String)>,
    /// ほかの入力で試した、(入力, 出力)
    tries: Vec<(String, String)>,
}

/// 1回分の受け答え
pub fn answer(ask: &str) -> String {
    let reply = serde_json::from_str(ask).map_err(|e| e.to_string()).and_then(|a| match a {
        Ask::Say { chat, message } => say(chat, &message),
        Ask::Think { chat } => think(chat, vec![]),
        Ask::Name { name } => usable(plain(&name).trim()),
        Ask::Build { mind, lessons } => {
            let live = mind.unwrap_or_default();
            let draft = draft(&live, &lessons, false, BUDGET)?;
            Ok(Reply::Built { ticket: ticket(&live, &draft), draft: Box::new(draft) })
        }
    });
    serde_json::to_string(&reply.unwrap_or_else(|reason| Reply::Refused { reason })).unwrap_or_default()
}

/// 例なら教わり、値だけなら手順を使う。文章は読めない。
fn say(mut chat: Chat, message: &str) -> Result<Reply, String> {
    let message = plain(message);
    let lines: Vec<&str> = message.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
    if !message.contains("->") {
        return apply(&chat, &lines.join(" "));
    }
    let mut replaced = Vec::new();
    for line in lines {
        let e = pair(line)?;
        let same = chat.examples.iter().position(|x| x.input == e.input);
        let mut others = chat.examples.iter().enumerate().filter(|(i, _)| Some(*i) != same);
        if others.next().is_some_and(|(_, x)| kinds(x) != kinds(&e)) {
            return Err("これまでの例と、値の種類が違います。別の手順なら、新しいチャットで教えてください。".into());
        }
        chat.text |= line.contains('"');
        match same {
            None => chat.examples.push(e),
            Some(i) if chat.examples[i].output != e.output => {
                replaced.push(std::mem::replace(&mut chat.examples[i], e));
            }
            Some(_) => {}
        }
    }
    think(chat, replaced)
}

fn think(chat: Chat, replaced: Vec<Example>) -> Result<Reply, String> {
    let Chat { mind, lessons, examples, text, budget, .. } = chat;
    let mind = mind.unwrap_or_default();
    let first = examples.first().ok_or("まだ例がありません。")?;
    let (found, work) = search(&mind.compile()?, &examples, budget);
    let found = match found {
        None => None,
        Some(f) => {
            let mut steps = Vec::new();
            let (mut names, mut prog): (Vec<String>, Vec<Prim>) = Default::default();
            for t in &f.toks {
                names.push(mind.name(*t).into());
                match (*t as usize).checked_sub(Prim::ALL.len()) {
                    Some(i) => prog.extend(parse_prog(&mind.words[i].body)?),
                    None => prog.push(Prim::ALL[*t as usize]),
                }
                if let Some(v) = run(&prog, &first.input) {
                    steps.push((std::mem::take(&mut names), pretty(&v, text)));
                }
            }
            let seed = (lessons.len() * 100 + examples.len()) as u64;
            Some(Guess { program: show(&f.prog), steps, tries: tries(&f.prog, &examples, text, seed) })
        }
    };
    let list = |es: &[Example]| es.iter().map(|e| (all(&e.input, text), pretty(&e.output, text))).collect();
    Ok(Reply::Thought { shown: list(&examples), replaced: list(&replaced), examples, text, work, found })
}

/// 見せた例に似た、新しい入力で試す。
fn tries(prog: &[Prim], examples: &[Example], text: bool, seed: u64) -> Vec<(String, String)> {
    let mut rng = Rng::new(seed);
    let mut used: Vec<Vec<Val>> = examples.iter().map(|e| e.input.clone()).collect();
    let mut out = Vec::new();
    for _ in 0..50 {
        let i = vary(examples, &mut rng);
        if out.len() == TRIES || used.contains(&i) {
            continue;
        }
        if let Some(o) = run(prog, &i) {
            out.push((all(&i, text), pretty(&o, text)));
            used.push(i);
        }
    }
    out
}

/// 「名前 値」なら覚えた手順を、「値」だけならいま考えている手順を使う。
fn apply(chat: &Chat, message: &str) -> Result<Reply, String> {
    let (head, rest) = message.split_once(char::is_whitespace).unwrap_or((message, ""));
    let known = chat.lessons.iter().rev().find(|l| l.name.as_deref() == Some(head));
    let value = message.starts_with(|c: char| c.is_ascii_digit() || "[\"-".contains(c));
    let (name, program, input) = match (known, &chat.program) {
        (Some(_), _) if rest.is_empty() => {
            return Err(format!("「{head} [1,2,3]」のように、名前の後ろに入力を書いてください。"));
        }
        (Some(l), _) => (Some(head.to_string()), &l.program, rest),
        _ if !value => return Ok(Reply::Unread),
        (None, Some(p)) => (None, p, message),
        (None, None) => return Err("まだ手順がありません。先に「入力 -> 出力」の形で例を見せてください。".into()),
    };
    let text = input.contains('"');
    let input = parse_vals(input)?;
    let output = run(&parse_prog(program)?, &input).map(|v| pretty(&v, text));
    Ok(Reply::Ran { name, input: all(&input, text), output })
}

/// 日本語入力のままの記号を、読める形にそろえる。引用符の中は変えない。
fn plain(s: &str) -> String {
    let mut out = String::new();
    let mut quoted = false;
    for c in s.chars() {
        match c {
            '"' | '“' | '”' | '＂' => {
                quoted = !quoted;
                out.push('"');
            }
            '\n' => {
                quoted = false;
                out.push(c);
            }
            _ if quoted => out.push(c),
            '→' | '⇒' => out.push_str("->"),
            '−' => out.push('-'),
            '、' => out.push(','),
            _ => out.extend(c.nfkc()),
        }
    }
    out.replace("=>", "->")
}

fn pair(line: &str) -> Result<Example, String> {
    let (i, o) = line.split_once("->").ok_or("「入力 -> 出力」の形で、1行に1つずつ書いてください。")?;
    (i.trim().to_string(), o.trim().to_string()).try_into()
}

fn kinds(e: &Example) -> Vec<std::mem::Discriminant<Val>> {
    e.input.iter().chain([&e.output]).map(std::mem::discriminant).collect()
}

fn usable(n: &str) -> Result<Reply, String> {
    let auto = n.strip_prefix('w').is_some_and(|d| !d.is_empty() && d.chars().all(|c| c.is_ascii_digit()));
    if n.is_empty() || n.contains(char::is_whitespace) || Prim::from_name(n).is_some() || auto {
        return Err(format!("「{n}」は名前に使えません（空白を含む名前、素子の名前、w1 の形は不可）"));
    }
    Ok(Reply::Named { name: n.into() })
}

fn all(vals: &[Val], text: bool) -> String {
    vals.iter().map(|v| pretty(v, text)).collect::<Vec<_>>().join(" ")
}

/// 文字列で教わった場合は、文字コードのリストを文字列に戻して見せる。
fn pretty(v: &Val, text: bool) -> String {
    let Val::List(xs) = v else { return v.to_string() };
    let s: Option<String> =
        xs.iter().map(|n| u32::try_from(*n).ok().and_then(char::from_u32).filter(|c| !c.is_control())).collect();
    s.filter(|_| text).map_or(v.to_string(), |s| format!("\"{s}\""))
}

/// 画面との文字列の受け渡し。場所を用意し、頼みを書いてもらい、返事の場所と長さを返す。
#[cfg(target_family = "wasm")]
mod glue {
    fn give(bytes: Vec<u8>) -> *mut u8 {
        Box::into_raw(bytes.into_boxed_slice()).cast()
    }

    /// # Safety
    /// `at` と `len` は [`give`] で渡したものに限る。
    unsafe fn take(at: *mut u8, len: usize) -> Box<[u8]> {
        unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(at, len)) }
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn room(len: usize) -> *mut u8 {
        give(vec![0; len])
    }

    /// # Safety
    /// `at` は `room(len)` で用意した場所に限る。
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn ask(at: *mut u8, len: usize) -> u64 {
        let ask = unsafe { take(at, len) };
        let reply = super::answer(&String::from_utf8_lossy(&ask)).into_bytes();
        let len = reply.len() as u64;
        (give(reply) as u64) << 32 | len
    }

    /// # Safety
    /// `at` と `len` は `ask` が返したものに限る。
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn free(at: *mut u8, len: usize) {
        drop(unsafe { take(at, len) });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};

    fn chat(examples: &Value, more: Value) -> Value {
        let mut c = json!({
            "mind": null, "lessons": [], "examples": examples, "text": false, "program": null, "budget": 300_000,
        });
        c.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
        c
    }

    fn ask(v: Value) -> Value {
        serde_json::from_str(&answer(&v.to_string())).unwrap()
    }

    fn say(c: Value, message: &str) -> Value {
        ask(json!({ "kind": "say", "chat": c, "message": message }))
    }

    #[test]
    fn 例から手順を見つけ_値を渡すと使う() {
        let r = say(chat(&json!([]), json!({})), "[1,2,3] -> [3,2,1]\n\n[5,9] -> [9,5]");
        assert_eq!(r["found"]["program"], "rev");
        assert_eq!(r["found"]["steps"], json!([[["rev"], "[3,2,1]"]]));
        assert_eq!((r["examples"].as_array().unwrap().len(), r["found"]["tries"].as_array().unwrap().len()), (2, 3));
        let ran = say(chat(&r["examples"], json!({ "program": "rev" })), "[7,8]");
        assert_eq!((&ran["kind"], &ran["output"]), (&json!("ran"), &json!("[8,7]")));
        // 名前を付けて覚えた手順は、別のチャットからも使える
        let lessons = json!([{ "name": "逆順", "program": "rev", "examples": r["examples"] }]);
        let ran = say(chat(&json!([]), json!({ "lessons": lessons })), "逆順　\"あいう\"");
        assert_eq!((&ran["name"], &ran["output"]), (&json!("逆順"), &json!("\"ういあ\"")));
    }

    #[test]
    fn 日本語入力のままでも読み_引用符の中は変えない() {
        assert_eq!(plain("［１、−２］　→　３"), "[1,-2] -> 3");
        assert_eq!(plain("“Ａ→、” => ＂ｂ＂"), "\"Ａ→、\" -> \"ｂ\"");
        let r = say(chat(&json!([]), json!({})), "“おんＪ” → “Ｊんお”");
        assert_eq!((&r["text"], &r["shown"][0][1]), (&json!(true), &json!("\"Ｊんお\"")));
    }

    #[test]
    fn 同じ入力の例は_新しい出力に直す() {
        let r = say(chat(&json!([["[1,2]", "3"]]), json!({})), "[1,2] -> [2,1]");
        assert_eq!((&r["replaced"], &r["examples"]), (&json!([["[1,2]", "3"]]), &json!([["[1,2]", "[2,1]"]])));
        let r = say(chat(&json!([["[1,2]", "3"], ["[4]", "4"]]), json!({})), "[1,2] -> [2,1]");
        assert!(r["reason"].as_str().unwrap().contains("値の種類が違います"));
    }

    #[test]
    fn 読めない発言を見分ける() {
        let c = || chat(&json!([]), json!({}));
        assert_eq!(say(c(), "リストを逆順にして")["kind"], "unread");
        assert!(say(c(), "[1,2]")["reason"].as_str().unwrap().contains("まだ手順がありません"));
        assert!(say(c(), "[1,2 -> 3")["reason"].as_str().unwrap().contains("] がありません"));
        assert!(say(c(), "[1] -> 1\nです")["reason"].as_str().unwrap().contains("1行に1つずつ"));
        assert_eq!(ask(json!({ "kind": "name", "name": " ＡＢ " }))["name"], "AB");
        assert_eq!(ask(json!({ "kind": "name", "name": "rev" }))["kind"], "refused");
        assert!(answer("{").contains("refused"));
    }

    #[test]
    fn 次の版を作ると_似た課題を少ない仕事量で解く() {
        let lines = "[1,2,3] -> [6,4,2]\n[5,0] -> [0,10]";
        let before = say(chat(&json!([]), json!({})), lines);
        let lessons = json!([{ "name": "倍", "program": "[ 2 * ]map", "examples": [["[1]", "[2]"]] }]);
        let built = ask(json!({ "kind": "build", "mind": null, "lessons": lessons }));
        assert!(built["ticket"].as_str().unwrap().starts_with("監査票　v0 → v1"));
        let after = say(chat(&json!([]), json!({ "mind": built["draft"]["mind"], "lessons": lessons })), lines);
        assert_eq!(after["found"]["program"], before["found"]["program"]);
        assert!(after["work"].as_u64() < before["work"].as_u64(), "{} → {}", before["work"], after["work"]);
    }
}
