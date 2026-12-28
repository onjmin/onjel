use onjel::human::vary;
use onjel::improve::Lesson;
use onjel::lab::{self, World};
use onjel::lang::{Prim, Val, parse_prog, parse_vals, run, show};
use onjel::rng::Rng;
use onjel::search::{Example, search};
use onjel::store::{Store, ticket};
use onjel::talk::chat::{Chat, Taught};
use onjel::{kb, table, talk};
use std::io::{BufRead, Write};
use std::path::Path;

// 探索は小さな確保を大量に繰り返すため、OS標準より速いものを使う
#[global_allocator]
static ALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

const HELP: &str = "\
onjel — 例で意図を伝えると手順を見つけ、使うほど語彙が育つ系

  onjel teach [名前]         例を見せて教える
  onjel run 名前 入力        教えた手順を使う
  onjel words                いまの語彙を見る
  onjel build [--improve]    経験から次の版を作る（--improve で学び方も直す）
  onjel show                 監査票を見る
  onjel approve 理由         承認して公開する
  onjel reject 理由          却下する（いまの版のまま）
  onjel study                対話の記録（--learn 一覧）から、雑談のしかたを学ぶ
  onjel talk                 雑談する。返事を直して教えられる（先に study が要る）

  onjel experiment 種類      learn / shift / control / improve / drift / reach / tune / dev / topics / holdout / versions / train / candidates / replay / rival / kb-gold / kb-train / kb-rival / talk-teach / talk-say / talk-weigh

値は [1,2,3] か 5 か \"abc\"（文字コードのリスト）。
  --dir フォルダ   状態の置き場所（既定は state）
  --budget 回数    1回の探索に使う素子の実行回数（既定は3000000、reach では200000）
  --data フォルダ  reach・tune・dev・topics・holdout が使う質問集の置き場所（既定は data/wtq/v1.0.2）
  --topics ファイル 表を分野に分けたファイル（topics で使う）
  --split ファイル 取り置く質問の一覧（holdout で使う）
  --versions 場所  評価の版のフォルダ（versions で使う。作り方は wtq_versions.py）
  --learn 一覧     学ぶ問題の JSONL（train で使う。作り方は m2_split.py）。study と talk-teach では、学ぶ対話（talk_split.py、talk_teach.py）
  --questions 一覧 測る問題の JSONL（train で使う）。candidates では、候補を書き出す問題（「,」で区切って並べられる）
  --ways 数        candidates で、同じ状態に着く別の手順も1つずつ数えて、この数まで書き出す
  --answers 名前=ファイル  手順を調べる答えの JSONL（replay で使う。名前は、どの系の答えか）
  --base ファイル  知識ベース（kb.json。kb- で始まる実験で使う）
  --dump ファイル  reach・dev・topics・holdout・talk-teach の結果を書き出す
  --lent コマンド  雑談で、小さな LLM を言葉の出し入れに借りる（research/prototypes/talk_words.py を動かすコマンド）
  --set 名前=値,…  tune・dev・topics・holdout の学び方を変える（rounds、rate、tasks など）";

fn main() {
    if let Err(e) = start() {
        eprintln!("{e}");
        std::process::exit(1);
    }
}

fn option(args: &mut Vec<String>, name: &str) -> Result<Option<String>, String> {
    let Some(i) = args.iter().position(|a| a == name) else { return Ok(None) };
    if i + 1 >= args.len() {
        return Err(format!("{name} の値がありません"));
    }
    args.remove(i);
    Ok(Some(args.remove(i)))
}

fn start() -> Result<(), String> {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let dir = option(&mut args, "--dir")?.unwrap_or("state".into());
    let limit = match option(&mut args, "--budget")? {
        Some(b) => Some(b.parse().map_err(|_| "--budget は正の整数にしてください")?),
        None => None,
    };
    let budget = limit.unwrap_or(3_000_000);
    let data = option(&mut args, "--data")?.unwrap_or("data/wtq/v1.0.2".into());
    let topics = option(&mut args, "--topics")?.unwrap_or("data/wtq/topics.tsv".into());
    let split = option(&mut args, "--split")?.unwrap_or("data/squall/holdout.tsv".into());
    let versions = option(&mut args, "--versions")?.unwrap_or("data/m1".into());
    let learned = option(&mut args, "--learn")?;
    let questions = option(&mut args, "--questions")?;
    let ways = match option(&mut args, "--ways")? {
        Some(n) => Some(n.parse().map_err(|_| "--ways は正の整数にしてください")?),
        None => None,
    };
    let answers = option(&mut args, "--answers")?;
    let dump = option(&mut args, "--dump")?;
    let base = option(&mut args, "--base")?;
    let lent = option(&mut args, "--lent")?;
    let set = option(&mut args, "--set")?.unwrap_or_default();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let (voice, corrections) = (Path::new(&dir).join("talk.bin"), Path::new(&dir).join("talk_lessons.jsonl"));
    let need = |x: &Option<String>, name: &str| x.clone().ok_or(format!("{name} でファイルを指定してください"));
    match args.as_slice() {
        ["study"] => return talk::trial::study(Path::new(&need(&learned, "--learn")?), &set, &voice),
        ["talk"] => return small_talk(&voice, &corrections, lent.as_deref()),
        ["experiment", "talk-say"] => {
            let questions = need(&questions, "--questions")?;
            return talk::trial::say(
                &voice,
                Path::new(&questions),
                &set,
                &corrections,
                lent.as_deref(),
                dump.as_deref(),
            );
        }
        ["experiment", "talk-weigh"] => {
            return talk::trial::weigh(&voice, Path::new(&need(&questions, "--questions")?), lent.as_deref());
        }
        ["experiment", "talk-teach"] => {
            let (learned, questions) = (need(&learned, "--learn")?, need(&questions, "--questions")?);
            let (learned, questions) = (Path::new(&learned), Path::new(&questions));
            return talk::trial::teach(learned, questions, &set, dump.as_deref(), lent.as_deref());
        }
        _ => {}
    }
    let setup = table::trial::configure(&set)?;
    if let ["experiment", kind] = args.as_slice()
        && let Some(kind) = kind.strip_prefix("kb-")
    {
        let base = kb::Base::load(Path::new(&need(&base, "--base")?))?;
        let questions = need(&questions, "--questions")?;
        let (questions, config) = (Path::new(&questions), &setup.config);
        if kind == "gold" {
            return kb::lab::gold(&base, learned.as_ref().map(Path::new), questions, &need(&dump, "--dump")?);
        }
        let learned = need(&learned, "--learn")?;
        return match kind {
            "train" => {
                kb::trial::train(&base, Path::new(&learned), questions, config, setup.seed, &need(&dump, "--dump")?)
            }
            "rival" => kb::trial::rival(&base, Path::new(&learned), questions, config),
            _ => Err("知識ベースの実験は kb-gold / kb-train / kb-rival です".into()),
        };
    }
    let store = || Store::open(&dir);
    match args.as_slice() {
        ["teach"] => teach(&store()?, None, budget),
        ["teach", name] => teach(&store()?, Some(name), budget),
        ["run", name, input @ ..] if !input.is_empty() => {
            let lessons = store()?.lessons()?;
            let l = lessons.iter().rev().find(|l| l.name.as_deref() == Some(name));
            let l = l.ok_or(format!("「{name}」はまだ教わっていません"))?;
            let input = input.join(" ");
            let out = run(&parse_prog(&l.program)?, &parse_vals(&input)?);
            println!("{}", out.map(|v| pretty(&v, input.contains('"'))).ok_or("この入力では動きません")?);
            Ok(())
        }
        ["words"] => {
            let m = store()?.live()?;
            println!("v{}　語彙 {} 語、記憶 {} 件", m.version, m.words.len(), m.memory.len());
            m.words.iter().for_each(|w| println!("  {} = {}", w.name, w.body));
            Ok(())
        }
        ["build", rest @ ..] if matches!(rest, [] | ["--improve"]) => {
            let s = store()?;
            match s.build(!rest.is_empty(), lab::BUDGET)? {
                Some(d) => {
                    println!("{}\n\n監査待ちです。approve か reject で判断してください。", ticket(&s.live()?, &d))
                }
                None => println!("いまの監査の設定により、承認なしで v{} を公開しました。", s.live()?.version),
            }
            Ok(())
        }
        ["show"] => {
            let s = store()?;
            println!("{}", ticket(&s.live()?, &s.draft()?.ok_or("監査待ちの版はありません")?));
            Ok(())
        }
        [verb @ ("approve" | "reject"), reason @ ..] => {
            let v = store()?.decide(*verb == "approve", &reason.join(" "))?;
            println!("{}しました。いまの版は v{v} です。", if *verb == "approve" { "承認" } else { "却下" });
            Ok(())
        }
        ["experiment", kind] => {
            match *kind {
                "learn" => lab::learning(World::Steady, "癖が続く"),
                "shift" => lab::learning(World::Shift, "半分で癖が入れ替わる"),
                "control" => lab::learning(World::NoHabit, "癖がない（対照）"),
                "improve" => lab::improving(World::Steady, "学び方の自己改善：癖が続く"),
                "drift" => lab::improving(World::Drift, "学び方の自己改善：40課題ごとに癖が入れ替わる"),
                "reach" => table::lab::reach(Path::new(&data), limit.unwrap_or(lab::BUDGET), dump.as_deref())?,
                "tune" => table::trial::tune(Path::new(&data), &setup, dump.as_deref())?,
                "dev" => table::trial::dev(Path::new(&data), &setup.config, dump.as_deref())?,
                "holdout" => {
                    let dump = dump.ok_or("--dump で書き出し先を指定してください")?;
                    table::holdout::run(Path::new(&data), &split, &setup, &dump)?
                }
                "versions" => {
                    let dump = dump.ok_or("--dump で書き出し先を指定してください")?;
                    table::versions::run(Path::new(&data), Path::new(&versions), &setup.config, &dump)?
                }
                "train" => {
                    let need = |x: Option<String>, name: &str| x.ok_or(format!("{name} でファイルを指定してください"));
                    let (learned, questions) = (need(learned, "--learn")?, need(questions, "--questions")?);
                    let dump = need(dump, "--dump")?;
                    let (learned, questions) = (Path::new(&learned), Path::new(&questions));
                    table::versions::train(learned, questions, &setup.config, setup.seed, &dump)?
                }
                "rival" => {
                    let (learned, questions) = (need(&learned, "--learn")?, need(&questions, "--questions")?);
                    table::versions::rival(Path::new(&learned), Path::new(&questions), &setup.config)?
                }
                "candidates" => {
                    let questions = questions.ok_or("--questions で問題の一覧を指定してください")?;
                    let dump = dump.ok_or("--dump で書き出し先を指定してください")?;
                    table::versions::candidates(&questions, learned.as_deref(), ways, &setup.config, &dump)?
                }
                "replay" => {
                    let (questions, answers) = (need(&questions, "--questions")?, need(&answers, "--answers")?);
                    let (name, answers) =
                        answers.split_once('=').ok_or("--answers は「名前=ファイル」の形にしてください")?;
                    let (size, seed, dump) = (setup.tasks, setup.seed, need(&dump, "--dump")?);
                    table::versions::replayed(Path::new(&questions), Path::new(answers), name, size, seed, &dump)?
                }
                "topics" => {
                    let dump = dump.ok_or("--dump で書き出し先を指定してください")?;
                    table::trial::topics(Path::new(&data), &topics, &setup.config, setup.seed, &dump)?
                }
                _ => {
                    return Err(
                        "実験の種類は learn / shift / control / improve / drift / reach / tune / dev / topics / holdout / versions / train / candidates / talk-teach / talk-say です"
                            .into(),
                    );
                }
            }
            Ok(())
        }
        [] | ["help" | "--help" | "-h"] => {
            println!("{HELP}");
            Ok(())
        }
        _ => Err(format!("使い方が違います。\n\n{HELP}")),
    }
}

/// 文字列で教わった場合は、文字コードのリストを文字列に戻して見せる。
fn pretty(v: &Val, text: bool) -> String {
    let chars = |xs: &[i64]| {
        xs.iter().map(|n| u32::try_from(*n).ok().and_then(char::from_u32).filter(|c| !c.is_control())).collect()
    };
    match v {
        Val::List(xs) if text => {
            let s: Option<String> = chars(xs);
            s.map_or(v.to_string(), |s| format!("\"{s}\""))
        }
        _ => v.to_string(),
    }
}

/// 端末から1行読む。終わりなら、なし
fn ask() -> Result<Option<String>, String> {
    print!("> ");
    std::io::stdout().flush().map_err(|e| e.to_string())?;
    let mut line = String::new();
    let read = std::io::stdin().lock().read_line(&mut line).map_err(|e| e.to_string())?;
    Ok((read > 0).then(|| line.trim().to_string()))
}

/// 端末で雑談する。空の行で終わる
fn small_talk(voice: &Path, corrections: &Path, lent: Option<&str>) -> Result<(), String> {
    let voice = talk::trial::load(voice, lent)
        .map_err(|e| format!("{e}\n先に onjel study で、対話の記録から学ばせてください"))?;
    let mut taught = Taught::new(&voice, talk::chat::lessons(corrections)?);
    let mut chat = Chat::default();
    println!(
        "返事がおかしいときは「/直す 言ってほしかったこと」、そう返したわけは「/なぜ」、教えたことは「/一覧」、\n取り消すには「/消す 番号」。空の行で終わります。\n"
    );
    println!("onjel: {}", talk::chat::HELLO);
    loop {
        let Some(line) = ask()?.filter(|l| !l.is_empty()) else { return Ok(()) };
        // 日本語入力のままだと「／」になり、後ろの空白も省かれやすい
        let line = line.strip_prefix('／').map(|l| format!("/{l}")).unwrap_or(line);
        let (command, rest) = ["/直す", "/なぜ", "/一覧", "/消す"]
            .into_iter()
            .find_map(|c| Some((c, line.strip_prefix(c)?)))
            .unwrap_or((&line, ""));
        match (command, rest.trim()) {
            ("/なぜ", _) => println!("{}", chat.why(&voice, &taught)),
            ("/一覧", _) => println!("{}", taught.list(&voice)),
            ("/消す", n) => match n.parse::<usize>().ok().filter(|n| (1..=taught.lessons.len()).contains(n)) {
                Some(n) => {
                    let mut lessons = taught.lessons.clone();
                    let gone = lessons.remove(n - 1);
                    talk::chat::keep(corrections, &lessons)?;
                    taught = Taught::new(&voice, lessons);
                    println!("「{}」を取り消しました。", gone.say);
                }
                None => println!("「/消す 1」のように、/一覧 に出る番号を書いてください。"),
            },
            ("/直す", "") => {
                println!("「/直す それは大変ですね。」のように、言ってほしかったことを続けて書いてください。")
            }
            ("/直す", say) => {
                let Some(lesson) = chat.lesson(say) else {
                    println!("先に、何か話しかけてください。");
                    continue;
                };
                let (new, change) = taught.change(&voice, lesson, 4);
                println!("{}\nこれで覚えますか？（y で覚える。ほかはやめる）", change.shown(&voice, &new));
                if ask()?.is_some_and(|a| matches!(a.as_str(), "y" | "Y" | "ｙ" | "はい")) {
                    talk::chat::keep(corrections, &new.lessons)?;
                    taught = new;
                    chat.mend(say);
                    println!("覚えました。\nonjel: {say}");
                } else {
                    println!("やめました。");
                }
            }
            (c, _) if c.starts_with('/') => println!("使えるのは /直す、/なぜ、/一覧、/消す です。"),
            _ => println!("onjel: {}", chat.answer(&voice, &taught, &line).text),
        }
    }
}

fn pair(line: &str) -> Result<Example, String> {
    let (i, o) = line.split_once("->").ok_or("「入力 -> 出力」の形で書いてください")?;
    (i.trim().to_string(), o.trim().to_string()).try_into()
}

fn same_types(a: &Example, b: &Example) -> bool {
    let kind = |e: &Example| e.input.iter().chain([&e.output]).map(std::mem::discriminant).collect::<Vec<_>>();
    kind(a) == kind(b)
}

fn teach(store: &Store, name: Option<&str>, budget: u64) -> Result<(), String> {
    if let Some(n) = name {
        let auto = n.strip_prefix('w').is_some_and(|d| !d.is_empty() && d.chars().all(|c| c.is_ascii_digit()));
        if n.is_empty() || n.contains(char::is_whitespace) || Prim::from_name(n).is_some() || auto {
            return Err(format!("「{n}」は名前に使えません（空白を含む名前、素子の名前、w1 の形は不可）"));
        }
    }
    let mind = store.live()?;
    let c = mind.compile()?;
    println!("例を「入力 -> 出力」で教えてください（例: [1,2,3] -> [3,2,1]）。u で直前の例を取り消し、q でやめます。");
    let mut examples: Vec<Example> = Vec::new();
    let mut guess: Option<Vec<Prim>> = None;
    let mut text = false;
    let mut rng = Rng::new(store.lessons()?.len() as u64);
    let stdin = std::io::stdin();
    loop {
        print!("> ");
        std::io::stdout().flush().map_err(|e| e.to_string())?;
        let mut line = String::new();
        if stdin.lock().read_line(&mut line).map_err(|e| e.to_string())? == 0 {
            println!();
            return Ok(());
        }
        match line.trim() {
            "" => continue,
            "q" => return Ok(()),
            "u" => {
                examples.pop();
                guess = None;
                println!("残りの例は{}個です。", examples.len());
                continue;
            }
            "y" => {
                let Some(prog) = &guess else {
                    println!("まだ手順を見つけていません。例を教えてください。");
                    continue;
                };
                let l = Lesson { name: name.map(Into::into), program: show(prog), examples: examples.clone() };
                store.add_lesson(&l)?;
                println!("覚えました（例は{}個）。build で次の版に反映できます。", examples.len());
                return Ok(());
            }
            s => match pair(s) {
                Err(e) => {
                    println!("{e}");
                    continue;
                }
                Ok(e) if examples.iter().any(|x| x.input == e.input && x.output != e.output) => {
                    println!("同じ入力に、前と違う出力が付いています。前の例が誤りなら u で取り消してください。");
                    continue;
                }
                Ok(e) if examples.first().is_some_and(|x| !same_types(x, &e)) => {
                    println!("これまでの例と、値の種類が違います。");
                    continue;
                }
                Ok(e) => {
                    text |= s.contains('"');
                    if !examples.contains(&e) {
                        examples.push(e);
                    }
                }
            },
        }
        let (found, work) = search(&c, &examples, budget);
        let Some(found) = found else {
            guess = None;
            println!("例に合う手順が見つかりません（仕事量 {work}）。例を足しても見つかりにくいので、");
            println!("例に誤りがないか確かめるか、もっと小さな手順に分けて先に教えてください。");
            continue;
        };
        let words: Vec<&str> = found.toks.iter().map(|t| mind.name(*t)).collect();
        println!("考えた手順: {}　（仕事量 {work}）", words.join(" "));
        if found.toks.len() != found.prog.len() {
            println!("  素子で書くと: {}", show(&found.prog));
        }
        let mut shown: Vec<Vec<Val>> = examples.iter().map(|e| e.input.clone()).collect();
        for _ in 0..50 {
            if shown.len() >= examples.len() + 3 {
                break;
            }
            let i = vary(&examples, &mut rng);
            if shown.contains(&i) {
                continue;
            }
            if let Some(o) = run(&found.prog, &i) {
                let input: Vec<String> = i.iter().map(|v| pretty(v, text)).collect();
                println!("  {} -> {}", input.join(" "), pretty(&o, text));
                shown.push(i);
            }
        }
        println!("合っていれば y、違う行があれば正しい「入力 -> 出力」を教えてください。");
        guess = Some(found.prog);
    }
}
