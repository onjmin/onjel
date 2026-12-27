// 画面。状態はすべてここで持ち、このブラウザーにだけ保存する。
// onjel の本体が返すのは手順と値だけで、文はすべてこのファイルに書いてある。

/** 1回に考える量（素子の実行回数）。端末の teach の既定と同じ。 */
const BUDGET = 3_000_000;
/** 本体が使うメモリがこれを超えたら、作り直して空ける（バイト）。 */
const HEAVY = 64 * 1024 * 1024;
const KEY = "onjel-chat";
const SAMPLE = "[1,2,3] -> [3,2,1]";

/** 案内に出す課題。first がある課題は、先にそれを教えて次の版にすると解ける。 */
const TASKS = [
  { name: "逆順", about: "リストを逆順にする", say: SAMPLE, use: "[7,8,9,1]" },
  { name: "さかさ言葉", about: "言葉をさかさに読む", say: '"おんじぇる" -> "るぇじんお"', use: '"たけやぶ"' },
  {
    name: "偶数だけ残す",
    about: "リストから偶数だけ残す",
    say: "[1,2,3,4,5,6] -> [2,4,6]\n[7,8,10] -> [8,10]",
    use: "[4,9,12,1]",
  },
  {
    name: "偶数の合計",
    about: "偶数だけを合計する（まだ解けません）",
    say: "[1,2,3,4] -> 6\n[5,8,10] -> 18\n[6,6,1,4] -> 16\n[1,3,5] -> 0",
    use: "[2,9,2]",
    first: "偶数だけ残す",
  },
];

/** 素子の読み方（src/lang.rs） */
const READS = {
  "+": "足す", "-": "引く", "*": "掛ける", "/": "割る（余りが 0 以上になる商）", "%": "割った余り（0 以上）",
  "=": "等しければ 1、違えば 0", "<": "小さければ 1、違えば 0",
  max: "大きいほう。リストなら最大", min: "小さいほう。リストなら最小",
  dup: "同じ値をもう1つ置く", swap: "2つの値を入れ替える", pop: "いちばん上の値を捨てる",
  rev: "逆順にする", sort: "小さい順に並べる", uniq: "重複を除く", len: "個数を数える", sum: "合計する",
  head: "先頭を取る", last: "末尾を取る", take: "先頭から、その個数だけ取る", skip: "先頭から、その個数だけ除く",
  cat: "2つのリストをつなぐ", iota: "0 から、その数の手前までを並べる", wrap: "値1つのリストにする",
  "[": "ここから、要素ごとに計算する", "]map": "計算した値を並べる", "]keep": "計算した値が 0 でない要素だけ残す",
};

// ---- 状態 ----

const blank = () => ({ mind: null, lessons: [], draft: null, audits: [], chats: [], open: null });
let s = load();
/** 考えている最中なら、そのチャットと始めた時刻 */
let busy = null;

function load() {
  try {
    const saved = { ...blank(), ...JSON.parse(localStorage.getItem(KEY)) };
    // 考えている途中で閉じたチャット
    saved.chats.filter((c) => c.log.at(-1)?.kind === "you").forEach((c) => c.log.push({ kind: "stopped" }));
    return saved;
  } catch {
    return blank();
  }
}

function save() {
  try {
    localStorage.setItem(KEY, JSON.stringify(s));
  } catch {
    // 保存できない環境でも、開いている間は使える
  }
}

const version = () => s.mind?.version ?? 0;
const current = () => s.chats.find((c) => c.id === s.open);
const learned = (id) => s.lessons.find((l) => l.id === id);
const taught = (name) => s.lessons.some((l) => l.name === name);
/** まだ版に入っていない経験の数 */
const unread = () => s.lessons.filter((l) => l.since == null).length;
const taskOf = (c) => TASKS.find((t) => t.name === c.task);
const lastThought = (c) => c.log.findLast((m) => m.kind === "thought");

// ---- 本体（別のスレッド） ----

class Stopped extends Error {}

const onjel = {
  waits: [],
  start() {
    this.worker?.terminate();
    this.worker = new Worker(new URL("worker.js?v=dev", import.meta.url), { type: "module" });
    this.worker.onmessage = ({ data }) => {
      const wait = this.waits.shift();
      if (data.size > HEAVY && !this.waits.length) this.start();
      if (data.error) wait?.reject(new Error(data.error));
      else wait?.resolve(data.reply);
    };
    // スレッドを読み込めないときは、次に頼まれるまで作り直さない
    this.worker.onerror = () => {
      this.worker = null;
      this.drop(new Error("worker"));
    };
  },
  ask(request) {
    if (!this.worker) this.start();
    return new Promise((resolve, reject) => {
      this.waits.push({ resolve, reject });
      this.worker.postMessage(request);
    });
  },
  stop() {
    this.start();
    this.drop(new Stopped());
  },
  drop(why) {
    this.waits.splice(0).forEach((w) => w.reject(why));
  },
};

/** onjel に頼み、返事をチャットに加える。was は、前に考えたときの記録。 */
async function turn(c, request, was) {
  const start = performance.now();
  // 覚えた後に届いた例は、新しい手順の例として読む
  const fresh = c.done && request.kind === "say";
  busy = { chat: c, start };
  draw();
  let m;
  try {
    const { mind, lessons } = s;
    const { examples, text } = fresh ? { examples: [], text: false } : c;
    const chat = { mind, lessons, examples, text, program: c.program, budget: BUDGET };
    m = await onjel.ask({ ...request, chat: { ...chat, ...request.chat } });
  } catch (e) {
    m = { kind: e instanceof Stopped ? "stopped" : "broken" };
  }
  busy = null;
  if (m.kind === "thought") {
    const { examples, ...rest } = m;
    Object.assign(c, { examples, text: m.text, program: m.found?.program ?? null, done: false });
    if (fresh) Object.assign(c, { task: null, lesson: null });
    m = { ...rest, ms: performance.now() - start, version: version(), was };
  } else if (m.kind === "ran") {
    m.name ??= c.done ? learned(c.lesson)?.name : null;
  } else if (m.kind === "built") {
    s.draft = m.draft;
    m = { kind: "ticket", ticket: m.ticket, from: version(), to: m.draft.mind.version, count: request.lessons.length };
    request.lessons.forEach((l) => (l.draft = m.to));
  }
  add(c, m);
  // 取り入れなかった発言は、入力欄に戻す
  const lost = request.kind === "say" && !["thought", "ran", "unread"].includes(m.kind);
  if (lost && c.id === s.open && !$("text").value) write(request.message.trim(), true);
}

// ---- できること ----

function begin(task) {
  const c = { id: crypto.randomUUID(), task: task?.name, log: [], examples: [], text: false, program: null, done: false };
  s.chats.unshift(c);
  s.open = c.id;
  draw(true);
  return c;
}

function send(message, task) {
  if (busy || !message.trim()) return;
  const c = (!task && current()) || begin(task);
  c.title ??= task?.name ?? message.trim().split("\n")[0];
  add(c, { kind: "you", text: message.trim() });
  turn(c, { kind: "say", message });
}

function rethink(c) {
  if (busy) return;
  const { version, work, found } = lastThought(c);
  if (c.id !== s.open) go(c);
  add(c, { kind: "you", text: "考え直して" });
  turn(c, { kind: "think" }, { version, work, found: !!found });
}

function forget(c, i) {
  if (busy) return;
  const [input, output] = lastThought(c).shown[i];
  add(c, { kind: "you", text: `例 ${input} -> ${output} を取り消して` });
  turn(c, { kind: "think", chat: { examples: c.examples.filter((_, j) => j !== i) } });
}

function approve(c) {
  // 考え直して覚えたときは、前のものと入れ替える
  const old = learned(c.lesson);
  const id = crypto.randomUUID();
  const lesson = { id, name: old?.name ?? taskOf(c)?.name, program: c.program, examples: c.examples };
  s.lessons = [...s.lessons.filter((l) => l !== old), lesson];
  Object.assign(c, { lesson: id, done: true });
  add(c, { kind: "you", text: "合っている" });
  add(c, { kind: "learned", lesson: id, name: lesson.name, input: lastThought(c).shown[0][0] });
}

/** 名前を付ける。使えない名前なら、その理由を返す。 */
async function rename(c, m, name) {
  const r = await onjel.ask({ kind: "name", name }).catch(() => ({ reason: "もう一度試してください。" }));
  if (r.kind !== "named") return r.reason;
  const lesson = learned(m.lesson);
  if (!lesson) return "この手順は、後で覚え直したものに入れ替わりました。";
  lesson.name = m.name = c.title = r.name;
  redraw(c, m);
}

function build() {
  if (busy) return;
  const c = current() ?? begin();
  c.title ??= "次の版";
  add(c, { kind: "you", text: "次の版を作って" });
  turn(c, { kind: "build", mind: s.mind, lessons: s.lessons });
}

function decide(c, m, ok, reason) {
  m.verdict = { ok, reason };
  s.audits.push({ from: m.from, to: m.to, ok, reason });
  if (ok) {
    s.mind = s.draft.mind;
    s.lessons.filter((l) => l.draft === m.to).forEach((l) => (l.since ??= m.to));
  }
  s.draft = null;
  redraw(c, m);
}

/** 次にできること。[文, 動き] を、勧めたい順に並べる。 */
function nexts(c) {
  const [last, t, task] = [c.log.at(-1), lastThought(c), taskOf(c)];
  if (!last || (last.kind === "ticket" && !last.verdict)) return [];
  const done = ["learned", "ran", "ticket"].includes(last.kind);
  const old = (m) => m && m.version !== version();
  const out = [];
  // 前の版で解けなかったほかの課題
  const stuck = s.chats.find((o) => o !== c && old(lastThought(o)) && !lastThought(o).found);
  if (done && stuck) out.push([`「${stuck.title}」に戻って考え直す`, () => rethink(stuck)]);
  if (old(t)) out.push([`v${version()} で考え直す`, () => rethink(c)]);
  const first = t && !t.found && !taught(task?.first) && TASKS.find((x) => x.name === task?.first);
  if (first) out.push([`先に「${first.name}」を教える`, () => send(first.say, first)]);
  if (last.kind === "learned" && task) out.push([`「${task.name}」を使う`, () => send(task.use)]);
  if (done && !s.draft && unread()) out.push(["次の版を作る", build]);
  const next = TASKS.find((x) => !taught(x.name) && !s.chats.some((o) => o.task === x.name));
  if (done && next) out.push([`「${next.name}」を教える`, () => send(next.say, next)]);
  return out.slice(0, 3);
}

// ---- 部品 ----

const $ = (id) => document.getElementById(id);

function el(tag, props, ...kids) {
  const e = Object.assign(document.createElement(tag), props);
  e.append(...kids.flat(9).filter((k) => k != null && k !== false));
  return e;
}

function icon(name) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  const use = document.createElementNS("http://www.w3.org/2000/svg", "use");
  use.setAttribute("href", `#i-${name}`);
  svg.setAttribute("aria-hidden", "true");
  svg.append(use);
  return svg;
}

const p = (...kids) => el("p", {}, kids);
const code = (text) => el("code", {}, text);
const button = (text, onclick, className = "pill") => el("button", { type: "button", className, onclick }, text);
const count = (n) => `${n.toLocaleString("ja-JP")} 回`;
const seconds = (ms) => (ms < 100 ? `${Math.ceil(ms)} ミリ秒` : `${(ms / 1000).toFixed(1)} 秒`);

function token(name) {
  const word = s.mind?.words.find((w) => w.name === name);
  const read = word ? `覚えた手順：${word.body}` : READS[name] ?? (/^\d+$/.test(name) ? `数 ${name} を置く` : "前の版の語彙");
  return el("span", { className: word ? "word" : "", title: read }, name);
}

function copy(text) {
  const b = el("button", { type: "button", className: "copy" }, icon("copy"), "コピー");
  b.onclick = async () => {
    await navigator.clipboard.writeText(text).catch(() => {});
    b.replaceChildren(icon("yes"), "コピーしました");
    setTimeout(() => b.replaceChildren(icon("copy"), "コピー"), 1500);
  };
  return b;
}

// ---- 発言の表示 ----

const views = {
  you: (m) => el("div", { className: "bubble" }, m.text),

  thought(m, c) {
    const { found, was } = m;
    const before = was && `前は v${was.version} で、${count(was.work)}${was.found ? "でした。" : "試しても見つかりませんでした。"}`;
    return [
      el("p", { className: "quiet" }, `${seconds(m.ms)}考えました（v${m.version}・素子を ${count(m.work)}実行）`),
      m.replaced.map(([i, o]) => p("前の例 ", code(`${i} -> ${o}`), " は、新しい出力に直しました。")),
      found ? p("例に合う手順を見つけました。", before) : p("例に合う手順が見つかりませんでした。", before),
      found ? guess(found, m) : p("例に誤りがないか確かめるか、もっと小さな手順に分けて、先に新しいチャットで教えてください。"),
      seen(m, c),
      found && el("div", { className: "act" }, button([icon("yes"), "合っている"], () => approve(c), "pill main")),
    ];
  },

  learned(m, c) {
    if (m.name) {
      const how = code(`${m.name} ${m.input}`);
      return p(`「${m.name}」を覚えました。どのチャットからでも、`, how, " のように送ると使えます。");
    }
    const error = el("p", { className: "bad", role: "alert" });
    const input = el("input", { placeholder: "例：逆順", ariaLabel: "手順の名前", required: true, maxLength: 40 });
    const form = el("form", { className: "line" }, input, el("button", { className: "pill" }, "名前を付ける"));
    form.onsubmit = async (e) => {
      e.preventDefault();
      error.textContent = (await rename(c, m, input.value)) ?? "";
    };
    return [p("覚えました。名前を付けておくと、「名前 入力」でいつでも使えます。"), form, error];
  },

  ran: (m) => [
    p(m.name ? `「${m.name}」を使いました。` : "いまの手順を使いました。", !m.output && "この入力では動きません。"),
    m.output && el("div", { className: "flow big" }, code(m.input), "→", code(m.output)),
  ],

  ticket(m, c) {
    const out = [
      p(`教わった手順 ${m.count} 件から、v${m.to} の案を作りました。公開する前に、監査をお願いします。`),
      el("pre", { className: "sheet", tabIndex: 0 }, m.ticket),
    ];
    if (m.verdict) {
      const { ok, reason } = m.verdict;
      const now = ok
        ? `承認しました。いまの版は v${m.to} です。覚えた手順によく出る並びを、先に試すようになりました。`
        : `却下しました。いまの版は v${m.from} のままです。`;
      return [...out, p(now, el("span", { className: "quiet" }, `（理由：${reason}）`))];
    }
    const reason = el("input", { value: "内容を確かめた", required: true, maxLength: 200 });
    const form = el("form", { className: "line" }, el("label", {}, "判断の理由", reason));
    form.append(el("button", { className: "pill main", value: "yes" }, "承認する"));
    form.append(el("button", { className: "pill", value: "no" }, "却下する"));
    form.onsubmit = (e) => {
      e.preventDefault();
      if (reason.value.trim()) decide(c, m, e.submitter?.value !== "no", reason.value.trim());
    };
    return [...out, form];
  },

  unread: () => [
    p("文章はまだ読めません。してほしいことを、「入力 -> 出力」の例で見せてください。1行に1つずつ書きます。"),
    p("たとえば「リストを逆順にして」なら、こう書きます。"),
    el("div", { className: "line" }, code(SAMPLE), el("div", { className: "act" }, button("この例を送る", () => send(SAMPLE)))),
  ],

  refused: (m) => [p(m.reason), el("p", { className: "quiet" }, '値は [1,2,3] か 5 か "abc" の形で書きます。')],
  stopped: () => p("途中で止めました。いまの発言は、まだ取り入れていません。"),
  broken: () => p("onjel の本体が動きませんでした。もう一度送っても動かなければ、ページを読み込み直してください。"),
};

function guess(found, m) {
  const words = found.steps.flatMap(([names]) => names);
  const reads = [...new Set(words)].map((w) => {
    const t = token(w);
    return [el("dt", {}, t), el("dd", {}, t.title)];
  });
  return [
    el("div", { className: "code" },
      el("div", { className: "bar" }, "手順", copy(found.program)),
      el("pre", { tabIndex: 0 }, words.flatMap((w) => [token(w), " "])),
    ),
    el("div", { className: "flow" }, code(m.shown[0][0]), found.steps.map(([names, value]) => [
      el("span", { className: "step" }, names.join(" ")), code(value),
    ])),
    el("details", {}, el("summary", {}, "読み方"), el("dl", {}, reads)),
    found.tries.length > 0 && p("ほかの入力では、こうなります。違う行があれば、正しい答えを教えてください。"),
    el("ul", { className: "tries" }, found.tries.map(([input, output]) => el("li", {},
      el("span", { className: "flow" }, code(input), "→", code(output)),
      el("span", { className: "act" }, button("違う", () => write(`${input} -> `, true))),
    ))),
  ];
}

/** 見せた例の一覧。最後の返事でだけ、取り消せる。 */
function seen(m, c) {
  const undo = (i) => el("span", { className: "act" }, button("取り消す", () => forget(c, i)));
  return el("details", {}, el("summary", {}, `見せた例 ${m.shown.length} 件`), el("ul", { className: "tries" },
    m.shown.map(([input, output], i) => el("li", {},
      el("span", { className: "flow" }, code(input), "→", code(output)),
      m.shown.length > 1 && undo(i),
    )),
  ));
}

// ---- 描画 ----

const shown = new WeakMap();

function view(c, m) {
  const who = m.kind === "you" ? "あなた" : "onjel";
  const e = el("article", { className: `turn ${m.kind}`, ariaLabel: who }, views[m.kind](m, c));
  shown.set(m, e);
  return e;
}

function add(c, m) {
  c.log.push(m);
  const e = c.id === s.open && view(c, m);
  if (e) $("log").append(e);
  draw();
  if (e) scroll(e);
}

function redraw(c, m) {
  const old = shown.get(m);
  if (old?.isConnected) old.replaceWith(view(c, m));
  draw();
  scroll(shown.get(m));
}

function go(c) {
  s.open = c?.id ?? null;
  document.body.classList.remove("side-open");
  draw(true);
}

/** 発言の先頭が見えるところまで動かす。短い発言なら、いちばん下になる。 */
function scroll(e) {
  const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
  $("log").scrollTo({ top: e.offsetTop - 16, behavior: calm ? "auto" : "smooth" });
}

/** 画面を状態に合わせる。all なら、開いているチャットの発言も描き直す。 */
function draw(all) {
  save();
  const c = current();
  document.body.classList.toggle("empty", !c);
  document.body.classList.toggle("busy", !!busy);
  document.title = c?.title ? `${c.title} - onjel` : "onjel";
  if (all) {
    const hello = [el("h1", {}, "何を教えますか？"), p("例を「入力 -> 出力」で見せると、onjel が手順を自分で見つけます。")];
    $("log").replaceChildren(...(c ? c.log.map((m) => view(c, m)) : [el("div", { className: "hello" }, hello)]));
    $("log").scrollTop = $("log").scrollHeight;
  }
  wait(busy?.chat === c && busy?.start);
  $("who").replaceChildren("onjel ", el("span", {}, `v${version()}`), icon("more"));
  $("list").replaceChildren(...s.chats.map((o) => {
    const b = button(o.title ?? "新しいチャット", () => go(o), "row");
    if (o === c) b.setAttribute("aria-current", "page");
    return b;
  }));
  growth();

  const cards = TASKS.map((t) => {
    const [about, first] = [el("b", {}, t.about), el("span", {}, t.say.split("\n")[0])];
    return button([about, first], () => send(t.say, t), "card");
  });
  $("next").replaceChildren(...(busy ? [] : c ? nexts(c).map(([text, act]) => button(text, act)) : cards));
  $("next").className = c ? "" : "cards";
  $("send").replaceChildren(icon(busy ? "stop" : "send"));
  $("send").ariaLabel = busy ? "考えるのを止める" : "送る";
  $("send").disabled = !busy && !$("text").value.trim();
  // 押したボタンが消えたら、入力欄に移る
  if (document.activeElement === document.body && !touch.matches) $("text").focus();
}

/** 左下の、経験と版のまとめ */
function growth() {
  const words = s.mind?.words.length ?? 0;
  const holder = s.draft && s.chats.find((c) => c.log.some((m) => m.kind === "ticket" && !m.verdict));
  const make = holder ? button("監査票を見る", () => go(holder)) : button("次の版を作る", () => (go(current()), build()));
  make.disabled = !!busy || !(holder || unread());
  const state = holder ? "監査を待っている版があります" : unread() ? `新しい経験が ${unread()} 件あります` : "新しい経験はありません";
  $("growth").replaceChildren(p(`覚えた手順 ${s.lessons.length} 件・語彙 ${words} 語`), p(state), make);
}

let ticking;
/** 考えている間の表示。start は、考え始めた時刻。 */
function wait(start) {
  $("log").querySelector(".waiting")?.remove();
  clearInterval(ticking);
  $("log").ariaBusy = String(!!start);
  if (!start) return;
  const time = el("span", { ariaHidden: "true" });
  const e = el("div", { className: "turn waiting" }, el("span", { className: "shine" }, "考えています"), time);
  $("log").append(e);
  scroll(e);
  ticking = setInterval(() => (time.textContent = seconds(performance.now() - start)), 100);
}

function about() {
  const list = (items, none) => (items.length ? el("dl", {}, items) : el("p", { className: "quiet" }, none));
  const pair = (a, b) => [el("dt", {}, a), el("dd", {}, code(b))];
  const reset = button("最初からやり直す", () => {
    if (!reset.dataset.sure) {
      reset.dataset.sure = "yes";
      reset.textContent = "手順とチャットをすべて消す";
      return;
    }
    if (busy) onjel.stop();
    s = blank();
    $("about").close();
    go(null);
  });
  $("about").replaceChildren(
    el("div", { className: "bar" },
      el("h2", { id: "about-title" }, `いまの onjel（v${version()}）`),
      el("button", { type: "button", className: "icon", ariaLabel: "閉じる", onclick: () => $("about").close() }, icon("close")),
    ),
    el("h3", {}, "語彙"),
    list((s.mind?.words ?? []).map((w) => pair(w.name, w.body)), "まだありません。似た手順をいくつか教えて次の版を作ると、よく出る部分に名前が付きます。"),
    el("h3", {}, "覚えた手順"),
    list(s.lessons.map((l) => pair(l.name ?? "（名前なし）", l.program)), "まだありません。"),
    el("h3", {}, "監査の記録"),
    list(s.audits.map((a) => [el("dt", {}, `v${a.from} → v${a.to}`), el("dd", {}, `${a.ok ? "承認" : "却下"}：${a.reason}`)]), "まだありません。"),
    el("h3", {}, "この画面について"),
    p("onjel は、例を見せると、例に合う手順を自分で探して覚えます。大規模言語モデルは使っていません。考えるのは手順と答えだけで、案内の文は、この画面にあらかじめ書いてあるものです。"),
    p("本体は端末で使うものと同じ Rust のプログラムで、ブラウザーの中だけで動きます。教えた内容は外に送らず、このブラウザーにだけ保存します。"),
    p("手順に繰り返し（ループ）は書けないので、階乗のような課題は、教えても解けません。"),
    el("div", { className: "line" }, reset),
  );
  $("about").showModal();
}

// ---- 入力 ----

const touch = matchMedia("(pointer: coarse)");

function fit() {
  const t = $("text");
  t.style.height = "auto";
  t.style.height = `${t.scrollHeight}px`;
  $("send").disabled = !busy && !t.value.trim();
}

/** 入力欄に書き込む。all なら書き直し、そうでなければカーソルの位置に入れる。 */
function write(text, all) {
  const t = $("text");
  if (all) t.value = text;
  else t.setRangeText(text, t.selectionStart, t.selectionEnd, "end");
  t.focus();
  if (all) t.setSelectionRange(text.length, text.length);
  fit();
}

$("say").onsubmit = (e) => {
  e.preventDefault();
  if (busy) return onjel.stop();
  const text = $("text").value;
  $("text").value = "";
  fit();
  send(text);
};
$("text").oninput = fit;
$("text").onkeydown = (e) => {
  // 変換を確定する Enter では送らない
  const composing = e.isComposing || e.keyCode === 229;
  if (e.key !== "Enter" || e.shiftKey || composing || touch.matches) return;
  e.preventDefault();
  if (!busy) $("say").requestSubmit();
};
$("keys").append(...["[", "]", ",", " -> ", '"'].map((k) => {
  const b = button(k.trim(), () => write(k), "key");
  // 押しても、文字盤が閉じないようにする
  b.onpointerdown = (e) => e.preventDefault();
  return b;
}));
$("new").onclick = () => (go(null), touch.matches || $("text").focus());
$("who").onclick = about;
document.querySelectorAll(".side").forEach((b) => (b.onclick = () => {
  const narrow = matchMedia("(max-width: 48rem)").matches;
  document.body.classList.toggle(narrow ? "side-open" : "side-shut");
}));
document.addEventListener("keydown", (e) => e.key === "Escape" && document.body.classList.remove("side-open"));

onjel.start();
draw(true);
