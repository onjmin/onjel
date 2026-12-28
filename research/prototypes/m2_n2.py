"""M2 の相手 N2（道具付き）：onjel と同じ探索が、経験なしの順で並べた手順の候補から1つを選ぶ網を、一から学ぶ（research/20.2、20.13）。

外から学習済みの重み・単語の埋め込み・語彙は使わない。質問・候補の手順・手順の答えを読み、候補ごとに点を付ける。点には、
候補の費用（経験なしの順のビット数）を引いたものを足す。点を付ける部分は0から始めるので、学ぶ前の N2 は、経験なしの順の
確からしさ（2^-費用）そのものになる。答えは、onjel と同じく、同じ答えになる候補の確からしさを足して、最も高い答えを選ぶ。
正解に着く候補が1つもない問題は、学ぶことに使えない（届く割合として数える）。

  python -I -X utf8 m2_n2.py pack DATA_DIR CANDS LIST OUT [--k K] [--blind]
      LIST（m2_split.py の一覧）の候補を語に分け、公式の採点で正誤を付けて、1つにまとめる。GPU は使わない。
      --blind は、正誤を付けない（試験の問題）。
  python -I -X utf8 m2_n2.py learn TRAIN HOLD OUT --n N --seed S [--size s|m|l] [--input words|bytes] ...
      TRAIN の先頭 N 問で学ぶ。いつ止めるかは HOLD だけで決める。試験の問題は読まない。途中で止めても、続きから再開する。
      出力：OUT.pt（最も良かった時点の重み）、OUT.hold.jsonl、OUT.summary.json
  python -I -X utf8 m2_n2.py answer TEST OUT
      学んだ網（OUT.pt）で TEST に答える。出力：OUT.test.jsonl、OUT.test.json。採点は m2_judge.py で行う。

入力の形（--input）
  words : 語に分ける（onjel の結び付け役と同じ読み方）。素子は1つの印。語彙は、学ぶ問題に3回以上出てくる語だけから作る。
          ほかの語は、問題ごとに番号を振り直した名無しの印にする（同じ語は同じ印。番号は、学ぶたびに入れ替える）。
          onjel が手がかりに使うもの（guide.rs の Scene）も、印に足して見せる：語の種類（年・整数など）、場所（質問・素子・列・値・
          答え）、質問と手順の両方に出てくるか、質問の語で表と結び付くのに手順が使っていないか、列の値の種類（日付・数など）と位置、
          値に一致した行の数、マス全体と一致したか。
  bytes : 質問と手順の文字を、UTF-8 のバイトのまま読む（20.11 の試作と同じ）。
"""
import argparse, collections, concurrent.futures, copy, functools, json, math, os, pickle, re, sys, time, unicodedata
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m2_n1 import SIZES  # noqa: E402
from wtq_lm import official, table as load  # noqa: E402
from wtq_m1 import lines, mean  # noqa: E402

LN2 = math.log(2)
OPS = ('全行 値の行 数 先頭 末尾 次の行 前の行 以降の行 以前の行 最大の行 最小の行 同じ値の行 かつ または 除く 一致 超える 下回る 以上 以下 出す '
       '種類 最も多い値 最も少ない値 数として 年として 数える 合計 平均 最大 最小 差 和').split()
NAMES = '|'.join(sorted(OPS, key=len, reverse=True))
STEP = re.compile(rf'({NAMES})(?:\[(.*?)\])?(?= (?:{NAMES})(?:[\[ ]|$)|$)', re.S)
SECOND = 'の2つ目'                                  # 「3-1」のような列の、2つ目の数を指す列の名前の終わり
# 印の番号。語は、この後ろに続く
PAD, BOS, SEP, TWO, BARE, COUNT = 0, 1, 2, 3, 4, 5   # COUNT から6つは、答えの数（1、2、3、4〜5、6〜10、11〜）
OP = COUNT + 6
ANON, ANONS = OP + len(OPS), 64                     # 名無しの印
WORD = ANON + ANONS
# 場所
NONE, ASK, ACT, COLUMN, VALUE, LITERAL, ANSWER = range(7)
# 印に足すものの、種類の数：語の種類、場所、一致（0:なし 1:質問と手順の両方にある 2:表と結び付くのに使っていない）、列の値の種類、
# 値の一致のしかた、列の位置
MARKS = (8, 7, 3, 6, 13, 5)
MONTHS = 'january february march april may june july august september october november december'.split()


def words(text):
    """onjel の link.rs の words と同じ読み方（小文字にし、's と桁の区切りを除き、小数点は残す）"""
    s = ''.join(c for c in unicodedata.normalize('NFKD', text) if not unicodedata.combining(c)).lower()
    s = re.sub(r"(?<=\d)['’]s(?![^\W_])", 's', s)
    s = re.sub(r"(?<=[^\W_])['’]s(?![^\W_])", '', s)
    s = re.sub(r'(?<=\d),(?=\d{3})', '', s)
    return re.findall(r'\d+\.\d[^\W_]*|[^\W_]+', s)


def kind(w):
    """語の種類"""
    if re.fullmatch(r'[12]\d{3}s?', w): return 1      # 年
    if w.isdigit(): return 2 if len(w) < 3 else 3
    if re.fullmatch(r'\d+\.\d+', w): return 4
    if w.isalpha(): return 5 if w.isascii() else 6
    return 7


def same(a, b):
    """語尾だけの違いを許して、同じ語か（link.rs の same）"""
    if a == b: return True
    if not (a.isalpha() and b.isalpha()): return False
    common = len(os.path.commonprefix((a, b)))
    return common >= 4 and max(len(a), len(b)) - common <= 3


# 表を読む --------------------------------------------------------------------
def dated(ws):
    """日付として読めるか（cell.rs の date）"""
    number = lambda w: int(m[1]) if (m := re.fullmatch(r'(\d+)[a-z]*', w)) and len(m[1]) < 9 else None
    at = next((i for i, w in enumerate(ws) if w == 'sept' or any(m == w or len(w) == 3 and m.startswith(w) for m in MONTHS)), None)
    if at is not None:
        near = [number(w) for w in ws[max(0, at - 1):at + 3]]
        return any(n and n <= 31 for n in near) or any(n and 1000 <= n <= 2100 for n in map(number, ws))
    n = [number(w) for w in ws[:3]]
    return len(n) == 3 and None not in n and 1000 <= n[0] <= 2100 and 1 <= n[1] <= 12 and 1 <= n[2] <= 31


@functools.lru_cache(64)
def columns(path):
    """列の名前 → (値の種類, 位置, マスごとの語)。値の種類は guide.rs と同じ：1 日付、2 数、3 2つ目の数、4 数を含む、5 その他"""
    head, body = load(path)
    out = {}
    for i, name in enumerate(head):
        texts = [r[i] for r in body]
        cells = [words(t) for t in texts]
        filled, digit = sum(map(bool, cells)), [bool(re.search(r'\d', t, re.A)) for t in texts]
        most = lambda f: 2 * sum(map(bool, f)) > max(1, filled)
        sort = 1 if most(map(dated, cells)) else 2 if most(d and len(c) < 3 for d, c in zip(digit, cells)) else 4 if most(digit) else 5
        name = name.replace('\n', ' ')
        out.setdefault(name, (sort, min(i, 3) + 1, cells))
        second = [re.findall(r'\d[\d,]*(?:\.\d+)?', t, re.A)[1:2] for t in texts]
        out.setdefault(name + SECOND, (3, min(i, 3) + 1, [words(x[0]) if x else [] for x in second]))
    return out


def fit(cells, phrase):
    """語句に一致した行の数（1、2、3〜4、5〜9、10〜、すべて）と、マス全体と一致したか"""
    n, found, whole = len(phrase), 0, False
    for c in cells:
        ok = [all(same(a, b) for a, b in zip(c[i:], phrase)) for i in range(len(c) - n + 1)]
        found += any(ok)
        whole = whole or len(c) == n and any(ok)
    size = 5 if found == len(cells) else sum(found >= b for b in (2, 3, 5, 10))
    return 1 + size + 6 * whole


# 候補をまとめる ----------------------------------------------------------------
E = None


def ready(data):
    global E
    E = official(data)


def one(job):
    """1問の候補を、印の並びにする。語の番号は、この問題の中での番号（後で全体の番号に直す）。"""
    import numpy as np
    line, q, k, blind = job
    cs, sheet = json.loads(line)['candidates'][:k], columns(q['table'])
    own, ask, known, pieces, shown, rows = {}, words(q['question']), {}, {}, {}, []
    word = lambda w: WORD + own.setdefault(w, len(own))

    def hit(w):
        """質問の中で、同じ語のある場所（ビットの並び）"""
        if w not in known: known[w] = sum(1 << i for i, a in enumerate(ask) if same(a, w))
        return known[w]

    def piece(m):
        """手順の1歩。(印, 場所, 質問の中で一致する場所, 列の値の種類, 値の一致のしかた, 列の位置) の並び"""
        name, hole = m.group(1), m.group(2)
        act = OP + OPS.index(name)
        if hole is None: return [(act, ACT, 0, 0, 0, 0)]
        if name == '数': return [(act, ACT, 0, 0, 0, 0)] + [(word(w), LITERAL, hit(w), 0, 0, 0) for w in words(hole)]
        column, value = hole.rsplit('=', 1) if name == '値の行' else (hole, '')
        sort, spot, cells = sheet[column]
        value = words(value)
        how = fit(cells, value) if value else 0
        bare = column[:-len(SECOND)] if column.endswith(SECOND) and column[:-len(SECOND)] in sheet else column
        head = [(word(w), COLUMN, hit(w), sort, 0, spot) for w in words(bare)[:12] or [bare.strip()] if w] or [(BARE, COLUMN, 0, sort, 0, spot)]
        if bare != column: head.append((TWO, COLUMN, 0, sort, 0, spot))
        return [(act, ACT, 0, sort, how, spot)] + head + [(word(w), VALUE, hit(w), sort, how, spot) for w in value]

    for c in cs:
        text, answer = c['text'], tuple(c['answer'])
        row, at = [], 0
        for m in STEP.finditer(text):
            if m.start() != at: raise ValueError(f'手順を読めません：{text}')
            at = m.end() + 1
            if m.group(0) not in pieces: pieces[m.group(0)] = piece(m)
            row += pieces[m.group(0)]
        if at != len(text) + 1: raise ValueError(f'手順を読めません：{text}')
        if answer not in shown:
            n = len(answer)
            size = 0 if n == 1 else 1 if n == 2 else 2 if n == 3 else 3 if n < 6 else 4 if n < 11 else 5
            some = [w for a in answer[:3] for w in words(a)[:6]][:8]
            shown[answer] = (len(shown), [(COUNT + size, ANSWER, 0, 0, 0, 0)] + [(word(w), ANSWER, hit(w), 0, 0, 0) for w in some])
        rows.append((row, *shown[answer]))
    asked = [word(w) for w in ask]
    # 値や数として、表と結び付く質問の語
    linked = functools.reduce(int.__or__, (h for p in pieces.values() for _, place, h, *_ in p if place in (VALUE, LITERAL)), 0)
    lines = []
    for row, _, tail in rows:
        seen = functools.reduce(int.__or__, (r[2] for r in row), 0)
        head = [(t, ASK, 1 if seen >> i & 1 else 2 * (linked >> i & 1), 0, 0, 0) for i, t in enumerate(asked)]
        flat = lambda part: [(t, p, int(h > 0), *more) for t, p, h, *more in part]
        lines.append([(BOS, 0, 0, 0, 0, 0), *head, (SEP, 0, 0, 0, 0, 0), *flat(row), (SEP, 0, 0, 0, 0, 0), *flat(tail)])
    answers = [list(a) for a in shown]
    ok = None
    if not blind:
        gold = E.to_value_list(q['answer'], q['canon'])
        good = [int(bool(a) and E.check_denotation(gold, E.to_value_list(a))) for a in answers]
        ok = np.array([good[r[1]] for r in rows], dtype=bool)
    width = max(map(len, lines), default=0)
    cube = np.zeros((len(lines), width, 6), dtype=np.int32)
    for i, l in enumerate(lines): cube[i, :len(l)] = l
    return {'id': q['id'], 'context': q['context'], 'question': q['question'], 'words': list(own), 'token': cube[..., 0], 'marks': cube[..., 1:].astype(np.uint8),
            'size': np.array([len(l) for l in lines], dtype=np.int32), 'cut': np.array([len(asked) + 2 + len(r[0]) for r in rows], dtype=np.int32),
            'answer': np.array([r[1] for r in rows], dtype=np.int32), 'answers': answers, 'texts': [c['text'] for c in cs],
            'cost': np.array([c['cost'] for c in cs], dtype=np.float32), 'ok': ok}


def pack(a):
    asked = lines(a.list)
    jobs = {}
    with open(a.cands, encoding='utf-8') as f:
        for line in f:
            i = line[line.rindex('"id":"') + 6:]
            i = i[:i.index('"')]
            if i in asked: jobs[i] = (line, asked[i], a.k, a.blind)
    missing = asked.keys() - jobs.keys()
    if missing: raise SystemExit(f'候補の無い問題が {len(missing)} 個（例 {sorted(missing)[:3]}）')
    with concurrent.futures.ProcessPoolExecutor(a.workers, initializer=ready, initargs=(a.data,)) as pool:
        items = list(pool.map(one, [jobs[i] for i in asked], chunksize=32))
    import numpy as np
    table = {}
    for q in items:  # 問題ごとの語の番号を、全体の番号に直す
        to = np.concatenate([np.arange(WORD), [WORD + table.setdefault(w, len(table)) for w in q.pop('words')]]).astype(np.int32)
        q['token'] = to[q['token']]
    with open(a.out, 'wb') as f: pickle.dump({'k': a.k, 'words': list(table), 'items': items}, f, protocol=5)
    print(f'{len(items)}問、候補 {sum(len(q["cost"]) for q in items)}個、語 {len(table)}種')


def unpack(path):
    with open(path, 'rb') as f: d = pickle.load(f)
    return d['items'], d['words'], d['k']


# 印を網の番号に直す ------------------------------------------------------------
def vocabulary(items, table, least):
    """学ぶ問題の質問に least 問以上、または手順の列の名前に least 枚以上の表で出てくる語"""
    import numpy as np
    asked, headed = collections.Counter(), collections.defaultdict(set)
    for q in items:
        if len(q['cost']): asked.update(set(q['token'][0][q['marks'][0, :, 0] == ASK].tolist()))
        for t in np.unique(q['token'][q['marks'][..., 0] == COLUMN]).tolist(): headed[t].add(q['context'])
    keep = {t for t, n in asked.items() if n >= least} | {t for t, c in headed.items() if len(c) >= least}
    return sorted(table[t - WORD] for t in keep if t >= WORD)


def encode(items, table, vocab, a):
    """問題ごとに、網に渡す番号の表を作る。names は出てくる印、x はその番号、marks は印に足すもの。"""
    import numpy as np
    if a.input == 'bytes':
        for q in items:
            ask = q['question'].encode('utf-8')[:192]
            rows = [[1, *(3 + b for b in ask), 2, *(3 + b for b in t.encode('utf-8')[:192]), 259] for t in q['texts']]
            q['x'] = np.zeros((len(rows), max(map(len, rows), default=0)), dtype=np.int32)
            for i, r in enumerate(rows): q['x'][i, :len(r)] = r
            q['len'], q['names'], q['marks'] = np.array([len(r) for r in rows], dtype=np.int32), np.arange(260), None
        return
    at = {w: WORD + i for i, w in enumerate(vocab)}
    to = np.concatenate([np.arange(WORD), np.array([at.get(w, -1) for w in table], dtype=np.int64)])
    kinds = np.concatenate([np.zeros(WORD, dtype=np.uint8), np.array([kind(w) for w in table], dtype=np.uint8)])
    for q in items:
        names, first, back = np.unique(q['token'], return_index=True, return_inverse=True)
        q['marks'] = np.concatenate([kinds[q['token']][..., None], q['marks']], 2)
        q['x'], q['len'] = back.reshape(q['token'].shape).astype(np.int32), q['size'] if a.answer else q['cut']
        q['names'] = to[names]
        rare = np.flatnonzero(q['names'] < 0)  # 知らない語は、この問題の中で、出てきた順に名無しの番号を振る
        q['names'][rare[np.argsort(first[rare])]] = ANON + np.arange(len(rare)) % ANONS


def anonymous(q, hide, rng):
    """学ぶときの印。名無しの番号を入れ替え、知っている語も hide の割合で名無しにする（特定の語を覚え込まないように）。"""
    import numpy as np
    names = q['names'].copy()
    loose = np.flatnonzero((names >= ANON) & ((names < WORD) | (rng.random(len(names)) < hide)))
    names[loose] = ANON + rng.permutation(ANONS)[np.arange(len(loose)) % ANONS]
    return names


def build(size, vocab, drop, words):
    import torch
    from torch import nn
    d, h, ne, nd = SIZES[size]

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.d = d
            self.emb = nn.Embedding(vocab, d, padding_idx=0)
            self.marks = nn.ModuleList(nn.Embedding(n, d) for n in (MARKS if words else ()))
            for e in (self.emb, *self.marks): nn.init.normal_(e.weight, std=d ** -0.5)
            layer = nn.TransformerEncoderLayer(d, h, 4 * d, drop, batch_first=True, norm_first=True)
            # 読む側だけの網なので、N1 の読む側と書く側の層を足した数にして、大きさをそろえる
            self.encoder = nn.TransformerEncoder(layer, ne + nd, norm=nn.LayerNorm(d), enable_nested_tensor=False)
            self.head = nn.Linear(d, 1)
            nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)
            self.alpha = nn.Parameter(torch.tensor(1.0))  # 費用の重み。1 なら経験なしの順の確からしさそのもの

        def pos(self, n, dev):
            p = torch.arange(n, device=dev, dtype=torch.float32)[:, None]
            k = torch.exp(torch.arange(0, self.d, 2, device=dev, dtype=torch.float32) * (-math.log(10000.0) / self.d))
            e = torch.zeros(n, self.d, device=dev)
            e[:, 0::2], e[:, 1::2] = torch.sin(p * k), torch.cos(p * k)
            return e

        def forward(self, x, marks, cost):
            e = self.emb(x)
            for i, table in enumerate(self.marks): e = e + table(marks[..., i])
            out = self.encoder(e * math.sqrt(self.d) + self.pos(x.shape[1], x.device), src_key_padding_mask=x == 0)
            return self.head(out[:, 0]).squeeze(-1).float() - self.alpha * cost * LN2

    return Net()


def collate(parts, dev):
    """[(問題, 候補の番号, 印の番号)] を1つの束にする"""
    import numpy as np
    import torch
    n, width = sum(len(j) for _, j, _ in parts), max(int(q['len'][j].max()) for q, j, _ in parts)
    x = np.zeros((n, width), dtype=np.int64)
    marks = np.zeros((n, width, len(MARKS)), dtype=np.int32) if parts[0][0]['marks'] is not None else None
    at = 0
    for q, j, names in parts:
        w, e = min(width, q['x'].shape[1]), at + len(j)
        x[at:e, :w] = names[q['x'][j, :w]]
        gone = np.arange(width)[None, :] >= q['len'][j][:, None]
        x[at:e][gone] = 0
        if marks is not None:
            marks[at:e, :w] = q['marks'][j, :w]
            marks[at:e][gone] = 0
        at = e
    return torch.from_numpy(x).to(dev), None if marks is None else torch.from_numpy(marks).to(dev)


def bundles(items, budget, dev):
    """点を付けるための束。長さの近い候補どうしをまとめ、GPU に置いておく。"""
    import numpy as np
    import torch
    size, cost = np.concatenate([q['len'] for q in items]), np.concatenate([q['cost'] for q in items])
    cuts = np.cumsum([0] + [len(q['cost']) for q in items])
    gone = np.arange(size.max())[None, :] >= size[:, None]
    x = np.zeros((cuts[-1], size.max()), dtype=np.int32)
    marks = np.zeros((*x.shape, len(MARKS)), dtype=np.uint8) if items[0]['marks'] is not None else None
    for q, b, e in zip(items, cuts, cuts[1:]):
        w = min(x.shape[1], q['x'].shape[1])
        x[b:e, :w] = q['names'][q['x'][:, :w]]
        if marks is not None: marks[b:e, :w] = q['marks'][:, :w]
    x[gone] = 0
    if marks is not None: marks[gone] = 0
    out, order, at = [], np.argsort(size, kind='stable'), 0
    while at < len(order):
        most = int(size[order[min(at + budget // int(size[order[at]]), len(order)) - 1]])  # この束の長さの上限
        rows = order[at:at + max(1, budget // most)]
        width = int(size[rows[-1]])
        out.append((rows, torch.from_numpy(x[rows, :width]).to(dev), None if marks is None else torch.from_numpy(marks[rows, :width]).to(dev),
                    torch.from_numpy(cost[rows]).to(dev)))
        at += len(rows)
    return out, cuts


def scores(net, bundled):
    """すべての候補の点。問題ごとに分けて返す。"""
    import numpy as np
    import torch
    some, cuts = bundled
    out = np.zeros(cuts[-1], dtype=np.float64)
    net.eval()
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        for rows, s in [(rows, net(x, None if marks is None else marks.int(), cost)) for rows, x, marks, cost in some]:
            out[rows] = s.cpu().numpy()
    net.train()
    return [out[b:e] for b, e in zip(cuts, cuts[1:])]


def choose(q, s):
    """同じ答えになる候補の確からしさを足し、最も高い答えの、最もありそうな候補の番号を返す（onjel の Trace::shown と同じ考え）"""
    import numpy as np
    if not len(s): return None
    p = np.exp(s - s.max())
    mass = np.bincount(q['answer'], p)
    return int(np.where(q['answer'] == mass.argmax(), s, -np.inf).argmax())


def judge(items, all_scores):
    """正答率（表の単位の95%の幅つき）と、正解の候補に集まる確からしさの、負の対数の平均"""
    import numpy as np
    picks = [choose(q, s) for q, s in zip(items, all_scores)]
    right = {q['id']: int(j is not None and q['ok'][j]) for q, j in zip(items, picks)}
    rate = mean(right, {q['id']: q['context'] for q in items})
    loss = [np.logaddexp.reduce(s) - np.logaddexp.reduce(s[q['ok']]) for q, s in zip(items, all_scores) if q['ok'].any()]
    return picks, right, rate, float(np.mean(loss))


# 学ぶ -------------------------------------------------------------------------
def limit(mb):
    """GPU のメモリに上限を付ける。はみ出すと、遅くなる代わりに止まる。"""
    import torch
    torch.cuda.set_per_process_memory_fraction(min(1.0, mb * 2 ** 20 / torch.cuda.get_device_properties(0).total_memory))


def others():
    """ほかのプログラムが使っている GPU のメモリ（MB。この処理の分は、およその値を引く）"""
    import torch
    free, total = torch.cuda.mem_get_info()
    return (total - free - torch.cuda.memory_reserved()) / 2 ** 20 - 300


def slope(net, opt, batch, a, rng, dev):
    """1歩分の勾配をためる。返すのは、正解の候補に集まる確からしさの、負の対数の平均。"""
    import numpy as np
    import torch
    parts = []
    for q in batch:
        ps, ns = np.flatnonzero(q['ok']), np.flatnonzero(~q['ok'])
        ps = rng.permutation(ps)[:a.maxpos]
        ns = rng.permutation(ns)[:a.sample - len(ps)]
        parts.append((q, np.concatenate([ps, ns]), anonymous(q, a.hide, rng) if a.input == 'words' else q['names']))
    # 長さの近い問題どうしをまとめ、上限に収まる分ずつ勾配をためる（結果は、まとめて学ぶのと同じ）
    parts.sort(key=lambda p: p[0]['len'][p[1]].max())
    groups, cur, rows = [], [], 0
    for p in parts:
        if cur and (rows + len(p[1])) * int(p[0]['len'][p[1]].max()) > a.tokens:
            groups.append(cur); cur, rows = [], 0
        cur.append(p); rows += len(p[1])
    groups.append(cur)
    opt.zero_grad(set_to_none=True)
    total = torch.zeros((), device=dev)
    for g in groups:
        x, marks = collate(g, dev)
        cost = torch.from_numpy(np.concatenate([q['cost'][j] for q, j, _ in g])).to(dev)
        who = torch.from_numpy(np.repeat(np.arange(len(g)), [len(j) for _, j, _ in g])).to(dev)
        good = torch.from_numpy(np.concatenate([q['ok'][j] for q, j, _ in g])).to(dev)
        with torch.autocast('cuda', dtype=torch.bfloat16): score = net(x, marks, cost)
        full = torch.full((len(g), len(score)), float('-inf'), device=dev)
        full[who, torch.arange(len(score), device=dev)] = score
        loss = (torch.logsumexp(full, 1) - torch.logsumexp(full.masked_fill(~good[None, :], float('-inf')), 1)).sum() / len(batch)
        loss.backward()
        total += loss.detach()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    return total


def learn(a):
    import numpy as np
    import torch
    if os.path.exists(a.out + '.summary.json'): return print(f'{a.out} は済んでいます')
    started, cpu = time.time(), time.process_time()
    dev = torch.device('cuda')
    limit(a.gpu_mb)
    items, table, k = unpack(a.train)
    items = items[:a.n]
    hold, held, hk = unpack(a.hold)
    if len(items) < a.n or k != hk: raise SystemExit('問題が足りないか、K が違います')
    if {q['context'] for q in items} & {q['context'] for q in hold}: raise SystemExit('学ぶ問題と HOLD に、同じ表があります')
    vocab = vocabulary(items, table, a.least) if a.input == 'words' else []
    encode(items, table, vocab, a); encode(hold, held, vocab, a)
    own = [q for q in items if q['ok'].any()]
    reading = a.input == 'words'
    torch.manual_seed(a.seed)
    net = build(a.size, WORD + len(vocab) if reading else 260, a.drop, reading).to(dev)
    params = sum(p.numel() for p in net.parameters())
    calm = copy.deepcopy(net) if a.smooth else net  # 重みの移動平均。成績を見るのも、残すのも、こちら
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.decay, fused=True)
    warm = min(200, a.steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, a.steps - warm))))
    rng = np.random.default_rng(a.seed + 2)
    s = {'step': 0, 'order': [], 'best': (-1.0, 0.0), 'best_step': 0, 'best_net': None, 'curve': [], 'bad': 0, 'losses': [], 'seconds': 0.0, 'cpu': 0.0, 'peak': 0}
    if os.path.exists(a.out + '.ckpt'):  # 続きから
        c = torch.load(a.out + '.ckpt', map_location=dev, weights_only=False)
        s = c['state']
        net.load_state_dict(c['net']); calm.load_state_dict(c['calm']); opt.load_state_dict(c['opt']); sched.load_state_dict(c['sched'])
        rng.bit_generator.state = c['rng']; torch.set_rng_state(c['cpu_rng'].cpu()); torch.cuda.set_rng_state(c['gpu_rng'].cpu())
        print(f'{s["step"]}歩から再開', file=sys.stderr)
    bundled = bundles(hold, a.budget, dev)
    torch.cuda.reset_peak_memory_stats()
    began, began_cpu = time.time(), time.process_time()
    while s['step'] < a.steps and s['bad'] < a.patience:
        if len(s['order']) < a.qbatch: s['order'] += rng.permutation(len(own)).tolist()
        batch, s['order'] = s['order'][:a.qbatch], s['order'][a.qbatch:]
        total = slope(net, opt, [own[i] for i in batch], a, rng, dev)
        opt.step(); sched.step(); s['step'] += 1
        if a.smooth:
            with torch.no_grad(): torch._foreach_lerp_(list(calm.parameters()), list(net.parameters()), 1 - min(a.smooth, s['step'] / (s['step'] + 10)))
        s['losses'].append(total)
        if s['step'] % a.every == 0 or s['step'] == a.steps:
            _, _, (acc, _), vloss = judge(hold, scores(calm, bundled))
            s['curve'].append({'step': s['step'], 'loss': round(torch.stack(s['losses']).mean().item(), 4), 'hold_loss': round(vloss, 4),
                               'hold': round(acc, 2), 'alpha': round(calm.alpha.item(), 3)})
            s['losses'] = []
            s['peak'] = max(s['peak'], torch.cuda.max_memory_reserved() / 2 ** 20)
            now, now_cpu = time.time(), time.process_time()
            s['seconds'] += now - began; s['cpu'] += now_cpu - began_cpu
            began, began_cpu = now, now_cpu
            print(f'{s["curve"][-1]}\t{s["seconds"]:.0f}秒', file=sys.stderr, flush=True)
            # 正答率で選ぶ。同じなら、損失が低いほう（20.9 の止め方）
            if (acc, -vloss) > s['best']:
                s['best'], s['best_step'], s['bad'] = (acc, -vloss), s['step'], 0
                s['best_net'] = {n: v.detach().clone() for n, v in calm.state_dict().items()}
            else:
                s['bad'] += 1
            crowded = others() > a.others_mb
            if a.keep or crowded:
                torch.save({'state': s, 'net': net.state_dict(), 'calm': calm.state_dict(), 'opt': opt.state_dict(), 'sched': sched.state_dict(), 'rng': rng.bit_generator.state,
                            'cpu_rng': torch.get_rng_state(), 'gpu_rng': torch.cuda.get_rng_state()}, a.out + '.ckpt.new')
                os.replace(a.out + '.ckpt.new', a.out + '.ckpt')
            if crowded:
                print('ほかのプログラムが GPU を使い始めたので、いったん止めます', file=sys.stderr)
                sys.exit(75)
            began = time.time()
    net.load_state_dict(s['best_net'])
    picks, right, rate, vloss = judge(hold, scores(net, bundled))
    with open(a.out + '.hold.jsonl', 'w', encoding='utf-8', newline='\n') as f:
        for q, j in zip(hold, picks):
            f.write(json.dumps({'id': q['id'], 'correct': right[q['id']], 'pred': q['answers'][q['answer'][j]], 'program': q['texts'][j]}, ensure_ascii=False) + '\n')
    setup = {n: getattr(a, n) for n in ('size', 'input', 'answer', 'n', 'seed', 'lr', 'steps', 'every', 'patience', 'qbatch', 'sample', 'maxpos', 'drop', 'hide', 'smooth', 'decay', 'least')}
    torch.save({'net': s['best_net'], 'vocab': vocab, 'setup': setup, 'k': k}, a.out + '.pt')
    summary = {**setup, 'k': k, 'params': params, 'vocab': len(vocab), 'learnable': len(own), 'hold': round(rate[0], 2), 'hold_half_width_95': round(rate[1], 2),
               'hold_loss': round(vloss, 4), 'best_step': s['best_step'], 'steps_done': s['step'], 'alpha': round(net.alpha.item(), 3), 'curve': s['curve'],
               'learn_seconds': round(s['seconds'], 1), 'learn_cpu_seconds': round(s['cpu'], 1), 'total_seconds': round(time.time() - started, 1),
               'total_cpu_seconds': round(time.process_time() - cpu, 1), 'peak_gpu_mb': round(s['peak']), 'gpu': torch.cuda.get_device_name(0), 'torch': torch.__version__}
    with open(a.out + '.summary.json', 'w', encoding='utf-8') as f: json.dump(summary, f, ensure_ascii=False, indent=1)
    if os.path.exists(a.out + '.ckpt'): os.remove(a.out + '.ckpt')
    print(f'{os.path.basename(a.out)}\t取り置き {rate[0]:.1f}% ±{rate[1]:.1f}\t{s["best_step"]}/{s["step"]}歩\t{s["seconds"]:.0f}秒\t{round(s["peak"])}MB', flush=True)


def answer(a):
    """学んだ網で答える。正誤は見ない。"""
    import torch
    if os.path.exists(a.out + '.test.jsonl'): raise SystemExit(f'{a.out}.test.jsonl がすでにあります。試験は1回だけです')
    limit(a.gpu_mb)
    dev = torch.device('cuda')
    c = torch.load(a.out + '.pt', map_location=dev, weights_only=False)
    items, table, k = unpack(a.test)
    if k != c['k']: raise SystemExit('K が違います')
    own = argparse.Namespace(**c['setup'])
    reading = own.input == 'words'
    started, cpu = time.time(), time.process_time()
    encode(items, table, c['vocab'], own)
    net = build(own.size, WORD + len(c['vocab']) if reading else 260, own.drop, reading).to(dev)
    net.load_state_dict(c['net'])
    bundled = bundles(items, a.budget, dev)
    torch.cuda.synchronize(); solving = time.time()
    all_scores = scores(net, bundled)
    solving = time.time() - solving
    with open(a.out + '.test.jsonl', 'w', encoding='utf-8', newline='\n') as f:
        for q, s in zip(items, all_scores):
            j = choose(q, s)
            f.write(json.dumps({'id': q['id'], 'pred': None if j is None else q['answers'][q['answer'][j]], 'program': None if j is None else q['texts'][j]}, ensure_ascii=False) + '\n')
    each = 1000 / len(items)
    out = {'questions': len(items), 'net_ms': round(solving * each, 3), 'answer_ms': round((time.time() - started) * each, 3),
           'cpu_ms': round((time.process_time() - cpu) * each, 3), 'peak_gpu_mb': round(torch.cuda.max_memory_reserved() / 2 ** 20)}
    with open(a.out + '.test.json', 'w', encoding='utf-8') as f: json.dump(out, f)
    print(f'{os.path.basename(a.out)}\t{len(items)}問に答えました\t1問 {out["answer_ms"]}ミリ秒')


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='do', required=True)
    p = sub.add_parser('pack')
    for n in ('data', 'cands', 'list', 'out'): p.add_argument(n)
    p.add_argument('--k', type=int, default=256, help='経験なしの順の上位 K 個の候補だけを使う（20.10 の3）')
    p.add_argument('--blind', action='store_true')
    p.add_argument('--workers', type=int, default=6)
    p = sub.add_parser('learn')
    for n in ('train', 'hold', 'out'): p.add_argument(n)
    p.add_argument('--n', type=int, required=True)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--size', choices=sorted(SIZES), default='s')
    p.add_argument('--input', choices=('words', 'bytes'), default='words')
    p.add_argument('--answer', type=int, default=1, help='手順の答えも読むか')
    p.add_argument('--least', type=int, default=3, help='語彙に入れる語の、出てくる回数の下限')
    p.add_argument('--qbatch', type=int, default=16, help='1歩で見る問題の数')
    p.add_argument('--sample', type=int, default=32, help='1問から1歩で見る候補の数（正解の候補を含む）')
    p.add_argument('--maxpos', type=int, default=8, help='そのうち正解に着く候補の上限')
    p.add_argument('--steps', type=int, default=4000)
    p.add_argument('--every', type=int, default=250)
    p.add_argument('--patience', type=int, default=6)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--drop', type=float, default=0.1)
    p.add_argument('--hide', type=float, default=0.0, help='知っている語を、1歩ごとにこの割合で名無しにする')
    p.add_argument('--smooth', type=float, default=0.0, help='重みの移動平均の、1歩ごとに残す割合。0なら使わない')
    p.add_argument('--decay', type=float, default=0.01)
    p.add_argument('--tokens', type=int, default=12000, help='1度に勾配を計算する印の数の上限（GPU のメモリを抑える）')
    p.add_argument('--budget', type=int, default=32768, help='点を付けるときの1つの束の印の数')
    p.add_argument('--gpu-mb', type=int, default=4000, help='GPU のメモリの上限')
    p.add_argument('--others-mb', type=int, default=1700, help='ほかのプログラムがこれより多く使い始めたら、続きから再開できる形で止める')
    p.add_argument('--keep', type=int, default=1, help='途中経過を残すか')
    p = sub.add_parser('answer')
    for n in ('test', 'out'): p.add_argument(n)
    p.add_argument('--budget', type=int, default=32768)
    p.add_argument('--gpu-mb', type=int, default=4000)
    a = ap.parse_args()
    {'pack': pack, 'learn': learn, 'answer': answer}[a.do](a)


if __name__ == '__main__': main()
