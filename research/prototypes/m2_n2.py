"""M2 の相手 N2（道具付き）：onjel と同じ探索が、経験なしの順で並べた手順の候補から1つを選ぶ網を、一から学ぶ（research/20.2、20.13）。

外から学習済みの重み・単語の埋め込み・語彙は使わない。質問と候補の手順を読み、候補ごとに点を付ける。点には、
候補の費用（経験なしの順のビット数）を引いたものを足す。点を付ける部分は0から始めるので、学ぶ前の N2 は、経験なしの順の
確からしさ（2^-費用）そのものになる。答えは、onjel と同じく、同じ答えになる候補の確からしさを足して、最も高い答えを選ぶ。
正解に着く候補が1つもない問題は、学ぶことに使えない（届く割合として数える）。

  python -I -X utf8 m2_n2.py pack DATA_DIR CANDS LIST OUT [--k K] [--blind]
      LIST（m2_split.py の一覧。「,」で並べられる）の候補を語に分け、公式の採点で正誤を付けて、1つにまとめる。GPU は使わない。
      --blind は、正誤を付けない（試験の問題）。
  python -I -X utf8 m2_n2.py learn LIST PACK HOLD OUT --seed S [--size s|m|l] ...
      PACK にまとめた候補のうち、LIST の問題で学ぶ。いつ止めるかは HOLD だけで決める。試験の問題は読まない。途中で止めても、
      続きから再開する。出力：OUT.pt（最も良かった時点の重み）、OUT.hold.jsonl、OUT.summary.json
  python -I -X utf8 m2_n2.py answer TEST OUT
      学んだ網（OUT.pt）で TEST に答える。出力：OUT.test.jsonl、OUT.test.json。採点は m2_judge.py で行う。

網が読むもの
  質問と手順は、語に分けて読む（onjel の結び付け役と同じ読み方）。素子は1つの印。語彙は、学ぶ問題に3回以上出てくる語だけから作る。
  ほかの語は、問題ごとに番号を振り直した名無しの印にする（同じ語は同じ印。番号は、学ぶたびに入れ替える）。
  onjel が手がかりに使うもの（guide.rs の Scene）も、印に足して見せる：語の種類（年・整数など）、場所（質問・素子・列・値・答え）、
  質問と手順の両方に出てくるか、質問の語で表と結び付くのに手順が使っていないか、列の値の種類（日付・数など）と位置、
  値に一致した行の数、マス全体と一致したか。--answer 1 なら、手順の答え（値の数と、初めの8語まで）も読む。
学ぶ設定の既定値は、試運転で決めたもの（research/20.13）。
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
    """1問の候補を、印の並びにする。印は、この問題に出てくる順の番号（x）と、番号ごとの中身（names。語は own の番号）で書く。"""
    import numpy as np
    path, start, length, q, k, blind = job
    with open(path, 'rb') as f:
        f.seek(start)
        cs = json.loads(f.read(length))['candidates'][:k]
    sheet = columns(q['table'])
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

    asked = [word(w) for w in ask]
    for c in cs:
        text, answer = c['text'], tuple(c['answer'])
        row, at = [], 0
        for m in STEP.finditer(text):
            if m.start() != at: raise ValueError(f'手順を読めません：{text}')
            at = m.end() + 1
            if m.group(0) not in pieces: pieces[m.group(0)] = piece(m)
            row += pieces[m.group(0)]
        if at != len(text) + 1 or '\n' in text: raise ValueError(f'手順を読めません：{text}')
        if answer not in shown:
            n = len(answer)
            size = 0 if n == 1 else 1 if n == 2 else 2 if n == 3 else 3 if n < 6 else 4 if n < 11 else 5
            some = [w for a in answer[:3] for w in words(a)[:6]][:8]
            shown[answer] = (len(shown), [(COUNT + size, ANSWER, 0, 0, 0, 0)] + [(word(w), ANSWER, int(hit(w) > 0), 0, 0, 0) for w in some])
        rows.append((row, *shown[answer]))
    # 値や数として、表と結び付く質問の語
    linked = functools.reduce(int.__or__, (h for p in pieces.values() for _, place, h, *_ in p if place in (VALUE, LITERAL)), 0)
    size = np.array([len(asked) + 3 + len(r[0]) + len(r[2]) for r in rows], dtype=np.int32)
    cube, gap = np.zeros((len(rows), size.max(initial=0), 6), dtype=np.int32), (SEP, 0, 0, 0, 0, 0)
    for i, (row, _, tail) in enumerate(rows):
        seen = functools.reduce(int.__or__, (r[2] for r in row), 0)
        cube[i, :size[i]] = [(BOS, 0, 0, 0, 0, 0), *((t, ASK, 1 if seen >> n & 1 else 2 * (linked >> n & 1), 0, 0, 0) for n, t in enumerate(asked)), gap,
                             *((t, p, int(h > 0), *more) for t, p, h, *more in row), gap, *tail]
    names, first, back = np.unique(cube[..., 0], return_index=True, return_inverse=True)
    order = np.argsort(first)
    rank = np.empty(len(order), dtype=np.uint16)
    rank[order] = np.arange(len(order))
    answers = [list(a) for a in shown]
    ok = None
    if not blind:
        gold = E.to_value_list(q['answer'], q['canon'])
        good = [int(bool(a) and E.check_denotation(gold, E.to_value_list(a))) for a in answers]
        ok = np.array([good[r[1]] for r in rows], dtype=bool)
    heads = {t for p in pieces.values() for t, place, *_ in p if place == COLUMN and t >= WORD}
    out = {'id': q['id'], 'context': q['context'], 'x': rank[back.reshape(cube.shape[:2])], 'marks': cube[..., 1:].astype(np.uint8), 'size': size,
           'cut': np.array([len(asked) + 2 + len(r[0]) for r in rows], dtype=np.int32), 'answer': np.array([r[1] for r in rows], dtype=np.int32),
           'answers': json.dumps(answers), 'texts': '\n'.join(c['text'] for c in cs), 'cost': np.array([c['cost'] for c in cs], dtype=np.float32), 'ok': ok}
    return q['id'], pickle.dumps(out, protocol=5), names[order], list(own), sorted(set(asked)), sorted(heads)


def pack(a):
    import numpy as np
    asked = {i: q for path in a.list.split(',') for i, q in lines(path).items()}
    jobs, start = {}, 0
    with open(a.cands, 'rb') as f:
        for line in f:
            i = line[line.rindex(b'"id":"') + 6:]
            i = i[:i.index(b'"')].decode()
            if i in asked: jobs[i] = (os.path.abspath(a.cands), start, len(line), asked[i], a.k, a.blind)
            start += len(line)
    missing = asked.keys() - jobs.keys()
    if missing: raise SystemExit(f'候補の無い問題が {len(missing)} 個（例 {sorted(missing)[:3]}）')
    table, index, start = {}, {}, 0
    with concurrent.futures.ProcessPoolExecutor(a.workers, initializer=ready, initargs=(a.data,)) as pool, open(a.out, 'wb') as f:
        for i, blob, names, own, asks, heads in pool.map(one, [jobs[i] for i in asked], chunksize=8):
            to = np.concatenate([np.arange(WORD), [WORD + table.setdefault(w, len(table)) for w in own]]).astype(np.int32)
            index[i] = (start, len(blob), to[names], to[asks], to[heads])  # 語の番号を、全体の番号に直す
            f.write(blob)
            start += len(blob)
    with open(a.out + '.index', 'wb') as f: pickle.dump({'k': a.k, 'words': list(table), 'items': index}, f, protocol=5)
    print(f'{len(index)}問、語 {len(table)}種、{start / 2 ** 20:.0f}MB')


def unpack(path, ids=None):
    """まとめた候補のうち、ids の問題（なければすべて）を、その順に読む"""
    with open(path + '.index', 'rb') as f: d = pickle.load(f)
    items = []
    with open(path, 'rb') as f:
        for i in ids or d['items']:
            start, length, names, asks, heads = d['items'][i]
            f.seek(start)
            items.append({**pickle.loads(f.read(length)), 'names': names, 'asks': asks, 'heads': heads})
    return items, d['words'], d['k']


# 印を網の番号に直す ------------------------------------------------------------
def vocabulary(items, table, least):
    """学ぶ問題の質問に least 問以上、または手順の列の名前に least 枚以上の表で出てくる語"""
    asked, headed = collections.Counter(), collections.defaultdict(set)
    for q in items:
        asked.update(q['asks'].tolist())
        for t in q['heads'].tolist(): headed[t].add(q['context'])
    keep = {t for t, n in asked.items() if n >= least} | {t for t, c in headed.items() if len(c) >= least}
    return sorted(table[t - WORD] for t in keep)


def encode(items, table, vocab, a):
    """問題ごとに、出てくる印（names）を網の番号に直し、語の種類（kind）を付ける。知らない語は、出てきた順に名無しの番号にする。"""
    import numpy as np
    at = {w: WORD + i for i, w in enumerate(vocab)}
    to = np.concatenate([np.arange(WORD), np.array([at.get(w, -1) for w in table], dtype=np.int64)])
    kinds = np.concatenate([np.zeros(WORD, dtype=np.uint8), np.array([kind(w) for w in table], dtype=np.uint8)])
    for q in items:
        q['len'], q['kind'], names = q['size'] if a.answer else q['cut'], kinds[q['names']], to[q['names']]
        rare = np.flatnonzero(names < 0)
        names[rare] = ANON + np.arange(len(rare)) % ANONS
        q['names'] = names


def anonymous(q, hide, rng):
    """学ぶときの印。名無しの番号を入れ替え、知っている語も hide の割合で名無しにする（特定の語を覚え込まないように）。"""
    import numpy as np
    names = q['names'].copy()
    loose = np.flatnonzero((names >= ANON) & ((names < WORD) | (rng.random(len(names)) < hide)))
    names[loose] = ANON + rng.permutation(ANONS)[np.arange(len(loose)) % ANONS]
    return names


def build(size, vocab, drop):
    import torch
    from torch import nn
    d, h, ne, nd = SIZES[size]

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.d = d
            self.emb = nn.Embedding(vocab, d, padding_idx=0)
            self.marks = nn.ModuleList(nn.Embedding(n, d) for n in MARKS)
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

        def forward(self, x, marks, cost, even=False):
            """even は、長さのそろった束（余白を隠さなくてよいので速い）"""
            e = self.emb(x)
            for i, table in enumerate(self.marks): e = e + table(marks[..., i])
            out = self.encoder(e * math.sqrt(self.d) + self.pos(x.shape[1], x.device), src_key_padding_mask=None if even else x == 0)
            return self.head(out[:, 0]).squeeze(-1).float() - self.alpha * cost * LN2

    return Net()


def collate(parts, dev):
    """[(問題, 候補の番号, 印の番号)] を1つの束にする"""
    import numpy as np
    import torch
    n, width = sum(len(j) for _, j, _ in parts), max(int(q['len'][j].max()) for q, j, _ in parts)
    x, marks = np.zeros((n, width), dtype=np.int64), np.zeros((n, width, len(MARKS)), dtype=np.int32)
    at = 0
    for q, j, names in parts:
        w, e = min(width, q['x'].shape[1]), at + len(j)
        some = q['x'][j, :w]
        x[at:e, :w], marks[at:e, :w, 0], marks[at:e, :w, 1:] = names[some], q['kind'][some], q['marks'][j, :w]
        gone = np.arange(width)[None, :] >= q['len'][j][:, None]
        x[at:e][gone], marks[at:e][gone] = 0, 0
        at = e
    return torch.from_numpy(x).to(dev), torch.from_numpy(marks).to(dev)


def bundles(items, budget, dev, view):
    """点を付けるための束。安い順に view 個までの候補を、長さの同じものどうしでまとめ、GPU に置いておく。"""
    import numpy as np
    import torch
    size, cost = np.concatenate([q['len'][:view] for q in items]), np.concatenate([q['cost'][:view] for q in items])
    cuts = np.cumsum([0] + [len(q['cost'][:view]) for q in items])
    x = np.zeros((cuts[-1], size.max()), dtype=np.int16)
    marks = np.zeros((*x.shape, len(MARKS)), dtype=np.uint8)
    for q, b, e in zip(items, cuts, cuts[1:]):
        w = min(x.shape[1], q['x'].shape[1])
        some = q['x'][:view, :w]
        x[b:e, :w], marks[b:e, :w, 0], marks[b:e, :w, 1:] = q['names'][some], q['kind'][some], q['marks'][:view, :w]
    out = []
    for n in np.unique(size).tolist():
        same_size = np.flatnonzero(size == n)
        for rows in np.split(same_size, range(budget // n, len(same_size), budget // n)):
            out.append((rows, *(torch.from_numpy(v).to(dev) for v in (x[rows, :n], marks[rows, :n], cost[rows]))))
    return out, cuts


def scores(net, bundled):
    """すべての候補の点。問題ごとに分けて返す。"""
    import numpy as np
    import torch
    some, cuts = bundled
    out = np.zeros(cuts[-1], dtype=np.float64)
    net.eval()
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        for rows, s in [(rows, net(x.int(), marks.int(), cost, True)) for rows, x, marks, cost in some]:
            out[rows] = s.cpu().numpy()
    net.train()
    return [out[b:e] for b, e in zip(cuts, cuts[1:])]


def choose(q, s):
    """同じ答えになる候補の確からしさを足し、最も高い答えの、最もありそうな候補の番号を返す（onjel の Trace::shown と同じ考え）"""
    import numpy as np
    if not len(s): return None
    answer = q['answer'][:len(s)]
    mass = np.bincount(answer, np.exp(s - s.max()))
    return int(np.where(answer == mass.argmax(), s, -np.inf).argmax())


def told(q, j):
    """選んだ候補の、答えと手順"""
    return {'pred': None, 'program': None} if j is None else {'pred': json.loads(q['answers'])[q['answer'][j]], 'program': q['texts'].split('\n')[j]}


def judge(items, all_scores):
    """正答率（表の単位の95%の幅つき）と、正解の候補に集まる確からしさの、負の対数の平均"""
    import numpy as np
    picks = [choose(q, s) for q, s in zip(items, all_scores)]
    right = {q['id']: int(j is not None and q['ok'][j]) for q, j in zip(items, picks)}
    rate = mean(right, {q['id']: q['context'] for q in items})
    loss = [np.logaddexp.reduce(s) - np.logaddexp.reduce(s[q['ok'][:len(s)]]) for q, s in zip(items, all_scores) if q['ok'][:len(s)].any()]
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


def draw(some, k, cost, near, rng):
    """some から k 個を、くじで取り出す。費用が1ビット安いごとに、2^near 倍選ばれやすい。返すのは、番号と、選ばれやすさを打ち消す重みの対数（取り出さなかった分を、これで補う）。"""
    import numpy as np
    if len(some) <= k: return some, np.zeros(len(some), dtype=np.float32)
    ease = -near * LN2 * cost[some]
    luck = ease + rng.gumbel(size=len(some))
    order = np.argpartition(-luck, k)
    taken = order[:k]
    # 上位 k 個のくじ引きでは、k+1 番目の値より上に来る確率の逆数を重みにすると、足し合わせた値の見積もりが偏らない
    return some[taken], -np.log(-np.expm1(-np.exp(ease[taken] - luck[order[k]]))).astype(np.float32)


def slope(net, opt, batch, a, rng, dev):
    """1歩分の勾配をためる。返すのは、正解の候補に集まる確からしさの、負の対数の平均。"""
    import numpy as np
    import torch
    parts = []
    for q in batch:
        ps, pw = draw(np.flatnonzero(q['ok']), a.maxpos, q['cost'], a.near, rng)
        ns, nw = draw(np.flatnonzero(~q['ok']), a.sample - len(ps), q['cost'], a.near, rng)
        parts.append((q, np.concatenate([ps, ns]), anonymous(q, a.hide, rng), np.concatenate([pw, nw])))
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
        x, marks = collate([p[:3] for p in g], dev)
        cost = torch.from_numpy(np.concatenate([q['cost'][j] for q, j, *_ in g])).to(dev)
        who = torch.from_numpy(np.repeat(np.arange(len(g)), [len(p[1]) for p in g])).to(dev)
        good = torch.from_numpy(np.concatenate([q['ok'][j] for q, j, *_ in g])).to(dev)
        with torch.autocast('cuda', dtype=torch.bfloat16): score = net(x, marks, cost)
        full = torch.full((len(g), len(score)), float('-inf'), device=dev)
        full[who, torch.arange(len(score), device=dev)] = score + torch.from_numpy(np.concatenate([p[3] for p in g])).to(dev)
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
    items, table, k = unpack(a.pack, list(lines(a.list)))
    hold, held, hk = unpack(a.hold)
    if k != hk: raise SystemExit('K が違います')
    if {q['context'] for q in items} & {q['context'] for q in hold}: raise SystemExit('学ぶ問題と HOLD に、同じ表があります')
    vocab = vocabulary(items, table, a.least)
    encode(items, table, vocab, a); encode(hold, held, vocab, a)
    own = [q for q in items if q['ok'].any()]
    torch.manual_seed(a.seed)
    net = build(a.size, WORD + len(vocab), a.drop).to(dev)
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
    view = a.view or k
    bundled = bundles(hold, a.budget, dev, view)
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
                torch.save({'state': s, 'net': net.state_dict(), 'calm': calm.state_dict(), 'opt': opt.state_dict(), 'sched': sched.state_dict(),
                            'rng': rng.bit_generator.state, 'cpu_rng': torch.get_rng_state(), 'gpu_rng': torch.cuda.get_rng_state()}, a.out + '.ckpt.new')
                os.replace(a.out + '.ckpt.new', a.out + '.ckpt')
            if crowded:
                print('ほかのプログラムが GPU を使い始めたので、いったん止めます', file=sys.stderr)
                sys.exit(75)
            began = time.time()
    net.load_state_dict(s['best_net'])
    if view < k: bundled = bundles(hold, a.budget, dev, k)
    picks, right, rate, vloss = judge(hold, scores(net, bundled))
    with open(a.out + '.hold.jsonl', 'w', encoding='utf-8', newline='\n') as f:
        for q, j in zip(hold, picks): f.write(json.dumps({'id': q['id'], 'correct': right[q['id']], **told(q, j)}, ensure_ascii=False) + '\n')
    setup = {n: getattr(a, n) for n in ('size', 'answer', 'seed', 'lr', 'steps', 'every', 'patience', 'view', 'qbatch', 'sample', 'maxpos', 'near', 'drop', 'hide', 'smooth', 'decay', 'least')}
    setup['n'] = len(items)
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
    started, cpu = time.time(), time.process_time()
    encode(items, table, c['vocab'], own)
    net = build(own.size, WORD + len(c['vocab']), own.drop).to(dev)
    net.load_state_dict(c['net'])
    bundled = bundles(items, a.budget, dev, k)
    torch.cuda.synchronize(); solving = time.time()
    all_scores = scores(net, bundled)
    solving = time.time() - solving
    with open(a.out + '.test.jsonl', 'w', encoding='utf-8', newline='\n') as f:
        for q, s in zip(items, all_scores): f.write(json.dumps({'id': q['id'], **told(q, choose(q, s))}, ensure_ascii=False) + '\n')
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
    p.add_argument('--k', type=int, default=1024, help='経験なしの順の上位 K 個の候補だけを使う（20.10 の3）')
    p.add_argument('--blind', action='store_true')
    p.add_argument('--workers', type=int, default=6)
    p = sub.add_parser('learn')
    for n in ('list', 'pack', 'hold', 'out'): p.add_argument(n)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--size', choices=sorted(SIZES), default='s')
    p.add_argument('--answer', type=int, default=0, help='手順の答えも読むか')
    p.add_argument('--least', type=int, default=3, help='語彙に入れる語の、出てくる回数の下限')
    p.add_argument('--qbatch', type=int, default=16, help='1歩で見る問題の数')
    p.add_argument('--sample', type=int, default=32, help='1問から1歩で見る候補の数（正解の候補を含む）')
    p.add_argument('--maxpos', type=int, default=8, help='そのうち正解に着く候補の上限')
    p.add_argument('--near', type=float, default=0.5, help='費用の安い候補を、どれだけ選びやすくするか（0 なら、どれも同じ。1 なら、経験なしの順の確からしさどおり）')
    p.add_argument('--steps', type=int, default=4000)
    p.add_argument('--every', type=int, default=250)
    p.add_argument('--patience', type=int, default=6)
    p.add_argument('--view', type=int, default=256, help='止める時点を選ぶときに点を付ける候補の数（安い順。0 なら K 個すべて）。選んだ後の成績は、いつも K 個で測る')
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--drop', type=float, default=0.1)
    p.add_argument('--hide', type=float, default=0.0, help='知っている語を、1歩ごとにこの割合で名無しにする')
    p.add_argument('--smooth', type=float, default=0.0, help='重みの移動平均の、1歩ごとに残す割合。0なら使わない')
    p.add_argument('--decay', type=float, default=0.01)
    p.add_argument('--tokens', type=int, default=12000, help='1度に勾配を計算する印の数の上限（GPU のメモリを抑える）')
    p.add_argument('--budget', type=int, default=32768, help='点を付けるときの1つの束の印の数')
    p.add_argument('--gpu-mb', type=int, default=3600, help='GPU のメモリの上限')
    p.add_argument('--others-mb', type=int, default=2100, help='ほかのプログラムがこれより多く使い始めたら、続きから再開できる形で止める')
    p.add_argument('--keep', type=int, default=1, help='途中経過を残すか')
    p = sub.add_parser('answer')
    for n in ('test', 'out'): p.add_argument(n)
    p.add_argument('--budget', type=int, default=32768)
    p.add_argument('--gpu-mb', type=int, default=3600)
    a = ap.parse_args()
    {'pack': pack, 'learn': learn, 'answer': answer}[a.do](a)


if __name__ == '__main__': main()
