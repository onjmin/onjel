"""M4 の比べる相手（research/22.5）。一から学ぶ小さな網。

onjel と同じ素子・候補・手がかりを受け取り、自分で探しながら、質問と正解だけから学ぶ。探索と答え合わせは onjel の
実行ファイル（src/rival.rs）が受け持ち、ここは「次にどれを選ぶか」の確からしさだけを答える。学習済みの重みも語彙も
使わず、正しい手順はどこにも渡さない。

    python -I m4_rival.py --exe onjel --base kb.json --learn learn.jsonl --hold hold.jsonl --size m --way a --out 出力

--base を付けなければ、表の質問（M2 の一覧）で同じことをする。
"""
import argparse, copy, json, math, os, subprocess, time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

LN2 = math.log(2)
SIZES = {  # 読む側の幅、頭の数、層の数、手順の側の幅、候補の幅
    's': (128, 4, 3, 128, 64),
    'm': (256, 4, 5, 256, 128),
    'l': (384, 6, 8, 384, 128),
}
ANONS = 48  # 知らない語に、問題ごとに付ける名無しの番号の数
WORD = 2 + ANONS  # 0 余白、1 知らない列の語、2〜 名無し、その後が語彙
READ = 400  # 1度に読む質問の数
CROSS, WIDE = 1 << 18, 32  # 組のまま渡す手がかり（way b）の置き場所の数と、列の組の幅


# onjel とのやりとり ---------------------------------------------------------------
class Onjel:
    def __init__(self, a, questions):
        args = [a.exe, 'experiment', *(['kb-rival', '--base', a.base] if a.base else ['rival'])]
        env = {**os.environ, 'RAYON_NUM_THREADS': str(a.threads)}
        self.p = subprocess.Popen([*args, '--learn', a.learn, '--questions', questions], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, bufsize=1 << 20, env=env)

    def read(self):
        line = self.p.stdout.readline()
        if not line: raise SystemExit('onjel が途中で終わりました')
        head, out = json.loads(line), {}
        for name, kind, count in head['arrays']:
            out[name] = np.empty(count, dtype=kind)
            if count: self.p.stdout.readinto(memoryview(out[name]).cast('B'))
        return out, head['more']

    def order(self, **k):
        self.p.stdin.write((json.dumps(k) + '\n').encode())
        self.p.stdin.flush()

    def answer(self, floats):
        self.p.stdin.write(b'%d\n' % len(floats))
        self.p.stdin.write(floats.astype('<f4', copy=False).tobytes())
        self.p.stdin.flush()

    def close(self):
        self.order(do='quit')
        self.p.stdin.close()
        self.p.wait()


# 質問ごとに変わらないもの ----------------------------------------------------------
def spans(ends):
    ends = ends.astype(np.int64)
    start = np.concatenate([[0], ends[:-1]])[:len(ends)]
    return start, ends - start


def places(mask):
    """ビットの並び → (何行目か, 立っている位置)。行の順"""
    rows, at = [], []
    for b in range(64):
        r = np.flatnonzero(mask >> b & 1)
        rows.append(r); at.append(np.full(len(r), b))
    rows, at = np.concatenate(rows), np.concatenate(at)
    order = np.argsort(rows, kind='stable')
    return rows[order], at[order]


def mix(a, b):
    """src/guide.rs の mix と同じ"""
    with np.errstate(over='ignore'):
        a, b = np.uint64(a), np.uint64(b)
        x = (a ^ (b << np.uint64(32) | b >> np.uint64(32))) * np.uint64(0x9E3779B97F4A7C15)
        x = ((x ^ (x >> np.uint64(29))) + b) * np.uint64(0xBF58476D1CE4E5B9)
        return x ^ (x >> np.uint64(32))


def feature(kind, a, b):
    """手がかりの番号。src/guide.rs の feature と同じ"""
    return mix(mix(kind, a), b).astype(np.int64)


def lookup(table, x):
    """並べた table での番号。無ければ -1"""
    if not len(table): return np.full(len(x), -1)
    i = np.minimum(np.searchsorted(table, x), len(table) - 1)
    return np.where(table[i] == x, i, -1)


class Board:
    """質問と列の中身を、網の番号に直して置いたもの。語彙と手がかりの一覧は、学ぶ問題だけから作る。"""

    def __init__(self, d, more, a, dev):
        self.learned, self.names, self.ops, self.holes = more['learned'], more['names'], more['ops'], more['holes']
        n, total, given = self.learned, len(d['q_pool']), {}
        tok_start, tok_size = spans(d['token_ends'])
        tok_q = np.repeat(np.arange(total), tok_size)
        tag_start, tag_size = spans(d['col_tag_ends'])
        # 語彙：学ぶ質問に least 問以上か、学ぶ質問の列の名前に least_tag 問以上出てくる語
        seen = np.unique(np.stack([d['tokens'][tok_q < n], tok_q[tok_q < n]]), axis=1)[0]
        pools, uses = np.unique(np.stack([d['q_pool'][:n], d['q_cols'][:n]]), axis=1, return_counts=True)
        heads = [np.repeat(np.unique(d['col_tags'][tag_start[p]:tag_start[p + c - 1] + tag_size[p + c - 1]]), min(u, a.least_tag)) for (p, c), u in zip(pools.T, uses)]
        words, counts = np.unique(seen, return_counts=True)
        tags, more_counts = np.unique(np.concatenate(heads), return_counts=True)
        vocab = self.vocab = np.union1d(words[counts >= a.least], tags[more_counts >= a.least_tag])
        self.words = WORD + len(vocab)
        ids = lookup(vocab, d['tokens'])
        tok_id = np.where(ids >= 0, ids + WORD, 0)
        for q in np.unique(tok_q[ids < 0]):  # 知らない語は、出てきた順に名無しの番号にする
            s = slice(tok_start[q], tok_start[q] + tok_size[q])
            order = {}
            for i in np.flatnonzero(ids[s] < 0) + tok_start[q]:
                tok_id[i] = 2 + order.setdefault(d['tokens'][i], len(order)) % ANONS
        tag_id = lookup(vocab, d['col_tags'])
        given.update(tok_id=tok_id, tok_shape=d['token_shape'], tok_known=d['token_known'], tok_start=tok_start, tok_size=tok_size,
                     tok_rare=np.clip(d['token_bits'], 0, 15).astype(np.int64),
                     tag_id=np.where(tag_id >= 0, tag_id + WORD, 1), tag_start=tag_start, tag_size=tag_size,
                     sort=d['col_sort'], place=d['col_place'], pool=d['q_pool'], cols=d['q_cols'],
                     map_start=np.cumsum(d['q_cols'], dtype=np.int64) - d['q_cols'], accepts=d['accepts'].reshape(-1, len(self.ops)))
        # 前もって決まる手がかり（番号は onjel のもの）。学ぶ問題に出てこないものは 0
        rows = {k: spans(d[f'{k}_ends']) for k in ('value', 'literal', 'named')}
        cue_spans = {k: spans(d[f'{k}_cue_ends']) for k in ('value', 'literal')}
        cue_spans['named'] = (np.arange(len(d['named_col'])) * 7, np.full(len(d['named_col']), 7))
        own = {}
        for k, (start, size) in rows.items():
            cs, cn = cue_spans[k]
            own[k] = np.repeat(np.repeat(np.arange(total), size), cn) < n
        known = self.known = np.unique(np.concatenate([d[f'{k}_cues'][own[k]] for k in rows]))
        self.cues = 1 + len(known)
        for k, (start, size) in rows.items():
            cs, cn = cue_spans[k]
            row, at = places(d[f'{k}_at'])
            q = np.repeat(np.arange(total), size)
            given.update({f'{k}_start': start, f'{k}_size': size, f'{k}_cue_start': cs, f'{k}_cue_size': cn,
                          f'{k}_cue': lookup(known, d[f'{k}_cues']) + 1, f'{k}_at_start': np.searchsorted(row, np.arange(len(q))),
                          f'{k}_at_size': np.bincount(row, minlength=len(q)), f'{k}_at': at})
        given.update(value_col=d['value_col'], named_col=d['named_col'])
        # 列ごとの、名前が現れた列としての番号（1から。現れなければ 0）
        where = np.zeros(int(d['q_cols'].sum()), dtype=np.int32)
        q = np.repeat(np.arange(total), rows['named'][1])
        where[given['map_start'][q] + d['named_col']] = 1 + np.arange(len(q))
        # 質問にある数の候補の数（20番）と、名前の全体が一致した所の数（21番）
        ws, wn = spans(d['word_ends'])
        asked, counts = np.repeat(np.arange(total), wn), np.zeros(total, dtype=np.int64)
        for kind, most, step in ((20, 3, 4), (21, 4, 1)):
            for i in range(most): counts[asked[d['words'] == feature(kind, i, 0)]] += i * step
        given.update(counts=counts)
        # 組のまま渡す手がかり（way b）に使う、onjel の「質問の語と、隣り合う2語」
        used = self.pairs = np.unique(d['words'][:int(d['word_ends'][n - 1])])
        given.update(pair_id=lookup(used, d['words']) + 1, pair_start=ws, pair_size=wn)
        for k, v in given.items(): setattr(self, k, torch.from_numpy(np.ascontiguousarray(v).astype(np.int64)).to(dev))
        self.map = torch.from_numpy(where).to(dev)
        self.costs = {k: torch.from_numpy(d[k].copy()).to(dev) for k in ('value_cost', 'named_cost', 'other_cost')}
        self.able = torch.stack([self.cols >= 0, self.cols > 0, self.value_size > 0, self.literal_size > 0], 1)
        self.dev = dev


def ranges(start, size):
    """start[i] から size[i] 個ずつの番号をつなげたものと、それぞれが何番目の i か"""
    which = torch.repeat_interleave(torch.arange(len(size), device=size.device), size)
    first = size.cumsum(0) - size
    return start[which] + torch.arange(len(which), device=size.device) - first[which], which


def pooled(x, which, n):
    """which ごとの平均"""
    count = torch.zeros(n, device=x.device).index_add_(0, which, torch.ones(len(which), device=x.device)).clamp_min(1)
    return x.new_zeros(n, x.shape[1]).index_add(0, which, x) / count[:, None].to(x.dtype)


def spread(x, which, n):
    """which ごとに、合計を1にした確率の対数（log softmax）"""
    top = torch.full((n,), -torch.inf, device=x.device).scatter_reduce(0, which, x.detach(), 'amax')
    total = torch.zeros(n, device=x.device).index_add(0, which, (x - top[which]).exp())
    return x - (top + total.log())[which], top + total.log()


# 網 --------------------------------------------------------------------------------
QUICK = 20  # 組ごとに1つだけの重みは、めったに動かないので、1回に大きく動かす


class Seen:
    """質問をまとめて読んだ結果"""


class Net(nn.Module):
    def __init__(self, a, board):
        super().__init__()
        d, heads, layers, dh, dk = SIZES[a.size]
        self.d, self.heads, self.dh, self.dk, self.way, self.board = d, heads, dh, dk, a.way, board
        ops = self.nops = len(board.ops)
        std = d ** -0.5
        def table(n, w, pad=None, std=std):
            e = nn.Embedding(n, w, padding_idx=pad)
            nn.init.normal_(e.weight, std=std)
            if pad is not None: nn.init.zeros_(e.weight[pad:pad + 1])
            return e
        def zero(m):
            for p in m.parameters(): nn.init.zeros_(p)
            return m
        # 質問の語。列の名前の語も同じ表を使うので、同じ語は同じ向きを向く
        self.word, self.shape, self.known, self.rare = table(board.words, d, 0), table(8, d), table(2, d), table(16, d)
        self.counts = table(12, d)
        self.cue = table(board.cues, dk, 0, dk ** -0.5)
        self.sort, self.place = table(16, d), table(4, d)
        self.column = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Dropout(a.drop), nn.Linear(d, dk))
        self.unnamed = nn.Parameter(torch.zeros(dk))
        self.value_column = nn.Linear(dk, dk, bias=False)
        self.link = nn.Linear(3 * dk, d)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, a.drop, activation='gelu', batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, norm=nn.LayerNorm(d), enable_nested_tensor=False)
        self.first = nn.Parameter(torch.randn(d) * std)
        self.spots = nn.ModuleDict({k: nn.Linear(d, dk, bias=False) for k in ('value', 'literal', 'named')})
        # 手順の側。1歩ごとに、それまでの手順の全部をまとめた状態を作り直す
        self.start, self.attend = nn.Linear(d, dh), nn.Linear(d, 2 * dh)
        self.op, self.hole = table(ops + 1, dh, std=dh ** -0.5), nn.Linear(dk, dh, bias=False)
        self.kinds, self.last_kind, self.steps = (table(n, dh, std=dh ** -0.5) for n in (196 * 4, (ops + 1) * 196, 9))
        self.gates, self.fresh = nn.Linear(2 * dh, 2 * dh), nn.Linear(2 * dh, dh)
        self.look, self.used = nn.Linear(dh, dh), nn.Parameter(torch.zeros(self.heads))
        self.norm_in, self.norm_out = nn.LayerNorm(dh), nn.LayerNorm(dh)
        self.mix = nn.Sequential(nn.Linear(3 * dh, 2 * dh), nn.GELU(), nn.Dropout(a.drop), nn.Linear(2 * dh, dh))
        # 答える側。どれも 0 から始めるので、学ぶ前は結び付けの費用だけの順（経験なしの onjel と同じ）になる
        self.next = zero(nn.Linear(dh, ops))
        self.ends = nn.ModuleList(table(n, dh, std=dh ** -0.5) for n in (64, 64 * (ops + 1), 5, 5, 6, 4 * (ops + 1), ops + 1, 9))
        self.stop = nn.Sequential(nn.LayerNorm(dh), nn.Linear(dh, dh), nn.GELU(), zero(nn.Linear(dh, 1)))
        self.gate, self.ask, self.own = zero(nn.Embedding(ops, dh)), zero(nn.Linear(dh, dk, bias=False)), zero(nn.Embedding(ops, dk))
        self.flag, self.alpha = zero(nn.Embedding(ops * 4, 1)), zero(nn.Embedding(ops, 1))
        self.drop = nn.Dropout(a.drop)
        if self.way == 'b':  # 質問の語と、素子・列の語・答えの形の組を、組のまま渡す
            self.cross = nn.Parameter(torch.randn(CROSS, WIDE) * 0.1 * WIDE ** -0.5)
            self.cross_op, self.cross_stop = zero(nn.Embedding(CROSS, 1)), zero(nn.Embedding(CROSS, 1))
            self.cross_ask, self.cross_own = zero(nn.Linear(dh, WIDE, bias=False)), zero(nn.Embedding(ops, WIDE))

    # 質問を読む
    def columns(self, rows, hide):
        b = self.board
        tags, which = ranges(b.tag_start[rows], b.tag_size[rows])
        ids = b.tag_id[tags]
        if hide: ids = torch.where(torch.rand(len(ids), device=b.dev) < hide, 1, ids)
        name = pooled(self.word(ids), which, len(rows)) * b.tag_size[rows].clamp_min(1).sqrt()[:, None]
        return self.column(name + self.sort(b.sort[rows]) + self.place(b.place[rows]))

    def rows_of(self, kind, qs):
        """質問 qs の、値・数・名前の現れた列の候補。(全体での番号, 何番目の質問か, 手がかりの和)"""
        b = self.board
        rows, which = ranges(getattr(b, f'{kind}_start')[qs], getattr(b, f'{kind}_size')[qs])
        size = getattr(b, f'{kind}_cue_size')[rows]
        cues = getattr(b, f'{kind}_cue')[ranges(getattr(b, f'{kind}_cue_start')[rows], size)[0]]
        if not len(rows): return rows, which, self.cue(cues)
        return rows, which, F.embedding_bag(cues, self.cue.weight, size.cumsum(0) - size, mode='sum', padding_idx=0)

    def encode(self, qs, hide=0.0, chunk=512):
        b, s, n = self.board, Seen(), len(qs)
        # 列。同じ列の並びを使う質問は、まとめて1度だけ計算する
        pools, back = torch.unique(b.pool[qs], return_inverse=True)
        sizes = torch.zeros_like(pools).scatter_(0, back, b.cols[qs])
        fixed = self.columns(ranges(pools, sizes)[0], hide)
        pool_base = (sizes.cumsum(0) - sizes)[back]
        kinds = {k: self.rows_of(k, qs) for k in ('value', 'literal', 'named')}
        rows, which, x = kinds['value']
        x = x + self.value_column(fixed[pool_base[which] + b.value_col[rows]])
        kinds['value'] = rows, which, x
        # 語ごとに、その語と結び付く候補を、費用の安いものほど重く混ぜる
        tok, tq = ranges(b.tok_start[qs], b.tok_size[qs])
        tok_base = b.tok_size[qs].cumsum(0) - b.tok_size[qs]
        spots, near = {}, []
        for k, (rows, which, x) in kinds.items():
            at, r = ranges(getattr(b, f'{k}_at_start')[rows], getattr(b, f'{k}_at_size')[rows])
            t = tok_base[which[r]] + getattr(b, f'{k}_at')[at]
            spots[k] = t, r
            w = torch.ones(len(rows), device=b.dev) if k == 'literal' else torch.exp2(-b.costs[f'{k}_cost'][rows])
            if k == 'named': x = x + fixed[pool_base[which] + b.named_col[rows]]
            w = w[r][:, None]
            total = torch.zeros(len(tok), 1, device=b.dev).index_add_(0, t, w)
            near.append(x.new_zeros(len(tok), self.dk).index_add(0, t, x[r] * w.to(x.dtype)) / (total + 1e-3).to(x.dtype))
        ids = b.tok_id[tok]
        if hide:
            # 名無しの番号を入れ替え、知っている語も一部を名無しにする（特定の語を覚え込まないように）
            turn = torch.rand(n, ANONS, device=b.dev).argsort(1)
            ids = torch.where((ids < WORD) & (ids > 1), 2 + turn[tq, (ids - 2).clamp(0, ANONS - 1)], ids)
            local = torch.arange(len(tok), device=b.dev) - tok_base[tq]
            ids = torch.where(torch.rand(len(ids), device=b.dev) < hide, 2 + turn[tq, local % ANONS], ids)
        x = self.word(ids) + self.shape(b.tok_shape[tok]) + self.known(b.tok_known[tok]) + self.rare(b.tok_rare[tok]) + self.link(torch.cat(near, 1))
        out, firsts = torch.zeros(len(tok), self.d, device=b.dev, dtype=x.dtype), torch.zeros(n, self.d, device=b.dev, dtype=x.dtype)
        order = torch.argsort(b.tok_size[qs], stable=True) if n > chunk else torch.arange(n, device=b.dev)
        for i in range(0, n, chunk):
            own = order[i:i + chunk]
            size = b.tok_size[qs[own]]
            wide = int(size.max()) if len(size) else 0
            grid = torch.arange(wide, device=b.dev)[None]
            some = grid < size[:, None]
            at = (tok_base[own][:, None] + grid)[some]
            pad = x.new_zeros(len(own), wide + 1, self.d)
            pad[:, 0] = self.first + self.counts(b.counts[qs[own]])
            pad[:, 1:][some] = x[at]
            y = self.encoder(self.drop(pad * math.sqrt(self.d) + self.pos(wide + 1).to(x.dtype)),
                             src_key_padding_mask=torch.cat([torch.zeros_like(size, dtype=torch.bool)[:, None], ~some], 1))
            out = out.index_put((at,), y[:, 1:][some].to(out.dtype))
            firsts = firsts.index_put((own,), y[:, 0].to(firsts.dtype))
        # 候補に、質問の中のその場所の読みを足す
        keys, costs, base = [x.new_zeros(1, self.dk), fixed + self.unnamed], [torch.zeros(1 + len(fixed), device=b.dev)], {'column': 1 + pool_base}
        at = 1 + len(fixed)
        for k, (rows, which, x) in kinds.items():
            t, r = spots[k]
            keys.append(x + self.spots[k](pooled(out[t], r, len(rows))))
            costs.append(torch.zeros(len(rows), device=b.dev) if k == 'literal' else b.costs[f'{k}_cost'][rows])
            size = getattr(b, f'{k}_size')[qs]
            base[k] = at + size.cumsum(0) - size
            at += len(rows)
        s.keys, s.costs, s.base, s.other = self.drop(torch.cat(keys)), torch.cat(costs), base, b.costs['other_cost'][qs]
        s.start = torch.tanh(self.start(firsts))
        k, v = self.attend(out).chunk(2, 1)
        s.k, s.v = (z.reshape(len(tok), self.heads, -1) for z in (k, v))
        s.tok_base, s.tok_size, s.wide = tok_base, b.tok_size[qs], int(b.tok_size[qs].max())
        s.named_start, s.map_start = b.named_start[qs], b.map_start[qs]
        if self.way == 'b':
            size = b.pair_size[qs][:, None]
            grid = torch.arange(int(size.max()), device=b.dev)[None]
            s.words = torch.where(grid < size, b.pair_id[(b.pair_start[qs][:, None] + grid).clamp_max(len(b.pair_id) - 1)], 0)
            slots = self.slot(1, s.words[:, :, None], torch.arange(self.nops, device=b.dev))
            s.op_bias = QUICK * (self.cross_op(slots).squeeze(-1) * (s.words > 0)[:, :, None]).sum(1)
            s.crossed, s.cross_base = self.crosses(qs), b.cols[qs].cumsum(0) - b.cols[qs]
        return s

    def crosses(self, all, chunk=8):
        """質問の語と、列の種類・列の語の組（44・45番）の和を、質問と列のすべての組について"""
        b, out = self.board, []
        for qs in all.split(chunk):
            cols, q = ranges(b.pool[qs], b.cols[qs])
            parts = 1 + b.tag_size[cols]
            size = b.pair_size[qs][q] * parts
            i, at = ranges(torch.zeros_like(size), size)
            w = b.pair_id[b.pair_start[qs][q][at] + i // parts[at]]
            tag, col = i % parts[at] - 1, cols[at]
            word = b.tag_id[(b.tag_start[col] + tag).clamp_min(0)] + 16
            ids = torch.where(tag < 0, self.slot(5, w, b.sort[col]), self.slot(6, w, word))
            x = F.embedding_bag(torch.where(w > 0, ids, 0), self.cross, size.cumsum(0) - size, mode='sum', padding_idx=0)
            out.append(x if torch.is_grad_enabled() or b.dev != 'cuda' else x.to(torch.bfloat16))  # 探すときは、置く量を半分にする
        return torch.cat(out)

    def pos(self, n):
        p = torch.arange(n, device=self.board.dev, dtype=torch.float32)[:, None]
        k = torch.exp(torch.arange(0, self.d, 2, device=self.board.dev, dtype=torch.float32) * (-math.log(10000.0) / self.d))
        return torch.stack([torch.sin(p * k), torch.cos(p * k)], 2).flatten(1)

    @staticmethod
    def slot(kind, a, b):
        """組の置き場所"""
        x = (a * 0x9E3779B1 + b * 0x85EBCA77 + kind * 0xC2B2AE3D) & 0x7FFFFFFFFFFF
        return ((x ^ (x >> 15)) * 0x2545F491 & 0x7FFFFFFFFFFF) >> 13 & (CROSS - 1)

    def key(self, s, q, kind, i):
        """候補 i の表での場所（2つの和）と、結び付けの費用。穴がなければ、0番（空）を指す"""
        b = self.board
        column = kind == 1
        named = torch.where(column, b.map[(s.map_start[q] + torch.where(column, i, 0))].long(), 0)
        base = torch.where(column, s.base['column'][q], torch.where(kind == 2, s.base['value'][q], s.base['literal'][q]))
        second = torch.where(named > 0, s.base['named'][q] + named - 1 - s.named_start[q], 0)
        first = torch.where(kind > 0, base + i, 0)
        return first, second, s.costs[first] + s.costs[second] + torch.where(column & (named == 0), s.other[q], 0.0)

    # 1歩
    def step(self, s, q, rec, parent, wide):
        """親の状態と、いま実行した素子から、この節の状態を作る。wide は、質問の長さの上限"""
        op, i, kind, form, values, steps = rec[:, 3:9].unbind(1)
        last = torch.where(op == 255, self.nops, op)
        one, two, _ = self.key(s, q, kind, i)
        filled = s.keys[one] + s.keys[two]
        about = self.kinds(form * 4 + values) + self.last_kind(last * 196 + form) + self.steps(steps)
        x = self.drop(self.norm_in(self.op(last) + self.hole(filled) + about))
        z, r = torch.sigmoid(self.gates(torch.cat([x, parent], 1))).chunk(2, 1)
        h = (1 - z) * parent + z * torch.tanh(self.fresh(torch.cat([x, r * parent], 1)))
        # 質問を見る。使い終えた語かどうかも効かせる
        grid = torch.arange(wide, device=q.device)[None]
        some = grid < s.tok_size[q][:, None]
        at = torch.where(some, s.tok_base[q][:, None] + grid, 0)
        used = (rec[:, 16] & 0xFFFFFFFF) | (rec[:, 17] << 32)
        used = (used[:, None] >> grid.clamp_max(63) & 1)[:, None] * self.used.to(h.dtype)[None, :, None]
        look = self.look(h).reshape(len(h), self.heads, -1)
        score = torch.einsum('nhd,nlhd->nhl', look, s.k[at]) / math.sqrt(look.shape[2]) + used
        share = score.masked_fill(~some[:, None], -1e4).softmax(-1)
        seen = torch.einsum('nhl,nlhd->nhd', share, s.v[at]).flatten(1)
        return self.norm_out(h + self.mix(torch.cat([h, seen, about], 1)))

    def light(self, half):
        """1歩の計算だけを16ビットにした写し。探すときに使う。点数は、下の2つで32ビットのまま計算する"""
        new = copy.copy(self)
        new._modules = {k: copy.deepcopy(m).to(half) if k in LIGHT else m for k, m in self._modules.items()}
        return new

    def judge(self, s, q, rec, h):
        """止まるか、次はどの素子か"""
        with torch.autocast(q.device.type, enabled=False):
            h = h.float()
            op, values, steps, shape, size, share, left, echo = (rec[:, i] for i in (3, 7, 8, 11, 12, 13, 14, 15))
            last, shape = torch.where(op == 255, self.nops, op), shape * 4 + size
            ids = (shape, shape * (self.nops + 1) + last, share, left, echo * 3 + size.clamp_max(2), values * (self.nops + 1) + last, last, steps)
            stop = self.stop(h + sum(e(i) for e, i in zip(self.ends, ids))).squeeze(-1)
            ops = self.next(h)
            if self.way == 'b':
                w = s.words[q]
                kinds = torch.stack([self.slot(k, w, x[:, None]) for k, x in ((2, shape), (3, last), (4, echo))], 2)
                stop = stop + QUICK * (self.cross_stop(kinds).squeeze(-1) * (w > 0)[:, :, None]).sum((1, 2))
                ops = ops + s.op_bias[q]
            return stop, ops

    def fill(self, s, q, op, kind, count, picks, h):
        """穴に入れる候補の点（結び付けの費用に足す分）"""
        with torch.autocast(q.device.type, enabled=False):
            which = torch.repeat_interleave(torch.arange(len(q), device=q.device), count, output_size=len(picks))
            i, flag, each, who, act = picks & 0xFFFF, picks >> 16, kind[which], q[which], op[which]
            one, two, cost = self.key(s, who, each, i)
            about = h.float() * (1 + self.gate(op))
            ask = self.ask(about) + self.own(op)
            score = ((s.keys[one].float() + s.keys[two]) * ask[which]).sum(-1) / math.sqrt(self.dk) + self.flag(act * 4 + flag).squeeze(-1)
            if self.way == 'b':
                more = (self.cross_ask(about) + self.cross_own(op)) * (kind == 1)[:, None]
                at = torch.where(each == 1, s.cross_base[who] + i, 0)
                score = score + (s.crossed[at].float() * more[which]).sum(-1) / math.sqrt(WIDE)
            return score - self.alpha(act).squeeze(-1) * cost * LN2, which, cost


LIGHT = {'kinds', 'last_kind', 'steps', 'op', 'hole', 'norm_in', 'gates', 'fresh', 'look', 'mix', 'norm_out'}


# 探す ------------------------------------------------------------------------------
def join(parts):
    """分けて読んだ質問を1つにつなぐ。並びの中の場所は、前の分だけずらす"""
    s = Seen()
    def shift(name, by):
        at = np.cumsum([0] + [len(getattr(p, by)) for p in parts]).tolist()
        return torch.cat([getattr(p, name) + i for p, i in zip(parts, at)])
    def move(name):  # GPU に同じものを2つ持たないように、つなぐ間は CPU に置く
        dev, all = getattr(parts[0], name).device, []
        for p in parts:
            all.append(getattr(p, name).cpu())
            delattr(p, name)
        if dev.type == 'cuda': torch.cuda.empty_cache()
        setattr(s, name, torch.cat(all).to(dev))
    s.tok_base, s.wide = shift('tok_base', 'k'), max(p.wide for p in parts)
    at = np.cumsum([0] + [len(p.keys) for p in parts]).tolist()
    s.base = {k: torch.cat([p.base[k] + i for p, i in zip(parts, at)]) for k in parts[0].base}
    for name in ('keys', 'costs', 'other', 'start', 'k', 'v', 'tok_size', 'named_start', 'map_start'): move(name)
    if hasattr(parts[0], 'crossed'):
        wide = max(p.words.shape[1] for p in parts)
        s.words = torch.cat([F.pad(p.words, (0, wide - p.words.shape[1])) for p in parts])
        s.cross_base = shift('cross_base', 'crossed')
        for name in ('op_bias', 'crossed'): move(name)
    return s


@torch.no_grad()
def search(net, onjel, board, a, first, to, learning):
    """質問 first〜to を、網を頼りに探す。戻り値は、onjel の報告、答え、往復の回数"""
    dev = board.dev
    half = torch.bfloat16 if dev == 'cuda' else torch.float32
    net = net.eval().light(half)
    parts = []
    for i in range(first, to, READ):
        with torch.autocast(dev, half, enabled=dev == 'cuda'):
            s = net.encode(torch.arange(i, min(i + READ, to), device=dev))
        for name in ('keys', 'k', 'v', 'start', 'crossed'):
            if hasattr(s, name): setattr(s, name, getattr(s, name).to(half))
        parts.append(s)
        if dev == 'cuda': torch.cuda.empty_cache()
    s = join(parts)
    del parts
    store = torch.zeros(1 << 16, net.dh, device=dev, dtype=half)
    lengths = board.tok_size.cpu().numpy()
    onjel.order(do='search', learning=learning, slots=min(a.slots, (to - first + 1) // 2), ahead=a.ahead, **{'from': first, 'to': to})
    turns = 0
    while True:
        m, more = onjel.read()
        if more and more.get('done'): return m, more['answers'], turns
        turns += 1
        nodes, fills = m['nodes'].reshape(-1, 19), m['fills'].reshape(-1, 6)
        need = int(nodes[:, 2].max(initial=0)) + 1
        if need > len(store):  # 広げる間は CPU に置く（GPU に2つ持たないように）
            old, store = store.cpu(), None
            rec = q = parent = h = stop = ops = None
            if dev == 'cuda': torch.cuda.empty_cache()
            store = torch.zeros(need * 5 // 4, net.dh, device=dev, dtype=half)
            store[:len(old)].copy_(old)
        out = []
        for i in range(0, len(nodes), 1 << 12):
            own = nodes[i:i + (1 << 12)]
            rec = torch.from_numpy(own).to(dev).long()
            q = rec[:, 0] - first
            parent = torch.where((rec[:, 1] < 0)[:, None], s.start[q], store[rec[:, 1].clamp_min(0)])
            h = net.step(s, q, rec, parent, int(lengths[own[:, 0]].max()))
            store[rec[:, 2]] = h
            stop, ops = net.judge(s, q, rec, h)
            out.append(torch.cat([stop[:, None], ops], 1).flatten())
        # 穴は、候補が13万ほどたまるごとに分けて計算する
        ends = np.cumsum(fills[:, 5], dtype=np.int64)
        cuts = [0, *(np.flatnonzero(np.diff(ends >> 17)) + 1), len(fills)] if len(fills) else [0]
        for i, j in zip(cuts, cuts[1:]):
            fil = torch.from_numpy(fills[i:j]).to(dev).long()
            picks = torch.from_numpy(m['picks'][ends[i] - fills[i, 5]:ends[j - 1]]).to(dev).long()
            out.append(net.fill(s, fil[:, 1] - first, fil[:, 2], fil[:, 4], fil[:, 5], picks, store[fil[:, 0]])[0])
        onjel.answer(torch.cat(out).cpu().numpy())


# 学ぶ ------------------------------------------------------------------------------
class Lessons:
    """見つけた手順の木（src/rival.rs の Lesson）"""

    def __init__(self, m, dev):
        L = m['lessons'].reshape(-1, 5).astype(np.int64)
        nodes, steps, fills = m['nodes'].reshape(-1, 19).astype(np.int64), m['steps'].reshape(-1, 2).astype(np.int64), m['fills'].reshape(-1, 6).astype(np.int64)
        start = [np.cumsum(L[:, k]) - L[:, k] for k in range(1, 5)]
        owner = np.repeat(np.arange(len(L)), L[:, 1])
        up = np.where(nodes[:, 1] >= 0, nodes[:, 1] + start[0][owner], -1)  # 親（全体での番号）
        depth = np.zeros(len(nodes), dtype=np.int64)
        while True:  # 深さが変わらなくなるまで。親は必ず前にある（sound で確かめる）ので、終わる
            new = np.where(up >= 0, depth[up] + 1, 0)
            if (new == depth).all(): break
            depth = new
        # 手順の終わりから根までの節
        ends = m['ends'].astype(np.int64) + np.repeat(start[0], L[:, 4])
        who, at, own, now = np.arange(len(ends)), ends, [], []
        while len(at):
            own.append(who); now.append(at)
            keep = up[at] >= 0
            who, at = who[keep], up[at][keep]
        own, now = np.concatenate(own), np.concatenate(now)
        order = np.argsort(own, kind='stable')
        own, now = own[order], now[order]
        path_size = np.bincount(own, minlength=len(ends))
        give = dict(q=L[:, 0], node_start=start[0], node_size=L[:, 1], fill_start=start[1], fill_size=L[:, 2], end_start=start[3], end_size=L[:, 4],
                    nodes=nodes, steps=steps, fills=fills, picks=m['picks'], depth=depth, pick_start=np.cumsum(fills[:, 5]) - fills[:, 5], ends=m['ends'], costs=m['costs'],
                    path_start=np.cumsum(path_size) - path_size, path_size=path_size, path=now - start[0][owner[now]])
        for k, v in give.items(): setattr(self, k, torch.from_numpy(np.ascontiguousarray(v).astype(np.int64)).to(dev))
        self.count = len(L)


def sound(m, board):
    """見つけた手順の番号が、すべて範囲に収まるか。外れたものの説明を返す（無ければ空）"""
    L, nodes, steps, fills = (m[k].reshape(-1, w).astype(np.int64) for k, w in (('lessons', 5), ('nodes', 19), ('steps', 2), ('fills', 6)))
    most = np.stack([getattr(board, k).cpu().numpy() for k in ('cols', 'value_size', 'literal_size')], 1)
    own, holes, ends = (np.repeat(np.arange(len(L)), L[:, k]) for k in (1, 2, 4))
    first = np.cumsum(L[:, 2]) - L[:, 2]
    bad = []
    def check(name, wrong):
        if wrong.any(): bad.append(f'{name} {int(wrong.sum())}か所、最初は {int(np.flatnonzero(wrong)[0])}')
    sizes = (len(nodes), len(fills), len(m['picks']), len(m['ends']))
    check('長さ', L[:, 1:].sum(0) != np.array(sizes))
    if bad: return bad
    kind, i = nodes[:, 5], nodes[:, 4]
    check('節の親', (nodes[:, 1] >= np.arange(len(nodes)) - (np.cumsum(L[:, 1]) - L[:, 1])[own]) | (nodes[:, 1] < -1))
    check('節の候補', (kind > 0) & (i >= most[L[own, 0], np.maximum(kind, 1) - 1]) | (i < 0) | (kind < 0) | (kind > 3))
    top = np.array([256, 196, 4, 9, 1 << 16, 2, 16, 4, 5, 5, 2])
    check('節の欄', ((nodes[:, [3, *range(6, 16)]] < 0) | (nodes[:, [3, *range(6, 16)]] >= top)).any(1))
    check('一歩の穴', steps[:, 0] >= L[own, 2])
    f = steps[:, 0] >= 0
    f[f] = steps[f, 1] >= fills[np.minimum(first[own[f]] + steps[f, 0], len(fills) - 1), 5]
    check('一歩の候補', f)
    check('穴の節', (fills[:, 0] < 0) | (fills[:, 0] >= L[holes, 1]))
    pk, q = np.repeat(fills[:, 4], fills[:, 5]), np.repeat(L[holes, 0], fills[:, 5])
    check('穴の候補', (m['picks'] & 0xFFFF) >= most[q, pk - 1])
    check('終わり', (m['ends'] < 0) | (m['ends'] >= L[ends, 1]))
    return bad


def weigh(net, board, L, some, hide=0.0):
    """見つけた手順の、確からしさの対数と、何番目の問題のものか"""
    s = net.encode(L.q[some], hide)
    nodes, nq = ranges(L.node_start[some], L.node_size[some])
    node_base = L.node_size[some].cumsum(0) - L.node_size[some]
    rec, step, depth = L.nodes[nodes], L.steps[nodes], L.depth[nodes]
    up = torch.where(rec[:, 1] >= 0, rec[:, 1] + node_base[nq], -1)
    order = torch.argsort(depth, stable=True)
    place = torch.empty_like(order).scatter_(0, order, torch.arange(len(order), device=order.device))
    outs, at = [], 0
    for n in torch.bincount(depth).tolist():
        own = order[at:at + n]
        parent = s.start[nq[own]] if at == 0 else torch.cat(outs)[place[up[own]]]
        outs.append(net.step(s, nq[own], rec[own], parent, s.wide))
        at += n
    h = torch.cat(outs)[place]
    stop, ops = net.judge(s, nq, rec, h)
    can = board.accepts[rec[:, 6]].bool() & board.able[L.q[some]][nq][:, torch.tensor(board.holes, device=nq.device)]
    ops = ops.masked_fill(~can, -1e9).log_softmax(-1)
    # 穴
    fills, fq = ranges(L.fill_start[some], L.fill_size[some])
    fill_base = L.fill_size[some].cumsum(0) - L.fill_size[some]
    fil = L.fills[fills]
    picks, _ = ranges(L.pick_start[fills], fil[:, 5])
    score, which, cost = net.fill(s, fq, fil[:, 2], fil[:, 4], fil[:, 5], L.picks[picks], h[fil[:, 0] + node_base[fq]])
    chosen, _ = spread(score - cost * LN2, which, len(fills))
    first = fil[:, 5].cumsum(0) - fil[:, 5]
    # 親から来る一歩の確からしさ
    child = torch.nonzero(up >= 0).squeeze(1)
    p = up[child]
    edge = torch.where(rec[p, 10] > 0, F.logsigmoid(-stop[p]), 0.0) + ops[p, rec[child, 3]]
    hole = step[child, 0] >= 0
    f = torch.where(hole, step[child, 0] + fill_base[nq[child]], 0)  # 穴のない一歩は、0番を指す（点は下で0にする）
    edge = edge + torch.where(hole, chosen[(first[f] + step[child, 1]) * hole], 0.0)
    each = torch.zeros(len(nodes), device=edge.device).index_add(0, child, edge)
    ends, eq = ranges(L.end_start[some], L.end_size[some])
    path, pe = ranges(L.path_start[ends], L.path_size[ends])
    total = torch.zeros(len(ends), device=edge.device).index_add(0, pe, each[L.path[path] + node_base[eq[pe]]])
    return total + F.logsigmoid(stop[L.ends[ends] + node_base[eq]]), eq


def teach(net, best, board, L, a, at, steps, rng, order):
    """見つけた手順から学ぶ。at は通しの歩数。order は、次に学ぶ順の残り。戻り値は、損失の平均と、次の歩数"""
    net.train()
    losses = []
    dev = board.dev
    for _ in range(steps):
        if len(order) < a.batch: order += rng.permutation(L.count).tolist()
        some = order[:a.batch]
        del order[:a.batch]
        rate = min(1.0, (at + 1) / a.warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, at / a.steps))))
        for g in best.param_groups: g['lr'] = a.rate * rate
        with torch.autocast(dev, torch.bfloat16, enabled=dev == 'cuda'):
            # 正解に着く手順の、確からしさの合計を上げる
            loss = -spread(*weigh(net, board, L, torch.tensor(some, device=dev), a.hide), a.batch)[1].mean()
        best.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        best.step()
        losses.append(loss.detach())
        at += 1
    return float(torch.stack(losses).mean()), at


def first_lessons(onjel, a, n):
    """学ぶ前の網での探索。大きさや渡し方に依らないので、1度だけ計算して使い回す"""
    if a.first and os.path.exists(a.first): return dict(np.load(a.first))
    onjel.order(do='still', learning=True, slots=a.slots, ahead=a.ahead, **{'from': 0, 'to': n})
    m, _ = onjel.read()
    if a.first: np.savez(a.first, **m)
    return m


def measure(net, onjel, board, a):
    """測る問題に答えて、答えを書き出す。戻り値は正答率と、1問あたりの素子の実行回数"""
    m, answers, turns = search(net, onjel, board, a, board.learned, len(board.names), False)
    rows = [dict(id=board.names[q], pred=shown, correct=bool(c), work=int(w), ops=[board.ops[o] for o in ops])
            for q, c, w, (shown, ops) in zip(m['question'], m['correct'], m['work'], answers)]
    return float(m['correct'].mean()), float(m['work'].mean()), turns, rows


def write(path, rows):
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + '\n')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--exe', required=True)
    p.add_argument('--base')
    p.add_argument('--learn', required=True)
    p.add_argument('--hold', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--load', help='学び終えた重み。学ばずに、--hold の問題に答えて書き出す')
    p.add_argument('--first', help='学ぶ前の網での探索の結果を、置いておくファイル')
    p.add_argument('--size', choices=SIZES, default='s')
    p.add_argument('--way', choices='ab', default='a', help='a 質問の語と列の語を別々に渡す、b 組のままでも渡す')
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--rounds', type=int, default=8)
    p.add_argument('--steps', type=int, default=4000, help='学ぶ歩数の合計')
    p.add_argument('--looks', type=int, default=1, help='前半の回の、1回の中で測る回数')
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('--rate', type=float, default=5e-4)
    p.add_argument('--warm', type=int, default=100)
    p.add_argument('--drop', type=float, default=0.1)
    p.add_argument('--decay', type=float, default=0.01)
    p.add_argument('--hide', type=float, default=0.1)
    p.add_argument('--least', type=int, default=2)
    p.add_argument('--least-tag', type=int, default=1)
    p.add_argument('--slots', type=int, default=1024)
    p.add_argument('--ahead', type=int, default=96)
    p.add_argument('--threads', type=int, default=12)
    p.add_argument('--memory', type=float, default=4.2, help='GPU で使ってよい量の上限（GB）')
    p.add_argument('--stop-after', type=int, default=0, help='この数の回で切り上げる（時間を測るとき）')
    p.add_argument('--dev', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = p.parse_args()
    begun = time.time()
    torch.manual_seed(a.seed)
    if a.dev == 'cuda': torch.cuda.set_per_process_memory_fraction(a.memory * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory)
    rng = np.random.default_rng(a.seed)
    onjel = Onjel(a, a.hold)
    board = Board(*onjel.read(), a, a.dev)
    n, total = board.learned, len(board.names)
    net = Net(a, board).to(a.dev)
    size = sum(p.numel() for p in net.parameters())
    best = torch.optim.AdamW(net.parameters(), lr=a.rate, betas=(0.9, 0.98), weight_decay=a.decay, fused=a.dev == 'cuda')
    print(f'重み {size / 1e6:.2f}百万、語彙 {board.words - WORD}、手がかり {board.cues}、学ぶ {n}問、測る {total - n}問、読み込み {time.time() - begun:.0f}秒', flush=True)
    if a.load:
        net.load_state_dict(torch.load(a.load, map_location=a.dev, weights_only=True))
        begun = time.time()
        right, work, _, rows = measure(net, onjel, board, a)
        onjel.close()
        write(a.out + '.jsonl', rows)
        print(f'{len(rows)}問を書き出しました。{time.time() - begun:.0f}秒、1問あたりの素子の実行 {work:.0f}回', flush=True)
        return
    log, seen, top, at = [], [], (-1.0, 0, 0), 0
    def keep(right, r, at, rows):
        nonlocal top
        if right <= top[0]: return
        top = right, r, at
        torch.save(net.state_dict(), a.out + '.pt')
        write(a.out + '.hold.jsonl', rows)
    m = first_lessons(onjel, a, n)
    for r in range(1, a.rounds + 1):
        t0 = time.time()
        bad = sound(m, board)
        if bad: np.savez(a.out + '.bad.npz', **m); raise SystemExit('見つけた手順の番号がおかしい：' + '、'.join(bad))
        L = Lessons(m, a.dev)
        try:
            # 前半の回は、途中でも測る（早くに最も良くなる網を、見落とさないように）
            looks, order, loss, begin, steps = a.looks if r <= a.rounds // 2 else 1, [], 0.0, a.steps * (r - 1) // a.rounds, a.steps * r // a.rounds - a.steps * (r - 1) // a.rounds
            for k in range(1, looks + 1):
                part = begin + steps * k // looks - at
                x, at = teach(net, best, board, L, a, at, part, rng, order)
                loss += x * part / steps
                if k < looks:
                    right, *_, rows = measure(net, onjel, board, a)
                    seen.append((at, right))
                    keep(right, r, at, rows)
        except RuntimeError: np.savez(a.out + '.bad.npz', **m); raise
        found = L.count / n
        del L  # 探す前に、学ぶときだけ要るものを捨てる
        best.zero_grad(set_to_none=True)
        if a.dev == 'cuda': torch.cuda.empty_cache()
        t1 = time.time()
        right, work, turns, rows = measure(net, onjel, board, a)
        t2 = time.time()
        line = dict(round=r, step=at, loss=loss, found=found, hold=right, work=work, learn_work=float(m['work'].mean()), learn_s=t1 - t0, hold_s=t2 - t1, hold_turns=turns)
        seen.append((at, right))
        keep(right, r, at, rows)
        if r < a.rounds and r != a.stop_after:
            m, _, turns = search(net, onjel, board, a, 0, n, True)
            line.update(search_s=time.time() - t2, search_turns=turns)
        log.append(line)
        print(' '.join(f'{k}={v:.3f}' if isinstance(v, float) else f'{k}={v}' for k, v in line.items()), flush=True)
        if r == a.stop_after: break
    onjel.close()
    memory = torch.cuda.max_memory_allocated() / 2 ** 30 if a.dev == 'cuda' else 0.0
    out = dict(vars(a), weights=size, best=top[0], best_round=top[1], best_step=top[2], seen=seen, seconds=time.time() - begun, memory_gb=memory, log=log)
    with open(a.out + '.summary.json', 'w', encoding='utf-8') as f: json.dump(out, f, ensure_ascii=False)
    print(f'最も良い {100 * top[0]:.1f}%（{top[1]}回目） {out["seconds"]:.0f}秒 {memory:.1f}GB', flush=True)


if __name__ == '__main__': main()
