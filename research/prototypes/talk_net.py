"""雑談の段1（research/21 の 21.9）の比べる相手：同じ対話だけで、一から学習する小さな網。

    python -X utf8 research/prototypes/talk_net.py 学ぶ対話.jsonl 対話の数 問題.jsonl 手がかりの接頭辞 結果.jsonl [設定]

    --tools  onjel と同じ手がかり（一致・記憶・話題・長さの236個の数）も渡す。省くと、文字だけを見る

網は、発言を文字の列として読み、3つを足して候補に点を付ける。外から学習済みの重みや語彙は持ち込まない。
    1. 会話のまとめ（発言ごとに畳み込みで読み、GRU でつなぐ）と、候補のまとめの内積
    2. 候補の文字と、直前の6発言の文字の、近さの分布（どのくらい似た文字の並びがあるか）
    3. 手がかりの数（--tools のとき）
学ぶ場面と混ぜる返事は、onjel experiment talk-clues が書き出したもの。混ぜる返事は、同じ組の別の場面の返事でも補う。
止める時点は、問題の正答率が最も高いところにする（開発用で選び、試験ではその回数だけ学ぶ：--epochs と --last）。
"""
import argparse, collections, itertools, json, math, random, time, unicodedata
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

LONG, BACK, WIDE = 48, 6, 236  # 発言の文字数の上限、見る発言の数、手がかりの数
KERNELS = (1.0, .9, .7, .5, .2)


class Net(nn.Module):
    def __init__(self, chars, dim, layers, drop, tools, blind):
        super().__init__()
        self.tools, self.blind = tools, blind
        self.chars = nn.Embedding(chars, dim, padding_idx=0)
        self.place = nn.Parameter(torch.randn(LONG, dim) * .02)
        self.norms = nn.ModuleList(nn.LayerNorm(dim) for _ in range(layers))
        self.convs = nn.ModuleList(nn.Conv1d(dim, 2 * dim, 3, padding=1) for _ in range(layers))
        self.drop = nn.Dropout(drop)
        self.back = nn.Parameter(torch.randn(BACK, dim) * .02)
        self.chain = nn.GRU(2 * dim, dim, batch_first=True)
        self.ask, self.reply = nn.Linear(dim, dim), nn.Linear(2 * dim, dim)
        self.near = nn.Linear(dim, 64)
        many = BACK * len(KERNELS) + (WIDE if tools else 0)
        self.even = nn.BatchNorm1d(many, affine=False)
        self.judge = nn.Sequential(nn.Dropout(drop), nn.Linear(many, 128), nn.GELU(), nn.Dropout(drop), nn.Linear(128, 1))
        self.straight = nn.Linear(many, 1)

    def read(self, ids):
        """発言 [n, 文字] → 文字ごとの向き、発言のまとめ"""
        on = (ids > 0).unsqueeze(-1)
        x = self.drop(self.chars(ids) + self.place)
        for norm, conv in zip(self.norms, self.convs):
            x = x + self.drop(F.glu(conv((norm(x) * on).transpose(1, 2)).transpose(1, 2), -1))
        mean = (x * on).sum(1) / on.sum(1).clamp(min=1)
        return x, torch.cat([mean, x.masked_fill(~on, -1e4).amax(1).clamp(min=-50)], -1)

    def forward(self, said, context, choices, clues):
        """said は発言 [n, 文字]。context [b, 6] と choices [b, 候補] は、その行の番号"""
        b, c = choices.shape
        x, u = self.read(said)
        near = F.normalize(self.near(x), dim=-1)
        h = self.chain(u[context])[1][-1]
        ask, reply = self.ask(h), self.reply(u)[choices]
        s = torch.einsum('bd,bcd->bc', ask, reply) / math.sqrt(ask.shape[-1])
        sim = torch.einsum('bkid,bcjd->bckji', near[context], near[choices])
        sim = sim.masked_fill((said == 0)[context][:, None, :, None, :], -1.).amax(-1).float()
        on = (said > 0)[choices][:, :, None, :, None]
        mu = sim.new_tensor(KERNELS)
        f = (torch.exp(-(sim.unsqueeze(-1) - mu) ** 2 / .02) * on).sum(3) / on.sum(3).clamp(min=1)
        f = f.flatten(2)
        if self.tools:
            f = torch.cat([f * (not self.blind), clues], -1)
        f = self.even(f.flatten(0, 1)).clamp(-6, 6)
        s = s * (not self.blind) + (self.judge(f) + self.straight(f)).view(b, c)
        return s, ask @ reply[:, 0].T / math.sqrt(ask.shape[-1])


def main():
    a = argparse.ArgumentParser()
    for name in ('learn', 'talks', 'ask', 'clues', 'out'): a.add_argument(name)
    a.add_argument('--tools', action='store_true')
    a.add_argument('--blind', action='store_true', help='文字を読まず、手がかりの数だけを見る')
    a.add_argument('--last', action='store_true', help='最も良い時点ではなく、最後の回の網を使う（試験用）')
    for name, value in (('dim', 128), ('layers', 2), ('epochs', 12), ('batch', 1), ('split', 4), ('seed', 1), ('drop', .2), ('rate', 1e-3), ('decay', .01), ('others', 9), ('later', 9), ('pool', 9)):
        a.add_argument(f'--{name}', type=type(value), default=value)
    a = a.parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    torch.cuda.set_per_process_memory_fraction(.3)  # 超えたら、遅くなる代わりにエラーで止める
    start = time.time()
    plain = lambda s: unicodedata.normalize('NFKC', s.strip()).lower()
    with open(a.learn, encoding='utf-8') as f: talks = [[plain(u) for u in json.loads(x)['text']] for x in itertools.islice(f, int(a.talks))]
    with open(a.ask, encoding='utf-8') as f: questions = [json.loads(x) for x in f]
    count = collections.Counter(c for t in talks for u in t for c in u)
    ids = {c: i + 2 for i, c in enumerate(sorted(c for c, n in count.items() if n > 1))}  # 0は空き、1は知らない文字

    def spell(texts):
        out = np.zeros((len(texts), LONG), np.int64)
        for i, t in enumerate(texts):
            r = [ids.get(c, 1) for c in t[:LONG]] or [1]
            out[i, :len(r)] = r
        return torch.from_numpy(out)

    said = spell([u for t in talks for u in t]).cuda()
    said = torch.cat([said, torch.zeros(1, LONG, dtype=torch.long, device='cuda')])  # 最後の行は「なし」
    home = np.concatenate([np.full(len(t), i) for i, t in enumerate(talks)])
    begin = np.concatenate([[0], np.cumsum([len(t) for t in talks])])
    many = 1 + a.pool + a.later  # pool は、書き出した「別の対話の返事」の数。毎回その中から others 個を混ぜる
    spots = np.fromfile(a.clues + '.learn.i32', '<i4').reshape(-1, many)
    n = len(spots)
    if a.tools:
        clues = torch.from_numpy(np.memmap(a.clues + '.learn.f32', '<f4', 'r').reshape(n, many, WIDE).astype(np.float16)).pin_memory()
    at = spots[:, 0]
    context = at[:, None] - np.arange(BACK, 0, -1)
    context = torch.from_numpy(np.where(context >= begin[home[at]][:, None], context, len(said) - 1)).long()
    spots = torch.from_numpy(spots).long()
    asked = spell([u for q in questions for u in [''] * max(0, BACK - len(q['context'])) + [plain(u) for u in q['context'][-BACK:] + q['choices']]]).view(-1, BACK + 10, LONG)
    for i, q in enumerate(questions): asked[i, :max(0, BACK - len(q['context']))] = 0
    ask_clues = torch.from_numpy(np.fromfile(a.clues + '.ask.f32', '<f4').reshape(-1, 10, WIDE)) if a.tools else None
    answer = np.array([q['answer'] for q in questions])
    kinds = np.array([q['kind'] for q in questions])

    net = Net(len(ids) + 2, a.dim, a.layers, a.drop, a.tools, a.blind).cuda()
    size = sum(p.numel() for p in net.parameters())
    opt = torch.optim.AdamW(net.parameters(), a.rate, weight_decay=a.decay)
    # 混ぜた返事は、続く16対話の中から選んである（trial.rs の TOGETHER）。組ごとに読めば、発言を1回ずつ読むだけで済む
    groups = [torch.from_numpy(g) for g in np.split(np.arange(n), np.flatnonzero(np.diff(home[at] // 16)) + 1)]
    steps = a.epochs * -(-len(groups) // a.batch) * a.split
    plan = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1, (i + 1) / 200) * (.05 + .95 * .5 * (1 + math.cos(math.pi * min(1, i / steps)))))
    scaler = torch.amp.GradScaler()
    print(f'学ぶ場面 {n}、文字 {len(ids)}種、重み {size:,}、準備 {time.time() - start:.0f}秒', flush=True)

    @torch.no_grad()
    def answers():
        net.eval()
        out = []
        for i in range(0, len(questions), 128):
            some = asked[i:i + 128].cuda()
            rows = torch.arange(some[:, :, 0].numel(), device='cuda').view(len(some), -1)
            with torch.autocast('cuda'):
                x = None if ask_clues is None else ask_clues[i:i + 128].cuda()
                out.append(net(some.flatten(0, 1), rows[:, :BACK], rows[:, BACK:], x)[0].float().cpu())
        net.train()
        return torch.cat(out).numpy()

    best, kept = -1, None
    for epoch in range(a.epochs):
        order, total = torch.randperm(len(groups)).tolist(), []
        for i in range(0, len(groups), a.batch):
            own = [groups[g] for g in order[i:i + a.batch]]
            every = torch.cat(own)
            for some in every[torch.randperm(len(every))].chunk(a.split):
                seat = torch.cat([torch.zeros(1, dtype=torch.long), 1 + torch.randperm(a.pool)[:a.others], torch.arange(1 + a.pool, many)])
                pick = spots[some][:, seat].cuda(non_blocking=True)
                none = pick < 0
                # この組で使う発言だけを集め、番号を付け直す
                need = torch.cat([torch.arange(begin[home[at[g[0]]]], begin[home[at[g[-1]]] + 1]) for g in own]).cuda()
                row = torch.full((len(said),), len(need), device='cuda')
                row[need] = torch.arange(len(need), device='cuda')
                words = said[torch.cat([need, need.new_tensor([len(said) - 1])])]
                with torch.autocast('cuda'):
                    x = clues[some][:, seat].cuda(non_blocking=True).float() if a.tools else None
                    s, whole = net(words, row[context[some].cuda(non_blocking=True)], row[torch.where(none, len(said) - 1, pick)], x)
                s = s.float().masked_fill(none, -1e4)
                far = torch.logsumexp(s[:, :1 + a.others], 1) - s[:, 0]
                near = torch.logsumexp(torch.cat([s[:, :1], s[:, 1 + a.others:]], 1), 1) - s[:, 0]
                loss = far.mean() + near.mean() + .5 * F.cross_entropy(whole.float(), torch.arange(len(some), device='cuda'))
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(net.parameters(), 1.)
                scaler.step(opt); scaler.update(); plan.step()
                total.append(loss.detach())
        s = answers()
        right = s.argmax(1) == answer
        o, m = (100 * right[kinds == k].mean() for k in ('other', 'same'))
        print(f'{epoch + 1}回目\t外れ {torch.stack(total).mean():.3f}\t別の対話 {o:.1f}%\t同じ対話 {m:.1f}%\t平均 {(o + m) / 2:.1f}%\t{time.time() - start:.0f}秒', flush=True)
        if a.last or (o + m) / 2 > best: best, kept, when = (o + m) / 2, s, epoch + 1
    print(f'使う網 {when}回目\t平均 {best:.1f}%\t最大 {torch.cuda.max_memory_allocated() / 2**20:.0f}MB\t{time.time() - start:.0f}秒\t{"手がかりだけ" if a.blind else "道具付き" if a.tools else "文字だけ"}\t{a.talks}対話\tdim={a.dim} layers={a.layers} drop={a.drop} rate={a.rate} seed={a.seed}')
    with open(a.out, 'w', encoding='utf-8', newline='\n') as f:
        for q, r in zip(questions, kept): f.write(json.dumps({'id': q['id'], 'kind': q['kind'], 'answer': q['answer'], 'pick': int(r.argmax()), 'scores': [round(float(x), 4) for x in r]}) + '\n')


if __name__ == '__main__':
    main()
