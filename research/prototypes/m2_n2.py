"""M2 の相手 N2（道具付き）：onjel と同じ探索が、経験なしの順で並べた手順の候補から1つを選ぶ網を、一から学ぶ（research/20.2、20.11）。

外から学習済みの重み・単語の埋め込み・語彙は使わない。質問と候補の手順の文字（onjel の show の形）を UTF-8 のバイトのまま読み、
候補ごとに点を付ける。点には、候補の費用（経験なしの順のビット数）を引いたものを足す。点を付ける部分は0から始めるので、
学ぶ前の N2 は、経験なしの順の確からしさ（2^-費用）そのものになる。答えは、onjel と同じく、同じ答えになる候補の確からしさを足して、
最も高い答えを選ぶ。正解に着く候補が1つもない問題は、学ぶことに使えない（届く割合として数える）。

  python -I -X utf8 m2_n2.py DATA_DIR CANDS TRAIN TEST --out OUT --hold HOLD [--size s|m|l] [--n N] [--seed S] [--k K] ...
    CANDS       : 候補の JSONL（形は research/20.11）。TRAIN・TEST・HOLD の問題をすべて含むこと
    TRAIN, TEST : 質問の一覧（m2_n1.py と同じ形）。TEST は、学ぶことにも、いつ止めるかを決めることにも使わない
    --hold      : 止める時点を選ぶ問題（M2 では、試験の候補に入らない1,005問、research/20.10）
  出力: OUT.jsonl（1問ごと）、OUT.summary.json
"""
import argparse, collections, json, math, os, random, sys, time
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wtq_lm import official, targets  # noqa: E402
from m2_n1 import index, read, rate, SIZES, PAD, BOS, EOS, SEP, VOCAB  # noqa: E402

LN2 = math.log(2)


def load(path, items, k):
    want = {q['id'] for q in items}
    got = {}
    for line in open(path, encoding='utf-8'):
        if line.strip():
            r = json.loads(line)
            if r['id'] in want:
                got[r['id']] = r['candidates'][:k]
    missing = want - got.keys()
    if missing:
        raise SystemExit(f'{path}: 候補の行が無い問題が {len(missing)} 個（例 {sorted(missing)[:3]}）')
    return got


def prepare(items, cands, E, qcap, ccap):
    for q in items:
        cs = cands[q['id']]
        q['qb'] = q['question'].encode('utf-8')[:qcap]
        q['cb'] = [c['text'].encode('utf-8')[:ccap] for c in cs]
        q['cost'] = [float(c['cost']) for c in cs]
        q['ans'] = [tuple(c['answer']) for c in cs]
        q['texts'] = [c['text'] for c in cs]
        memo = {}
        for a in q['ans']:
            if a not in memo:
                memo[a] = int(bool(a) and E.check_denotation(q['gold'], E.to_value_list(list(a))))
        q['ok'] = [memo[a] for a in q['ans']]


def seq(q, j):
    return [BOS, *q['qb'], SEP, *q['cb'][j], EOS]


def build(size, drop):
    import torch
    from torch import nn
    d, h, ne, nd = SIZES[size]
    layers = ne + nd  # 読む側だけの網なので、N1 の読む側と書く側の層を足した数にして、大きさをそろえる

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.d = d
            self.emb = nn.Embedding(VOCAB, d, padding_idx=PAD)
            nn.init.normal_(self.emb.weight, std=d ** -0.5)
            layer = nn.TransformerEncoderLayer(d, h, 4 * d, drop, batch_first=True, norm_first=True)
            self.encoder = nn.TransformerEncoder(layer, layers, norm=nn.LayerNorm(d), enable_nested_tensor=False)
            self.head = nn.Linear(d, 1)
            nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)
            # 費用の重み。1 なら経験なしの順の確からしさそのもの
            self.alpha = nn.Parameter(torch.tensor(1.0))

        def pos(self, n, dev):
            p = torch.arange(n, device=dev, dtype=torch.float32)[:, None]
            k = torch.exp(torch.arange(0, self.d, 2, device=dev, dtype=torch.float32) * (-math.log(10000.0) / self.d))
            e = torch.zeros(n, self.d, device=dev)
            e[:, 0::2], e[:, 1::2] = torch.sin(p * k), torch.cos(p * k)
            return e

        def forward(self, x, cost):
            hdn = self.encoder(self.emb(x) * math.sqrt(self.d) + self.pos(x.shape[1], x.device), src_key_padding_mask=x == PAD)
            return self.head(hdn[:, 0]).squeeze(-1).float() - self.alpha * cost * LN2

    return Net()


def tensor(rows, dev):
    import numpy as np
    import torch
    a = np.full((len(rows), max(len(r) for r in rows)), PAD, dtype=np.int64)
    for i, r in enumerate(rows):
        a[i, :len(r)] = r
    return torch.from_numpy(a).to(dev)


def scores(net, items, dev, budget):
    """すべての候補に点を付ける。net が None なら、経験なしの順の確からしさ（-費用・ln2）。"""
    out = [[-c * LN2 for c in q['cost']] for q in items]
    if net is None:
        return out
    import torch
    pairs = sorted(((i, j) for i, q in enumerate(items) for j in range(len(q['cb']))),
                   key=lambda p: len(items[p[0]]['qb']) + len(items[p[0]]['cb'][p[1]]))
    net.eval()
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        cur, longest = [], 0
        for p in pairs + [None]:
            n = 0 if p is None else len(items[p[0]]['qb']) + len(items[p[0]]['cb'][p[1]]) + 3
            if cur and (p is None or max(longest, n) * (len(cur) + 1) > budget):
                x = tensor([seq(items[i], j) for i, j in cur], dev)
                c = torch.tensor([items[i]['cost'][j] for i, j in cur], device=dev)
                for (i, j), s in zip(cur, net(x, c).tolist()):
                    out[i][j] = s
                cur, longest = [], 0
            if p is not None:
                cur.append(p); longest = max(longest, n)
    net.train()
    return out


def choose(q, s):
    """同じ答えになる候補の確からしさを足し、最も高い答えの、最初の候補の番号を返す（onjel の Trace::shown と同じ考え）。"""
    if not s:
        return None
    m = max(s)
    mass, first = collections.defaultdict(float), {}
    for j, (a, x) in enumerate(zip(q['ans'], s)):
        mass[a] += math.exp(x - m)
        first.setdefault(a, j)
    return first[max(mass, key=lambda a: (mass[a], -first[a]))]


def judge(items, all_scores):
    picks = [choose(q, s) for q, s in zip(items, all_scores)]
    tops = [max(range(len(s)), key=s.__getitem__) if s else None for s in all_scores]
    hit = lambda q, j: int(j is not None and q['ok'][j])
    return picks, [hit(q, j) for q, j in zip(items, picks)], [hit(q, j) for q, j in zip(items, tops)]


def listwise(items, all_scores):
    """正解に着く候補のある問題で、正解の候補に集まる確からしさの、負の対数の平均。"""
    tot = n = 0
    for q, s in zip(items, all_scores):
        if any(q['ok']):
            m = max(s)
            lse = m + math.log(sum(math.exp(x - m) for x in s))
            pm = max(x for x, o in zip(s, q['ok']) if o)
            lp = pm + math.log(sum(math.exp(x - pm) for x, o in zip(s, q['ok']) if o))
            tot += lse - lp; n += 1
    return tot / max(n, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('data'); ap.add_argument('cands'); ap.add_argument('train'); ap.add_argument('test')
    ap.add_argument('--out', required=True)
    ap.add_argument('--hold', required=True, help='止める時点を選ぶ問題の一覧')
    ap.add_argument('--size', choices=sorted(SIZES), default='s')
    ap.add_argument('--n', type=int, default=0, help='TRAIN を種 S で並べ替えた先頭の N 問だけ学ぶ（0 なら全部）')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--k', type=int, default=256, help='経験なしの順の上位 K 個の候補だけを使う')
    ap.add_argument('--qcap', type=int, default=192, help='質問の上限（バイト）')
    ap.add_argument('--ccap', type=int, default=192, help='候補の手順の文字の上限（バイト）')
    ap.add_argument('--qbatch', type=int, default=16, help='1歩で見る問題の数')
    ap.add_argument('--sample', type=int, default=32, help='1問から1歩で見る候補の数（正解の候補を含む）')
    ap.add_argument('--maxpos', type=int, default=8, help='そのうち正解に着く候補の上限')
    ap.add_argument('--micro', type=int, default=16, help='1歩の問題を、この数ずつに分けて勾配をためる（GPU のメモリを抑える。結果は変わらない）')
    ap.add_argument('--steps', type=int, default=4000)
    ap.add_argument('--every', type=int, default=250)
    ap.add_argument('--patience', type=int, default=6)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--drop', type=float, default=0.1)
    ap.add_argument('--budget', type=int, default=65536, help='点を付けるときの1つの束の入力の合計（バイト）')
    a = ap.parse_args()

    import torch
    dev = torch.device('cuda')
    random.seed(a.seed); torch.manual_seed(a.seed)
    t_start, c_start = time.time(), time.process_time()
    E = official(a.data)
    gold = targets(a.data, E)
    idx = index(a.data)
    train = read(a.train, idx, E, gold)
    if a.n:
        if a.n > len(train):
            raise SystemExit(f'--n {a.n} は TRAIN の {len(train)} 問より多い')
        random.Random(a.seed).shuffle(train)
        train = train[:a.n]
    test, valid = read(a.test, idx, E, gold), read(a.hold, idx, E, gold)
    tt, vt, st = ({q['context'] for q in x} for x in (train, test, valid))
    if vt & (tt | st):
        raise SystemExit('--hold の表が、学ぶ問題か TEST の表と重なる')
    if tt & st:
        print(f'注意：学ぶ問題と TEST で {len(tt & st)} 枚の表が重なる', file=sys.stderr)
    cands = load(a.cands, train + test + valid, a.k)
    for x in (train, test, valid):
        prepare(x, cands, E, a.qcap, a.ccap)
    learn = [q for q in train if any(q['ok'])]
    print(f'学ぶ {len(train)}問（正解に着く候補のあるもの {len(learn)}問）、取り置き {len(valid)}問、TEST {len(test)}問', file=sys.stderr)

    net = build(a.size, a.drop).to(dev)
    params = sum(p.numel() for p in net.parameters())
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.01)
    warm = min(200, a.steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, a.steps - warm))))
    rng = random.Random(a.seed + 2)
    torch.cuda.reset_peak_memory_stats()
    t_train = time.time(); c_train = time.process_time()
    best, best_step, best_state, curve, bad, step, order = (-1.0, 0.0), 0, None, [], 0, 0, []
    losses = []
    while step < a.steps and learn:
        if len(order) < a.qbatch:
            more = list(range(len(learn))); rng.shuffle(more); order += more
        batch, order = order[:a.qbatch], order[a.qbatch:]
        opt.zero_grad(set_to_none=True)
        total = 0.0
        for part in range(0, len(batch), a.micro):
            rows, costs, where, pos = [], [], [], []
            for b, i in enumerate(batch[part:part + a.micro]):
                q = learn[i]
                ps = [j for j, o in enumerate(q['ok']) if o]
                ns = [j for j, o in enumerate(q['ok']) if not o]
                ps = rng.sample(ps, min(len(ps), a.maxpos))
                ns = rng.sample(ns, min(len(ns), a.sample - len(ps)))
                for j in ps + ns:
                    rows.append(seq(q, j)); costs.append(q['cost'][j]); where.append(b); pos.append(q['ok'][j])
            nq = len(batch[part:part + a.micro])
            x = tensor(rows, dev)
            c = torch.tensor(costs, device=dev)
            w = torch.tensor(where, device=dev)
            p = torch.tensor(pos, device=dev, dtype=torch.bool)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                sc = net(x, c)
            full = torch.full((nq, len(rows)), float('-inf'), device=dev)
            full[w, torch.arange(len(rows), device=dev)] = sc
            good = torch.where(p[None, :] & (w[None, :] == torch.arange(nq, device=dev)[:, None]), full,
                               torch.full_like(full, float('-inf')))
            loss = (torch.logsumexp(full, 1) - torch.logsumexp(good, 1)).sum() / len(batch)
            loss.backward()
            total += loss.item()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(); sched.step(); step += 1
        losses.append(total)
        if step % a.every == 0 or step == a.steps:
            vs = scores(net, valid, dev, a.budget)
            acc = rate(judge(valid, vs)[1], valid)[0]
            vloss = listwise(valid, vs)
            curve.append({'step': step, 'loss': round(sum(losses) / len(losses), 4), 'valid_loss': round(vloss, 4),
                          'valid': acc, 'alpha': round(net.alpha.item(), 3)})
            losses = []
            print(f'{step}歩 損失 {curve[-1]["loss"]} 取り置き {acc}%（損失 {vloss:.4f}） 費用の重み {curve[-1]["alpha"]}', file=sys.stderr)
            if (acc, -vloss) > best:
                best, best_step, bad = (acc, -vloss), step, 0
                best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= a.patience:
                    break
    train_s, train_c = time.time() - t_train, time.process_time() - c_train
    if best_state is not None:
        net.load_state_dict(best_state)

    t_ans = time.time()
    ts = scores(net if learn else None, test, dev, a.budget)
    ans_ms = (time.time() - t_ans) * 1000 / max(len(test), 1)
    picks, hits, tops = judge(test, ts)
    base_picks, base_hits, base_tops = judge(test, scores(None, test, dev, a.budget))
    reach = [int(any(q['ok'])) for q in test]
    with open(a.out + '.jsonl', 'w', encoding='utf-8', newline='\n') as f:
        for q, j, h, bj in zip(test, picks, hits, base_picks):
            f.write(json.dumps({'id': q['id'], 'n_cands': len(q['cb']), 'reach': int(any(q['ok'])), 'correct': h,
                                'pick': None if j is None else q['texts'][j], 'answer': None if j is None else list(q['ans'][j]),
                                'base_pick': None if bj is None else q['texts'][bj]}, ensure_ascii=False) + '\n')
    acc, hw = rate(hits, test)
    summary = {
        'model': 'N2', 'size': a.size, 'params': params, 'cands': a.cands, 'train': a.train, 'test': a.test, 'hold': a.hold,
        'n_train': len(train), 'n_learn': len(learn), 'n_valid': len(valid), 'n_test': len(test), 'seed': a.seed, 'k': a.k,
        'accuracy': acc, 'half_width_95': hw, 'accuracy_top1': rate(tops, test)[0],
        'base_accuracy': rate(base_hits, test)[0], 'base_top1': rate(base_tops, test)[0],
        'reach': rate(reach, test)[0], 'mean_cands': round(sum(len(q['cb']) for q in test) / max(len(test), 1), 1),
        'best_step': best_step, 'best_valid': best[0], 'steps_done': step, 'curve': curve,
        'alpha': round(net.alpha.item(), 3),
        'train_seconds': round(train_s, 1), 'train_cpu_seconds': round(train_c, 1), 'answer_ms_per_question': round(ans_ms, 2),
        'total_seconds': round(time.time() - t_start, 1), 'total_cpu_seconds': round(time.process_time() - c_start, 1),
        'peak_gpu_mb': round(torch.cuda.max_memory_allocated() / 2 ** 20), 'gpu': torch.cuda.get_device_name(0),
        'torch': torch.__version__,
        'config': {k: getattr(a, k) for k in ('qcap', 'ccap', 'qbatch', 'sample', 'maxpos', 'micro', 'steps', 'every', 'patience', 'lr', 'drop', 'budget')}}
    json.dump(summary, open(a.out + '.summary.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(f'正答率 {acc}% ±{hw}（経験なしの順 {summary["base_accuracy"]}%、届く割合 {summary["reach"]}%）', file=sys.stderr)


if __name__ == '__main__':
    main()
