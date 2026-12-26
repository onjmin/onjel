"""M2 の相手 N1（単体）：質問と表を1つの文字列にして、答えの文字列を直接書く網を一から学ぶ（research/20.2）。

外から学習済みの重み・単語の埋め込み・語彙は使わない。文字は UTF-8 のバイト（256通り）のまま読み、書く。
表は見出しと行を「 | 」でつなぎ、質問の後ろに置いて、--cap バイトで切る（質問は切らない）。
採点は配布の公式の採点（wtq_lm.official）。CoreNLP の注釈は入力に使わず、採点の正解の値だけを読む。

  python -I -X utf8 m2_n1.py DATA_DIR TRAIN TEST --out OUT [--size s|m|l] [--n N] [--seed S] ...
    TRAIN, TEST : 質問の一覧。配布の TSV（data/random-split-1-train.tsv など）、1行1つの番号のテキスト、
                  または wtq_versions.py の JSONL（id, question, table, answer, canon, context）
    --n         : TRAIN を種 S で並べ替えた先頭の N 問だけ学ぶ（0 なら全部）
  学ぶ問題の中から表ごと --valid の割合を取り置き、その正答率が最もよい時点の重みで TEST に答える。
    --hold      : 取り置きを学ぶ問題から切り出さず、この一覧を使う（試運転用、research/20.10）
  TEST は、学ぶことにも、いつ止めるかを決めることにも使わない。
  出力: OUT.jsonl（1問ごと）、OUT.tsv（公式の採点に渡せる形）、OUT.summary.json
"""
import argparse, collections, json, math, os, random, sys, time
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wtq_lm import official, targets, table, esc, un  # noqa: E402

PAD, BOS, EOS, SEP = 256, 257, 258, 259
VOCAB = 260
SIZES = {  # 幅、頭の数、読む側の層、書く側の層
    's': (128, 4, 3, 2),
    'm': (256, 4, 4, 3),
    'l': (384, 6, 6, 4),
}


def index(d):
    """番号 → (質問, 表のパス, 表の名前, 答えの文字列のリスト)。配布の tagged から読む。"""
    out = {}
    tagged = os.path.join(d, 'tagged', 'data')
    for f in sorted(os.listdir(tagged)):
        L = open(os.path.join(tagged, f), encoding='utf-8').read().split('\n')
        h = L[0].split('\t')
        for l in L[1:]:
            if l:
                r = dict(zip(h, l.split('\t')))
                out[r['id']] = (un(r['utterance']), os.path.join(d, r['context'].replace('.csv', '.tsv')),
                                r['context'], [un(x) for x in r['targetValue'].split('|')])
    return out


def read(path, idx, E, gold):
    """質問の一覧 → [{id, question, table, context, answer, gold}]"""
    if path.endswith('.jsonl'):
        out = []
        for l in open(path, encoding='utf-8'):
            if l.strip():
                q = json.loads(l)
                out.append(dict(id=q['id'], question=q['question'], table=q['table'], context=q.get('context', q['table']),
                                answer=q['answer'], gold=E.to_value_list(q['answer'], q.get('canon') or q['answer'])))
        return out
    L = [l.split('\t')[0].strip() for l in open(path, encoding='utf-8').read().split('\n')]
    ids = [i for i in (L[1:] if L and L[0] == 'id' else L) if i]
    missing = [i for i in ids if i not in idx]
    if missing:
        raise SystemExit(f'{path}: 配布の tagged に無い番号が {len(missing)} 個（例 {missing[:3]}）')
    return [dict(id=i, question=idx[i][0], table=idx[i][1], context=idx[i][2], answer=idx[i][3], gold=gold[i]) for i in ids]


def source(q, cap):
    head, body = table(q['table'])
    text = q['question'] + '\n' + ' | '.join(head) + '\n' + '\n'.join(' | '.join(r) for r in body)
    b = text.encode('utf-8')[:cap]
    return list(b), b.decode('utf-8', errors='ignore')


def target(values, cap):
    out = [BOS]
    for i, v in enumerate(values):
        if i:
            out.append(SEP)
        out += list(v.encode('utf-8'))
    return out[:cap - 1] + [EOS]


def spell(ids):
    """書いた番号の列 → 答えの文字列のリスト"""
    parts, cur = [], []
    for t in ids:
        if t == EOS:
            break
        if t == SEP:
            parts.append(cur); cur = []
        elif t < 256:
            cur.append(t)
    parts.append(cur)
    return [s for s in (bytes(p).decode('utf-8', errors='replace').strip() for p in parts) if s]


def batches(items, budget, rng=None):
    """長さの近いものをまとめ、1つの束の入力が budget バイト程度になるようにする。"""
    order = sorted(range(len(items)), key=lambda i: len(items[i]['src']))
    out, cur, longest = [], [], 0
    for i in order:
        n = len(items[i]['src'])
        if cur and max(longest, n) * (len(cur) + 1) > budget:
            out.append(cur); cur, longest = [], 0
        cur.append(i); longest = max(longest, n)
    if cur:
        out.append(cur)
    if rng:
        rng.shuffle(out)
    return out


def build(size, drop):
    import torch
    from torch import nn
    d, h, ne, nd = SIZES[size]

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.d = d
            self.emb = nn.Embedding(VOCAB, d, padding_idx=PAD)
            enc = nn.TransformerEncoderLayer(d, h, 4 * d, drop, batch_first=True, norm_first=True)
            dec = nn.TransformerDecoderLayer(d, h, 4 * d, drop, batch_first=True, norm_first=True)
            self.encoder = nn.TransformerEncoder(enc, ne, norm=nn.LayerNorm(d), enable_nested_tensor=False)
            self.decoder = nn.TransformerDecoder(dec, nd, norm=nn.LayerNorm(d))
            self.out = nn.Linear(d, VOCAB, bias=False)
            self.out.weight = self.emb.weight
            # 読むときに √d 倍するので、埋め込みは 1/√d の幅で始める（書く側の出力の大きさもそろう）
            nn.init.normal_(self.emb.weight, std=d ** -0.5)

        def pos(self, n, dev):
            """位置の印は学ばない（正弦波）。外の知識を持ち込まないため、学ぶ量も増やさない。"""
            p = torch.arange(n, device=dev, dtype=torch.float32)[:, None]
            k = torch.exp(torch.arange(0, self.d, 2, device=dev, dtype=torch.float32) * (-math.log(10000.0) / self.d))
            e = torch.zeros(n, self.d, device=dev)
            e[:, 0::2], e[:, 1::2] = torch.sin(p * k), torch.cos(p * k)
            return e

        def encode(self, src, smask):
            x = self.emb(src) * math.sqrt(self.d) + self.pos(src.shape[1], src.device)
            return self.encoder(x, src_key_padding_mask=smask)

        def decode(self, tgt, mem, smask):
            n = tgt.shape[1]
            y = self.emb(tgt) * math.sqrt(self.d) + self.pos(n, tgt.device)
            causal = torch.ones(n, n, dtype=torch.bool, device=tgt.device).triu(1)
            h = self.decoder(y, mem, tgt_mask=causal, tgt_is_causal=True, tgt_key_padding_mask=tgt == PAD,
                             memory_key_padding_mask=smask)
            return self.out(h)

    return Net()


def pad(rows, dev):
    import torch
    n = max(len(r) for r in rows)
    return torch.tensor([r + [PAD] * (n - len(r)) for r in rows], device=dev)


def answer(net, items, dev, budget, tcap):
    """正解を見ずに、1つずつ答えを書く（貪欲に1字ずつ）。"""
    import torch
    net.eval()
    out = [None] * len(items)
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        for b in batches(items, budget):
            src = pad([items[i]['src'] for i in b], dev)
            smask = src == PAD
            mem = net.encode(src, smask)
            ys = torch.full((len(b), 1), BOS, device=dev)
            done = torch.zeros(len(b), dtype=torch.bool, device=dev)
            for _ in range(tcap - 1):
                nxt = net.decode(ys, mem, smask)[:, -1].float().argmax(-1)
                nxt = torch.where(done, torch.full_like(nxt, EOS), nxt)
                ys = torch.cat([ys, nxt[:, None]], 1)
                done |= nxt == EOS
                if done.all():
                    break
            for j, i in enumerate(b):
                out[i] = spell(ys[j, 1:].tolist())
    net.train()
    return out


def loss_of(net, items, dev, budget, lossf):
    """正解を見せて1字ずつ当てさせたときの、平均の損失（取り置きで、止める時点を選ぶ補助に使う）。"""
    import torch
    net.eval()
    total = count = 0.0
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        for b in batches(items, budget):
            src = pad([items[i]['src'] for i in b], dev)
            tgt = pad([items[i]['tgt'] for i in b], dev)
            logits = net.decode(tgt[:, :-1], net.encode(src, src == PAD), src == PAD)
            n = (tgt[:, 1:] != PAD).sum().item()
            total += lossf(logits.float().reshape(-1, VOCAB), tgt[:, 1:].reshape(-1)).item() * n
            count += n
    net.train()
    return total / max(count, 1)


def score(E, items, preds):
    return [int(bool(p) and E.check_denotation(q['gold'], E.to_value_list(p))) for q, p in zip(items, preds)]


def rate(hits, items):
    """正答率（百分率）と、95%の幅の半分。同じ表の質問は似るので、表をひとまとまりとして見積もる（wtq_m1.py と同じ）。"""
    n = max(len(hits), 1)
    m = sum(hits) / n
    by = collections.defaultdict(float)
    for h, q in zip(hits, items):
        by[q['context']] += h - m
    return round(100 * m, 2), round(196 * sum(x * x for x in by.values()) ** .5 / n, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('data'); ap.add_argument('train'); ap.add_argument('test')
    ap.add_argument('--out', required=True)
    ap.add_argument('--size', choices=sorted(SIZES), default='m')
    ap.add_argument('--n', type=int, default=0, help='学ぶ問題の数（0 なら TRAIN の全部）')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--valid', type=float, default=0.1, help='学ぶ問題から表ごと取り置く割合（止める時点を選ぶため）')
    ap.add_argument('--hold', help='止める時点を選ぶ問題の一覧。与えると --valid は使わない')
    ap.add_argument('--cap', type=int, default=2048, help='入力の上限（バイト）')
    ap.add_argument('--tcap', type=int, default=64, help='答えの上限（バイト、始めと終わりの印を含む）')
    ap.add_argument('--steps', type=int, default=4000)
    ap.add_argument('--every', type=int, default=250, help='取り置きで測る間隔（歩）')
    ap.add_argument('--patience', type=int, default=6, help='取り置きの正答率が、この回数続けて上がらなければ止める')
    ap.add_argument('--lr', type=float, default=5e-4)
    ap.add_argument('--drop', type=float, default=0.1)
    ap.add_argument('--budget', type=int, default=32768, help='1つの束の入力の合計（バイト）')
    ap.add_argument('--test-limit', type=int, default=0, help='動作確認用：TEST の先頭 N 問だけ答える')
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
        random.Random(a.seed).shuffle(train)
        if a.n > len(train):
            raise SystemExit(f'--n {a.n} は TRAIN の {len(train)} 問より多い')
        train = train[:a.n]
    test = read(a.test, idx, E, gold)
    if a.test_limit:
        test = test[:a.test_limit]
    overlap = {q['context'] for q in train} & {q['context'] for q in test}
    if overlap:
        print(f'注意：学ぶ問題と TEST で {len(overlap)} 枚の表が重なる', file=sys.stderr)

    if a.hold:
        valid, learn = read(a.hold, idx, E, gold), train
        held = {q['context'] for q in valid}
        if held & ({q['context'] for q in train} | {q['context'] for q in test}):
            raise SystemExit('--hold の表が、学ぶ問題か TEST の表と重なる')
    else:
        tables = sorted({q['context'] for q in train})
        random.Random(a.seed + 1).shuffle(tables)
        held = set(tables[:max(1, math.ceil(len(tables) * a.valid))])
        valid = [q for q in train if q['context'] in held]
        learn = [q for q in train if q['context'] not in held]
    for q in learn + valid + test:
        q['src'], text = source(q, a.cap)
        q['inside'] = all(v.strip().lower() in text.lower() for v in q['answer'])
    for q in learn + valid:
        q['tgt'] = target(q['answer'], a.tcap)
    print(f'学ぶ {len(learn)}問、取り置き {len(valid)}問（表 {len(held)}枚）、TEST {len(test)}問', file=sys.stderr)

    net = build(a.size, a.drop).to(dev)
    params = sum(p.numel() for p in net.parameters())
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.01)
    warm = min(200, a.steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps)))))
    lossf = torch.nn.CrossEntropyLoss(ignore_index=PAD)
    rng = random.Random(a.seed + 2)
    torch.cuda.reset_peak_memory_stats()

    curve, best, best_state, best_step, waited, step, losses = [], (-1.0, -math.inf), None, 0, 0, 0, []
    t_train, c_train = time.time(), time.process_time()
    while step < a.steps and waited < a.patience:
        for b in batches(learn, a.budget, rng):
            src = pad([learn[i]['src'] for i in b], dev)
            tgt = pad([learn[i]['tgt'] for i in b], dev)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = net.decode(tgt[:, :-1], net.encode(src, src == PAD), src == PAD)
                loss = lossf(logits.float().reshape(-1, VOCAB), tgt[:, 1:].reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step(); sched.step(); step += 1
            losses.append(loss.item())
            if step % a.every == 0 or step == a.steps:
                acc = rate(score(E, valid, answer(net, valid, dev, a.budget, a.tcap)), valid)[0]
                vloss = loss_of(net, valid, dev, a.budget, lossf)
                mean_loss = sum(losses) / len(losses); losses = []
                curve.append({'step': step, 'loss': round(mean_loss, 4), 'valid_loss': round(vloss, 4), 'valid': acc})
                print(f'{step}\t損失 {mean_loss:.3f}\t取り置き {acc:.1f}%・損失 {vloss:.3f}\t{time.time() - t_train:.0f}秒',
                      file=sys.stderr, flush=True)
                # 取り置きの正答率で選ぶ。同じなら、取り置きの損失が低いほう
                if (acc, -vloss) > best:
                    best, best_step, waited = (acc, -vloss), step, 0
                    best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
                else:
                    waited += 1
            if step >= a.steps or waited >= a.patience:
                break
    train_seconds, train_cpu = time.time() - t_train, time.process_time() - c_train
    net.load_state_dict(best_state)

    torch.cuda.synchronize(); t_ans = time.time()
    preds = answer(net, test, dev, a.budget, a.tcap)
    torch.cuda.synchronize(); ans_seconds = time.time() - t_ans
    hits = score(E, test, preds)
    # 目安：質問も表も読まず、学んだ問題で最も多い答えをいつも返したときの正答率
    common = list(collections.Counter(tuple(q['answer']) for q in learn).most_common(1)[0][0])
    majority = rate(score(E, test, [common] * len(test)), test)
    kinds = collections.Counter(tuple(p) for p in preds)

    with open(a.out + '.tsv', 'w', encoding='utf-8') as fp, open(a.out + '.jsonl', 'w', encoding='utf-8') as fj:
        for q, p, h in zip(test, preds, hits):
            fj.write(json.dumps({'id': q['id'], 'pred': p, 'correct': bool(h), 'inside': q['inside']}, ensure_ascii=False) + '\n')
            fp.write('\t'.join([q['id']] + [esc(x) for x in p]) + '\n')
    acc, half = rate(hits, test)
    s = {'model': 'N1', 'size': a.size, 'layers': SIZES[a.size], 'params': params, 'train': a.train, 'test': a.test,
         'n_train': len(train), 'n_learn': len(learn), 'n_valid': len(valid), 'n_test': len(test), 'seed': a.seed,
         'accuracy': acc, 'half_width_95': half,
         'majority_answer': common, 'majority_accuracy': majority[0],
         'distinct_answers': len(kinds), 'top_answers': [[list(k), v] for k, v in kinds.most_common(5)],
         'answer_inside_input': round(100 * sum(q['inside'] for q in test) / max(len(test), 1), 2),
         'best_step': best_step, 'best_valid': best[0], 'best_valid_loss': round(-best[1], 4), 'steps_done': step,
         'curve': curve,
         'train_seconds': round(train_seconds, 1), 'train_cpu_seconds': round(train_cpu, 1),
         'answer_ms_per_question': round(1000 * ans_seconds / max(len(test), 1), 2),
         'total_seconds': round(time.time() - t_start, 1), 'total_cpu_seconds': round(time.process_time() - c_start, 1),
         'peak_gpu_mb': round(torch.cuda.max_memory_allocated() / 2**20), 'gpu': torch.cuda.get_device_name(0),
         'torch': torch.__version__,
         'config': {k: getattr(a, k) for k in ('cap', 'tcap', 'steps', 'every', 'patience', 'lr', 'drop', 'budget', 'valid', 'hold')}}
    json.dump(s, open(a.out + '.summary.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(json.dumps({k: s[k] for k in ('size', 'params', 'n_train', 'n_test', 'accuracy', 'half_width_95',
                                        'majority_accuracy', 'distinct_answers', 'answer_inside_input', 'best_step',
                                        'train_seconds')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
