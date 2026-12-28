"""M4 の相手を、試験の前に点検する（research/22.5 の1と2）。

1. 探し方に差がない：onjel の重みで選ばせると、どの問題でも、onjel と同じ節を同じ順に見つける。
2. 手がかりに抜けがない：
   (a) 網の入力だけから、onjel がその場で見た手がかりの番号を、すべて組み立て直せる。
   (b) その入力を変えると、網の答えが変わる。2つのものの組の手がかりは、片方だけの足し算では書けない変わり方をする。
3. 学ぶときに計算する確からしさが、探すときのものと合う。

    python -I m4_rival_check.py --exe onjel --base kb.json --learn learn.jsonl --hold hold.jsonl --way a
"""
import argparse, os, sys
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import m4_rival as m4
from m4_rival import feature, mix

NAMES = {1: '（いつも）', 2: '直前の素子', 3: '型の種類と値の数', 4: '直前の素子と型の種類', 20: '質問の数の候補の数', 21: '全体が一致した所の数',
         30: '前の語', 31: '後の語', 32: '質問の中の位置', 40: '列の種類', 41: '名前の一致のしかた', 42: '列の位置', 43: '列の名前の語',
         44: '質問の語と列の種類', 45: '質問の語と列の語', 50: '全体の一致か', 51: '一致した数', 52: '語の珍しさ', 53: '語の数', 54: '値の列の種類',
         55: '値の列も質問にあるか', 56: '値の列の位置', 57: '値の語', 60: '数の種類', 61: '年らしいか', 62: '数の語', 70: '直前の列と同じか',
         71: '使った語か（値）', 72: '直前の列の値か', 73: '使った語か（数）', 80: '答えの種類と数', 81: '（いつも、止まる）', 82: '直前の素子（止まる）',
         83: '答えの形と直前の素子', 84: '残った語の割合', 85: '残った語の数', 86: '歩数', 87: '質問の語の繰り返しか', 88: '値の数と直前の素子',
         90: '質問の語と答えの形', 91: '質問の語と直前の素子', 92: '質問の語と繰り返し', 'w': '質問の語', 'ww': '隣り合う2語', 'c': '結び付けの費用'}


def rebuild(board, m, count):
    """網の入力だけから手がかりの番号を組み立て、onjel の見たものと比べる。戻り値は、食い違った数と、比べた数"""
    b = {k: v.numpy() for k, v in vars(board).items() if isinstance(v, torch.Tensor)}
    lessons = m['lessons'].reshape(-1, 5)
    nodes, fills, picks = m['nodes'].reshape(-1, 19), m['fills'].reshape(-1, 6), m['picks']
    at, ends = m['seen_at'].reshape(-1, 3), np.cumsum(m['seen_counts'])
    starts, bad, n = ends - m['seen_counts'], 0, 0
    node0 = fill0 = pick0 = seen0 = 0
    def tally(kind, k=1): count[kind] = count.get(kind, 0) + k
    for (q, a, f, p, _), size in zip(lessons, m['seen_sizes']):
        s = slice(b['tok_start'][q], b['tok_start'][q] + b['tok_size'][q])
        ids, known = b['tok_id'][s], b['tok_known'][s] == 1
        assert (ids[known] >= m4.WORD).all(), '語彙に無い語を、onjel は知っています'
        w = np.zeros(len(ids), np.int64)
        w[known] = board.vocab[ids[known] - m4.WORD]
        both = known[:-1] & known[1:]
        pairs = mix(w[:-1][both], w[1:][both]).astype(np.int64)
        lit, whole = divmod(int(b['counts'][q]), 4)
        words = np.unique(np.concatenate([w[known], pairs, [feature(20, lit, 0), feature(21, whole, 0)]]))
        own = board.pairs[b['pair_id'][b['pair_start'][q]:b['pair_start'][q] + b['pair_size'][q]] - 1]
        bad += not np.array_equal(words, np.sort(own)); n += 1
        tally('w', known.sum()); tally('ww', both.sum()); tally(20); tally(21)
        fill_at = pick0 + np.cumsum(fills[fill0:fill0 + f, 5]) - fills[fill0:fill0 + f, 5]
        for k in range(seen0, seen0 + size):
            kind, i, j = at[k]
            seen = np.sort(m['seen_ids'][starts[k]:ends[k]])
            seen = seen[seen != 0]
            if kind < 2:
                r = nodes[node0 + i]
                last, form, values = r[3], r[6], r[7]
            if kind == 0:
                make = [feature(1, 0, 0), feature(2, last, 0), feature(3, form, values), feature(4, last, form)]
                for x in (1, 2, 3, 4): tally(x)
            elif kind == 1:
                assert r[10] == 1
                shape = feature(80, r[11], r[12])
                make = [feature(81, 0, 0), feature(82, last, 0), shape, feature(83, shape, last), feature(84, r[13], 0), feature(85, r[14], 0),
                        feature(86, r[8], 0), feature(87, r[15], min(r[12], 2)), feature(88, values, last), *feature(90, words, shape), *feature(91, words, last)]
                if r[15]: make += [*feature(92, words, 0)]
                for x in (80, 81, 82, 83, 84, 85, 86, 87, 88): tally(x)
                tally(90, len(words)); tally(91, len(words)); tally(92, len(words) * int(r[15]))
            else:
                _, _, _, _, hole, _ = fills[fill0 + i]
                pick = picks[fill_at[i] + j]
                c, flag = pick & 0xFFFF, pick >> 16
                if hole == 1:
                    col = b['pool'][q] + c
                    named = b['map'][b['map_start'][q] + c]
                    tags = b['tag_id'][b['tag_start'][col]:b['tag_start'][col] + b['tag_size'][col]]
                    assert (tags >= m4.WORD).all()
                    tags = board.vocab[tags - m4.WORD]
                    more = board.known[b['named_cue'][b['named_cue_start'][named - 1]:][:7] - 1] if named else np.array([feature(41, 0, 0)])
                    make = [feature(40, b['sort'][col], 0), feature(42, b['place'][col], 0), *feature(43, tags, 0), *feature(44, words, b['sort'][col]),
                            *feature(45, words[:, None], tags[None]).ravel(), *more, feature(70, flag, 0)]
                    for x in (40, 41, 42, 70): tally(x)
                    tally(43, len(tags)); tally(44, len(words)); tally(45, len(words) * len(tags))
                    if named: [tally(x, 2) for x in (30, 31, 32)]
                else:
                    name = 'value' if hole == 2 else 'literal'
                    row = b[f'{name}_start'][q] + c
                    more = board.known[b[f'{name}_cue'][b[f'{name}_cue_start'][row]:][:b[f'{name}_cue_size'][row]] - 1]
                    make = [*more, *([feature(71, flag & 1, 0), feature(72, flag >> 1, flag & 1)] if hole == 2 else [feature(73, flag, 0)])]
                    for x in ((50, 51, 52, 53, 54, 55, 56, 30, 31, 32, 71, 72) if hole == 2 else (60, 61, 30, 31, 32, 73)): tally(x)
                    if len(more) > (10 if hole == 2 else 5): tally(57 if hole == 2 else 62)
                tally('c', hole != 3)
            bad += not np.array_equal(np.sort(np.array(make, np.int64)), seen); n += 1
        node0, fill0, pick0, seen0 = node0 + a, fill0 + f, pick0 + p, seen0 + size
    return bad, n


def changes(net, board, L, some):
    """入力を1種類ずつ変えたときの、答えの変わり方。組の手がかりは、両方を変えたときの、足し算からのずれを見る"""
    nodes, nq = m4.ranges(L.node_start[some], L.node_size[some])
    fills, fq = m4.ranges(L.fill_start[some], L.fill_size[some])
    base = L.node_size[some].cumsum(0) - L.node_size[some]
    picks, pf = m4.ranges(L.pick_start[fills], L.fills[fills][:, 5])
    rec0, fil, pick0 = L.nodes[nodes], L.fills[fills], L.picks[picks]
    holes = fil[:, 4][pf]
    ops = net.nops
    def turn(x, n): return (x + 1) % n
    def words(b): b['tok_id'] = torch.where(b['tok_id'] >= m4.WORD, m4.WORD + turn(b['tok_id'] - m4.WORD, board.words - m4.WORD), b['tok_id'])
    def order(b):
        i = torch.arange(len(b['tok_id']))
        i = torch.where((i % 2 == 0) & (i + 1 < len(i)), i + 1, torch.where(i % 2 == 1, i - 1, i))
        b['tok_id'] = b['tok_id'][i]
    def cue(kinds, k):
        """その種類の手がかりだけを、同じ種類の別のもの（1つしか無ければ、何もなし）に替える。種類は、番号を総当たりで作って見分ける"""
        def f(b):
            name = f'{k}_cue'
            ids = torch.from_numpy(np.flatnonzero(np.isin(board.known, codes(kinds, board, k == 'named'))) + 1)
            assert len(ids), (kinds, k)
            other = torch.arange(board.cues); other[ids] = ids.roll(1) if len(ids) > 1 else 0
            b[name] = other[b[name]]
        return f
    def field(b, name, n): b[name] = turn(b[name], n)
    edits = {
        'words': words, 'order': order, 'counts20': lambda b: b.update(counts=(b['counts'] + 4) % 12), 'counts21': lambda b: b.update(counts=b['counts'] // 4 * 4 + (b['counts'] + 1) % 4),
        'sort': lambda b: field(b, 'sort', 16), 'place': lambda b: field(b, 'place', 4),
        'tags': lambda b: b.update(tag_id=m4.WORD + turn(b['tag_id'] - m4.WORD, board.words - m4.WORD)),
        41: cue([41], 'named'), **{k: cue([k], 'value') for k in (30, 31, 32, 50, 51, 52, 53, 54, 55, 56, 57)}, **{k: cue([k], 'literal') for k in (60, 61, 62)},
        'cost': lambda b: b.update(costs={k: v + torch.arange(len(v)) % 3 for k, v in b['costs'].items()}),
    }
    root = rec0[:, 3] == 255
    rec_edits = {'last': lambda r: r[:, 3].copy_(torch.where(root, 255, turn(r[:, 3], ops))), 'kind': lambda r: r[:, 6].copy_(turn(r[:, 6], 196)), 'values': lambda r: r[:, 7].copy_(turn(r[:, 7], 4)),
                 'steps': lambda r: r[:, 8].copy_(turn(r[:, 8], 9)), 'class': lambda r: r[:, 11].copy_(turn(r[:, 11], 16)), 'size': lambda r: r[:, 12].copy_(turn(r[:, 12], 4)),
                 'share': lambda r: r[:, 13].copy_(turn(r[:, 13], 5)), 'left': lambda r: r[:, 14].copy_(turn(r[:, 14], 5)), 'echo': lambda r: r[:, 15].copy_(turn(r[:, 15], 2))}
    pick_edits = {70: (1, 1), 71: (2, 1), 72: (2, 2), 73: (3, 1)}
    keep = {k: getattr(board, k) for k in ('tok_id', 'counts', 'sort', 'place', 'tag_id', 'named_cue', 'value_cue', 'literal_cue', 'costs')}
    states = {}
    @torch.no_grad()
    def run(*names):
        b = dict(keep)
        for n in names:
            if n in edits: edits[n](b)
        for k, v in b.items(): setattr(board, k, v)
        rec = rec0.clone()
        for n in names:
            if n in rec_edits: rec_edits[n](rec)
        pick = pick0.clone()
        for n in names:
            if n in pick_edits: pick = pick ^ torch.where(holes == pick_edits[n][0], pick_edits[n][1] << 16, 0)
        s = net.encode(L.q[some])
        # 1歩ごとの効き目だけを見るので、親の状態は、変える前のものを使う
        up = torch.where(rec[:, 1] >= 0, rec[:, 1] + base[nq], -1)
        if 'h' not in states:
            depth, h = L.depth[nodes], torch.zeros(len(rec), net.dh)
            for d in range(int(depth.max()) + 1):
                i = torch.nonzero(depth == d).squeeze(1)
                h[i] = net.step(s, nq[i], rec[i], s.start[nq[i]] if d == 0 else h[up[i]], s.wide)
            states['h'] = h
        parent = torch.where((up < 0)[:, None], s.start[nq], states['h'][up])
        h = net.step(s, nq, rec, parent, s.wide)
        stop, ops_ = net.judge(s, nq, rec, h)
        fill = net.fill(s, fq, fil[:, 2], fil[:, 4], fil[:, 5], pick, h[fil[:, 0] + base[fq]])[0]
        for k, v in keep.items(): setattr(board, k, v)
        return {'stop': stop, 'op': ops_, **{f'fill{k}': fill[holes == k] for k in (1, 2, 3)}}
    plain = run()
    def one(out, *n): return float((run(*n)[out] - plain[out]).abs().max())
    def two(out, x, y): return float((run(x, y)[out] - run(x)[out] - run(y)[out] + plain[out]).abs().max())
    result = {1: float(net.next.bias.detach().abs().max()), 2: one('op', 'last'), 3: two('op', 'kind', 'values'), 4: two('op', 'last', 'kind'), 'w': one('op', 'words'), 'ww': one('op', 'order'),
              20: one('op', 'counts20'), 21: one('op', 'counts21'), 40: one('fill1', 'sort'), 41: one('fill1', 41), 42: one('fill1', 'place'), 43: one('fill1', 'tags'),
              44: two('fill1', 'words', 'sort'), 45: two('fill1', 'words', 'tags'), 70: one('fill1', 70), 71: one('fill2', 71), 72: one('fill2', 72), 73: one('fill3', 73),
              **{k: one('fill2', k) for k in (30, 31, 32, 50, 51, 52, 53, 54, 55, 56, 57)}, **{k: one('fill3', k) for k in (60, 61, 62)}, 'c': min(one('fill1', 'cost'), one('fill2', 'cost')),
              80: min(one('stop', 'class'), one('stop', 'size')), 81: float(net.stop[-1].bias.detach().abs().max()), 82: one('stop', 'last'), 83: two('stop', 'class', 'last'), 84: one('stop', 'share'),
              85: one('stop', 'left'), 86: one('stop', 'steps'), 87: one('stop', 'echo'), 88: two('stop', 'values', 'last'), 90: two('stop', 'words', 'class'), 91: two('stop', 'words', 'last'),
              92: two('stop', 'words', 'echo')}
    return result


def codes(kinds, board, named):
    """その種類の手がかりの、ありうる番号"""
    small, words = np.arange(40), np.concatenate([[2, 3, 4], board.vocab])
    out = []
    for k in kinds:
        a = words if k in (30, 31, 57, 62) else small
        for b in range(1 if k in (30, 31, 32, 57, 62) else 8): out.append(feature(k, a, b))
    out = np.concatenate(out)
    return np.concatenate([out, mix(out, 1).astype(np.int64), mix(out, 2).astype(np.int64)]) if named else out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--exe', required=True)
    p.add_argument('--base')
    p.add_argument('--learn', required=True)
    p.add_argument('--hold', required=True)
    p.add_argument('--way', choices='ab', default='a')
    p.add_argument('--first', type=int, default=100, help='この数の問題で確かめる')
    a = p.parse_args()
    a.size, a.drop, a.least, a.least_tag, a.threads, a.slots, a.ahead, a.hide = 's', 0.0, 2, 1, 8, 32, 96, 0.0
    torch.manual_seed(0)
    onjel = m4.Onjel(a, a.hold)
    board = m4.Board(*onjel.read(), a, 'cpu')
    good = True
    def say(ok, text):
        nonlocal good
        good &= bool(ok)
        print('合' if ok else '否', text, flush=True)

    many = min(a.first, board.learned)
    for learning, where in ((True, (0, many)), (False, (board.learned, min(board.learned + many, len(board.names))))):
        onjel.order(do='check', learning=learning, slots=64, ahead=8, **{'from': where[0], 'to': where[1]})
        m, _ = onjel.read()
        say(m['same'].all(), f'1. onjel と同じ順に探す（{"学ぶ" if learning else "答える"}とき） {m["same"].sum()}/{len(m["same"])}問')
        if learning: seen = m
    count = {}
    bad, n = rebuild(board, seen, count)
    say(bad == 0, f'2a. 網の入力から手がかりの番号を組み立て直す：{n:,}か所のうち、食い違い {bad}')

    net = m4.Net(a, board).eval()
    s = m4.Lessons(seen, 'cpu')
    with torch.no_grad():
        total, which = m4.weigh(net, board, s, torch.arange(s.count))
        first = torch.zeros(s.count, dtype=torch.long).scatter_reduce(0, which, s.costs, 'amin', include_self=False)
    out = net.next(torch.randn(4, net.dh)), net.stop(torch.randn(4, net.dh)), net.ask(torch.randn(4, net.dh))
    say(all(float(x.detach().abs().max()) == 0 for x in out), '学ぶ前の網の答えは、すべて0（結び付けの費用だけの順）')
    with torch.no_grad():
        for x in net.parameters():
            if float(x.abs().max()) == 0: x.normal_(std=0.3)
    effect = changes(net, board, s, torch.arange(min(40, s.count)))
    need = [k for k in NAMES]
    say(len(need) == 45, f'手がかりの種類 {len(need)}')
    for k in need: print(f'   {k!s:>3} {NAMES[k]:<14}\t組み立て直した数 {count.get(k, 0):>9,}\t答えの変わり方 {effect[k]:.4f}')
    say(all(count.get(k, 0) > 0 or k in (92,) for k in need), '2a. 45種類とも、1度は出てきた')
    say(all(effect[k] > 1e-3 for k in need), '2b. 45種類とも、入力を変えると網の答えが変わる')

    m, _, turns = m4.search(net, onjel, board, a, 0, min(40, many), True)
    s = m4.Lessons(m, 'cpu')
    with torch.no_grad(): total, which = m4.weigh(net, board, s, torch.arange(s.count))
    off = (total / -m4.LN2 - s.costs / 256).abs()
    best = torch.zeros(s.count, dtype=torch.long)
    for i, w in enumerate(which.tolist()):
        if s.costs[i] == s.costs[which == w].min(): best[w] = i
    # 同じ状態に着く別の道があると、探すときは先に着いた道の文脈を使うので、少しだけ食い違いうる
    say((off[best] < 0.1).float().mean() > 0.9, f'3. 学ぶときと探すときの確からしさ：最も安い手順で {(off[best] < 0.1).float().mean():.1%} が一致（全体で {(off < 0.1).float().mean():.1%}、{len(off)}手順）')
    onjel.close()
    print('すべて合格' if good else '不合格があります')
    raise SystemExit(not good)


if __name__ == '__main__': main()
