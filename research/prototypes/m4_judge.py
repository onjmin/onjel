"""M4 の3つ目の領域の判定：onjel と相手の答えを公式の決まりで採点し、段ごとに、正答率の差の95%の幅を出す（research/22.7）。

    python -I -X utf8 research/prototypes/m4_judge.py data/m4/test.jsonl data/m4/gold.jsonl onjelの答え 400=相手の答え 1600=相手の答え 6400=相手の答え

答えのファイルは「…-n{n}-s{seed}.jsonl」のように、段と種の場所を {n}・{seed} で書く。どちらも、1行に id と pred（答えの文字列か、その1つだけのリスト）。
差は、質問ごとに種3つの正誤を平均してから引き、質問を単位に見積もる。下限が0を超えれば、その段で上回る。合格には、どれか1段で上回ることのほかに、
「0でなければならない数」（m4_count.py）がすべて0であることも要る。
gold.jsonl（付いている正しい手順の、最後の操作と長さ）は、測った後に、質問の種類と手順の長さごとに分けるときだけに使う。
"""
import datetime, json, os, random, sys
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wtq_m1 import lines, mean  # noqa: E402

SEEDS = (1, 2, 3)


def plain(x):
    """「100.0 meters」を「100 meters」に"""
    head, *rest = x.split() or ['']
    try: v = float(head)
    except ValueError: return x
    if v != v or abs(v) == float('inf'): return x
    return ' '.join([str(int(v)) if v - int(v) < 1e-5 else str(v), *rest])


def when(x):
    """日付か、年（整数）。どちらでもなければ None"""
    try:
        parts = x.split('-')
        return datetime.date(*map(int, parts)) if len(parts) == 3 else int(x)
    except ValueError: return None


def same(gold, pred):
    """公式の決まり：文字の一致。日付は日付として比べ、片方が年だけなら、年どうしを比べる"""
    gold, pred = plain(gold), plain(pred)
    a, b = when(gold), when(pred)
    if a is not None and b is not None:
        if type(a) is not type(b): a, b = (getattr(x, 'year', x) for x in (a, b))
        if a == b: return True
    return gold == pred


def right(path, asked):
    got = lines(path)
    if got.keys() != asked.keys(): raise SystemExit(f'{path}: 質問が一覧と違います')
    out = {}
    for i, d in got.items():
        pred = d['pred'] if isinstance(d['pred'], list) else [d['pred']]
        out[i] = int(len(pred) == 1 and pred[0] is not None and same(str(asked[i]['answer']), str(pred[0])))
        if 'correct' in d and bool(d['correct']) != bool(out[i]): raise SystemExit(f'{path}: {i} の正誤が、書き出しと違います')
    return out


def shaken(a, b, asked, times=2000):
    """種による揺れも足した95%の幅：質問と種の両方を選び直す"""
    ids, rng = list(asked), random.Random(0)
    diff = [[x[i] - y[i] for i in ids] for x in a for y in b]  # 種の組ごとの、質問ごとの差
    out = []
    for _ in range(times):
        u, v = ([rng.choice(range(len(SEEDS))) for _ in SEEDS] for _ in range(2))
        pick = rng.choices(range(len(ids)), k=len(ids))
        rows = [diff[i * len(SEEDS) + j] for i, j in zip(u, v)]
        out.append(100 * sum(sum(r[k] for k in pick) for r in rows) / len(rows) / len(ids))
    out.sort()
    return out[int(.025 * times)], out[int(.975 * times)]


def main():
    asked, gold, own, *stages = sys.argv[1:]
    asked, gold = lines(asked), lines(gold)
    each = lambda v: {i: sum(x[i] for x in v) / len(v) for i in asked}
    rate = lambda x: 100 * sum(x.values()) / len(x)
    alone = {i: i for i in asked}
    won, kept = [], {}
    print(f'{len(asked)}問')
    print('学ぶ問題', 'onjel', '相手', 'onjel − 相手', '95%の幅', '判定', '種による揺れも足した幅', '種ごとの正答率（onjel／相手）', '片方だけ正解（onjel／相手、種の平均）', sep='\t')
    for stage in stages:
        n, path = stage.split('=', 1)
        a, b = ([right(p.format(n=n, seed=s), asked) for s in SEEDS] for p in (own, path))
        x, y = kept[n] = each(a), each(b)
        m, h = mean({i: x[i] - y[i] for i in asked}, alone)
        won.append(m - h > 0)
        only = [sum(p[i] > q[i] for p, q in zip(u, v) for i in asked) / len(SEEDS) for u, v in ((a, b), (b, a))]
        print(n, *('{:.1f} ±{:.1f}'.format(*mean(z, alone)) for z in (x, y)), f'{m:+.1f} ±{h:.1f}', f'{m - h:+.2f} 〜 {m + h:+.2f}', '上回る' if won[-1] else '下回る' if m + h < 0 else '差が見分けられない',
              '{:+.1f} 〜 {:+.1f}'.format(*shaken(a, b, asked)), '、'.join(f'{rate(p):.1f}／{rate(q):.1f}' for p, q in zip(a, b)), '{:.0f}／{:.0f}'.format(*only), sep='\t')
    print('1段以上で上回る' if any(won) else 'どの段でも上回らない → 不合格')

    def split(title, of):
        groups = {}
        for i in asked: groups.setdefault(of(gold[i]), []).append(i)
        print('\n' + title, '問題', *(f'{n}問：onjel／相手（差）' for n in kept), sep='\t')
        for g, ids in sorted(groups.items(), key=lambda x: (isinstance(x[0], str), -len(x[1]) if isinstance(x[0], str) else x[0])):
            show = lambda x, y: '{:.1f}／{:.1f}（{:+.1f} ±{:.1f}）'.format(rate({i: x[i] for i in ids}), rate({i: y[i] for i in ids}), *mean({i: x[i] - y[i] for i in ids}, alone))
            print(g, len(ids), *(show(x, y) for x, y in kept.values()), sep='\t')
    split('質問の種類（最後の操作）', lambda g: g['kind'])
    split('手順の長さ（操作の数。9以上はまとめる）', lambda g: min(g['steps'], 9))


if __name__ == '__main__': main()
