"""雑談の段1（research/21 の 21.9）の合否を出す。

    python -I -X utf8 research/prototypes/talk_score.py 結果のフォルダ [道具付きの網] [検索]

フォルダには、1つの測定を 系-対話の数-種.jsonl（onjel-400-1.jsonl など）で置く。1行が1問で、id・kind・answer・pick を持つ。
同じ段に種が複数あれば、問題ごとに種で平均する。対話の数がない系（公開モデル）は 系.jsonl とする。

成績は、2種類の問題の正答率の平均。差の95%の幅は、対話を単位に選び直して（10,000回）求める。
同じ対話から作った問題どうしは当たり外れが似るので、問題を単位にすると幅が狭く出すぎるため。
合格は、どれか1段で、onjel から道具付きの網を引いた差と、検索を引いた差の、どちらの下限も0を超えること。
"""
import collections, glob, json, os, re, sys
import numpy as np

KINDS, TIMES = ('other', 'same'), 10_000


def read(paths):
    """問題の番号 → 種で平均した正解の割合"""
    out = collections.defaultdict(list)
    for p in paths:
        with open(p, encoding='utf-8') as f:
            for r in map(json.loads, f): out[r['id']].append(float(r['pick'] == r['answer']))
    assert len({len(v) for v in out.values()}) == 1, f'種ごとに問題がそろっていません：{paths}'
    return {k: sum(v) / len(v) for k, v in out.items()}


def table(right):
    """[対話, 種類] ごとの、正解の数と問題の数"""
    talks = {t: i for i, t in enumerate(sorted({k.split(':')[0] for k in right}))}
    hit, all_ = np.zeros((len(talks), 2)), np.zeros((len(talks), 2))
    for k, v in right.items():
        t, _, kind = k.split(':')
        hit[talks[t], KINDS.index(kind)] += v
        all_[talks[t], KINDS.index(kind)] += 1
    return hit, all_


def range_(right):
    """正答率の平均（引き算した値でもよい）と、その95%の幅"""
    hit, all_ = table(right)
    pick = np.random.default_rng(0).multinomial(len(hit), np.full(len(hit), 1 / len(hit)), TIMES)
    many = 100 * ((pick @ hit) / (pick @ all_)).mean(1)
    return 100 * (hit.sum(0) / all_.sum(0)).mean(), *np.percentile(many, (2.5, 97.5))


def main():
    folder, net, bm = sys.argv[1], *(sys.argv[2:] or ['n2', 'bm25'])
    found = collections.defaultdict(list)
    for p in sorted(glob.glob(f'{folder}/*.jsonl')):
        m = re.fullmatch(r'(.+)-(\d+)-(\d+)', os.path.basename(p)[:-6])
        found[(m[1], int(m[2])) if m else (os.path.basename(p)[:-6], 0)].append(p)
    right = {k: read(v) for k, v in found.items()}
    for (name, talks), r in sorted(right.items(), key=lambda x: (x[0][1], x[0][0])):
        o, s = (100 * np.mean([v for k, v in r.items() if k.endswith(kind)]) for kind in KINDS)
        mean, low, high = range_(r)
        print(f'{talks or "—"}\t{name}\t別の対話 {o:.1f}%\t同じ対話 {s:.1f}%\t平均 {mean:.1f}%（{low:.1f}〜{high:.1f}）\t{len(r)}問 種{len(found[name, talks])}')
    passed = []
    for talks in sorted({t for n, t in right if n == 'onjel'}):
        own, lows = right['onjel', talks], []
        for name, t in sorted(right):
            if name == 'onjel' or t not in (talks, 0): continue
            other = right[name, t]
            mean, low, high = range_({k: own[k] - v for k, v in other.items() if k in own})
            print(f'差\t{talks}\tonjel − {name}\t{mean:+.1f}ポイント（{low:+.1f}〜{high:+.1f}）')
            if name in (net, bm): lows.append(low)
        if len(lows) == 2 and min(lows) > 0: passed.append(talks)
    print('合否\t' + (f'合格：{passed}対話の段で両方を上回った' if passed else '不合格：両方を上回った段はない'))


if __name__ == '__main__':
    main()
