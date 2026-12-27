"""「数回の直しで、教えていない似た場面も直るか」（research/21 の 21.12）の集計。返し方ごとの正答率の平均と、対話の単位で取り直した95%区間を出す。

    python -X utf8 research/prototypes/talk_teach_score.py teach-test.jsonl onjel の結果.jsonl [名前=小さなモデルの結果.jsonl …]

onjel の結果は `onjel experiment talk-teach --dump`、小さなモデルの結果は talk_teach_lm.py が書き出す。差は、いつも「印から決める」からほかを引く。
小さなモデルが例の取り方の一部だけを解いたときは、差を取る onjel の側も、同じ取り方だけで平均する。
「onjel＋名前」は、両方の点の偏りを揃えて、重みを付けずに足したもの。
"""
import json, sys
import numpy as np

TIMES = 4000


def read(path):
    return [json.loads(x) for x in open(path, encoding='utf-8')]


def level(s):
    return (s - s.mean(0)) / s.std(0)


def main():
    asks = [r for r in read(sys.argv[1])[1:] if r['use'] == 'ask']
    kind, talk = np.array([r['kind'] for r in asks]), np.array([r['talk'] for r in asks])
    kinds, own = kind.max() + 1, read(sys.argv[2])
    assert [(r['talk'], r['kind']) for r in own] == [(r['talk'], r['kind']) for r in asks], '問題の並びが違う'
    # 方式ごとの、問題1つの正解の割合（例の取り方で平均したもの）
    right, same, pairs = {}, {}, []
    mine = lambda key, k, draws: np.array([np.mean([r[key][k][d] == r['kind'] for d in draws]) for r in own])
    for name, key in (('印から決める', 'marks'), ('近さだけ', 'near')):
        for k in own[0][key]:
            right[name, k] = mine(key, k, range(len(own[0][key][k])))
    for x in sys.argv[3:]:
        name, path = x.split('=', 1)
        got = read(path)
        full = [d for d in sorted({r['draw'] for r in got}) if sorted(r['no'] for r in got if r['draw'] == d) == list(range(len(asks)))]
        print(f'{name}：すべての問題を解いた取り方 {full}')
        # onjel の書き出しにある点は、5例のときのもの
        add = 'points' in own[0] and got[0]['shots'] == 5
        for way in got[0]['scores']:
            raw, even, both = [[] for _ in asks], [[] for _ in asks], [[] for _ in asks]
            for draw in full:
                some = [r for r in got if r['draw'] == draw]
                s = np.array([r['scores'][way] for r in some])
                # いつも出やすい文に偏る分を、返し方ごとに揃える。onjel の点も、記録の場面での平均とばらつきで揃えてある
                z = level(s)
                me = level(np.array([own[r['no']]['points'][draw] for r in some])) if add else 0 * z
                for r, a, b, c in zip(some, s, z, me + z):
                    raw[r['no']].append(int(a.argmax()) == r['kind'])
                    even[r['no']].append(int(b.argmax()) == r['kind'])
                    both[r['no']].append(int(c.argmax()) == r['kind'])
            for label, x in ((way, raw), (f'{way}、偏りを揃える', even)):
                key = f'{name}（{label}）', str(got[0]['shots'])
                right[key], same[key] = np.array([np.mean(v) for v in x]), mine('marks', key[1], full)
            if add and way == 'whole':
                pairs += [(f'onjel＋{name}', other, np.array([np.mean(v) for v in both]), x) for other, x in ((name, right[key]), ('印から決める', same[key]))]
    each = np.unique(talk, return_inverse=True)[1]
    rng = np.random.default_rng(0)
    # 対話を取り直したときの、問題ごとの重み
    weight = np.stack([np.ones(len(asks))] + [np.bincount(rng.integers(each.max() + 1, size=each.max() + 1), minlength=each.max() + 1)[each] for _ in range(TIMES)])
    total = np.stack([weight[:, kind == c].sum(1) for c in range(kinds)], 1)
    total = np.where(total == 0, np.nan, total)
    macro = lambda x: 100 * np.nanmean(np.stack([(weight[:, kind == c] * x[kind == c]).sum(1) for c in range(kinds)], 1) / total, 1)
    span = lambda v: f'{v[0]:.1f}（95%区間 {np.percentile(v[1:], 2.5):.1f}〜{np.percentile(v[1:], 97.5):.1f}）'
    print(f'問題 {len(asks)}、対話 {each.max() + 1}、返し方 {kinds}。でたらめなら {100 / kinds:.1f}%')
    for (name, k), x in right.items():
        print(f'{k}例\t{name}\t{span(macro(x))}%')
    for (name, k), x in right.items():
        if name != '印から決める':
            print(f'{k}例\t印から決める − {name}\t{span(macro(same.get((name, k), right["印から決める", k])) - macro(x))}ポイント')
    for a, b, x, y in pairs:
        print(f'{a}\t{span(macro(x))}%\t{b} との差 {span(macro(x) - macro(y))}ポイント')


if __name__ == '__main__':
    main()
