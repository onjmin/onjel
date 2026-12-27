"""「数回の直しで、教えていない似た場面も直るか」（research/21 の 21.12）の集計。返し方ごとの正答率の平均と、対話の単位で取り直した95%区間を出す。

    python -X utf8 research/prototypes/talk_teach_score.py teach-test.jsonl onjel の結果.jsonl [名前=小さなモデルの結果.jsonl …]

onjel の結果は `onjel experiment talk-teach --dump`、小さなモデルの結果は talk_teach_lm.py が書き出す。差は、いつも「印から決める」からほかを引く。
"""
import json, sys
import numpy as np

TIMES = 4000


def read(path):
    return [json.loads(x) for x in open(path, encoding='utf-8')]


def main():
    asks = [r for r in read(sys.argv[1])[1:] if r['use'] == 'ask']
    kind, talk = np.array([r['kind'] for r in asks]), np.array([r['talk'] for r in asks])
    kinds, own = kind.max() + 1, read(sys.argv[2])
    assert [(r['talk'], r['kind']) for r in own] == [(r['talk'], r['kind']) for r in asks], '問題の並びが違う'
    # 方式ごとの、問題1つの正解の割合（例の取り方で平均したもの）
    right = {}
    for name, key in (('印から決める', 'marks'), ('近さだけ', 'near')):
        for k in own[0][key]:
            right[name, k] = np.array([np.mean([p == r['kind'] for p in r[key][k]]) for r in own])
    for x in sys.argv[3:]:
        name, path = x.split('=', 1)
        for way in ('plain', 'gain'):
            seen = [[] for _ in asks]
            for r in read(path): seen[r['no']].append((r['shots'], int(np.argmax(r['scores'][way])) == r['kind']))
            assert all(seen), '答えていない問題がある'
            right[f'{name}（{way}）', str(seen[0][0][0])] = np.array([np.mean([ok for _, ok in s]) for s in seen])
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
            print(f'{k}例\t印から決める − {name}\t{span(macro(right["印から決める", k]) - macro(x))}ポイント')


if __name__ == '__main__':
    main()
