"""開発用の1,000問を、SQL で正解を作り直せる質問（data/m1/base.jsonl にあるもの）とそれ以外に分けて、onjel と言語モデルを比べる（research/19 の 19.11）。

    python -I -X utf8 research/prototypes/wtq_split.py 言語モデルの出力のフォルダ

出力は「m1-モデル-方式-dev.jsonl」の名前で置く。
"""
import json, sys, os
sys.dont_write_bytecode = True
sys.path.insert(0, 'research/prototypes')
from wtq_m1 import lines, mean
from wtq_lm import official
E_ = official('data/wtq/v1.0.2')
dev = lines('data/m1/dev.jsonl'); base = set(lines('data/m1/base.jsonl'))
ctx = {i: q['context'] for i, q in dev.items()}
R = sys.argv[1]
names = {'onjel': 'data/m1/onjel/onjel-dev.jsonl'}
for m in ['Qwen3.5-0.8B', 'Qwen3.5-2B', 'Qwen3.5-4B', 'gemma-4-E2B-it']:
    for mode in ['direct', 'sql']: names[f'{m} {mode}'] = f'{R}/m1-{m}-{mode}-dev.jsonl'
right = {}
for n, p in names.items():
    got = lines(p)
    right[n] = {i: int(bool(d['pred']) and E_.check_denotation(E_.to_value_list(dev[i]['answer'], dev[i]['canon']), E_.to_value_list(d['pred']))) for i, d in got.items()}
ids = set(right['Qwen3.5-4B direct'])
groups = {'SQLで作り直せる': [i for i in ids if i in base], 'それ以外': [i for i in ids if i not in base]}
for g, I in groups.items():
    print(f'\n{g}: {len(I)}問')
    for n in names:
        a, w = mean({i: right[n][i] for i in I}, ctx)
        line = f'  {n:22s} {a:5.1f} ±{w:.1f}'
        if n != 'onjel':
            d, dw = mean({i: right['onjel'][i] - right[n][i] for i in I}, ctx)
            line += f'   onjel−相手 {d:+5.1f} ±{dw:.1f}'
        print(line)
