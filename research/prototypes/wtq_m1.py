"""評価の版（wtq_versions.py）での答えを、公式の採点で採点し、元の表との差を同じ質問どうしで比べる（M1、research/19.7）。

    python -I -X utf8 research/prototypes/wtq_m1.py data/wtq/v1.0.2 data/m1 名前=答えの接頭辞...

答えは「接頭辞-版.jsonl」（1行に id と pred のリスト）。無い版は飛ばす。名前を2つ以上渡すと、最初のものとの差も出す。
95%の幅は、同じ表の質問が似ることを考えて、表をひとまとまりとして見積もる。
"""
import collections, json, os, sys
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wtq_lm import official  # noqa: E402

VERSIONS = {'dev': '開発用の全体', 'base': '元の表', 'columns': '列ごとに入れ替え', 'rows': '行の並びを入れ替え', 'fewer': '行を一部除く'}


def lines(path):
    with open(path, encoding='utf-8') as f: return {d['id']: d for d in map(json.loads, f)}


def mean(values, context):
    """平均と、95%の幅の半分（百分率）"""
    n = len(values)
    m = sum(values.values()) / n
    by = collections.defaultdict(float)
    for i, v in values.items(): by[context[i]] += v - m
    return 100 * m, 196 * sum(x * x for x in by.values()) ** .5 / n


def main():
    E, folder = official(sys.argv[1]), sys.argv[2]
    names = [a.split('=', 1) for a in sys.argv[3:]]
    asked = {v: lines(f'{folder}/{v}.jsonl') for v in VERSIONS}
    context = {i: q['context'] for v in asked.values() for i, q in v.items()}
    right = {}
    for name, prefix in names:
        for v, qs in asked.items():
            if not os.path.exists(f'{prefix}-{v}.jsonl'): continue
            got = lines(f'{prefix}-{v}.jsonl')
            right[name, v] = {i: int(bool(d['pred']) and E.check_denotation(E.to_value_list(qs[i]['answer'], qs[i]['canon']), E.to_value_list(d['pred'])))
                              for i, d in got.items()}
            own = [i for i, d in got.items() if 'correct' in d and bool(d['correct']) != bool(right[name, v][i])]
            if own: print(f'注意：{name} の {v} で、書き出しの正誤と公式の採点が {len(own)}問で違う', own[:5])
    show = lambda x: '{:.1f} ±{:.1f}'.format(*x)
    print('相手', '版', '質問', '正答率', '同じ質問の元の表', '差', sep='\t')
    for (name, v), r in right.items():
        base = right.get((name, 'base'), {})
        for label, keep in ((VERSIONS[v], lambda i: True), (f'{VERSIONS[v]}：答えが変わるものだけ', lambda i: asked[v][i]['changed'])):
            ids = [i for i in r if keep(i)]
            if not ids or (len(ids) == len(r) and label != VERSIONS[v]): continue
            pair = [i for i in ids if i in base] if v not in ('dev', 'base') else []
            print(name, label, len(ids), show(mean({i: r[i] for i in ids}, context)),
                  *((show(mean({i: base[i] for i in pair}, context)), show(mean({i: r[i] - base[i] for i in pair}, context))) if pair else ('', '')), sep='\t')
    for name, _ in names[1:]:
        print(f'\n{names[0][0]} − {name}（同じ質問どうし）', '質問', '差', sep='\t')
        for v in VERSIONS:
            a, b = right.get((names[0][0], v)), right.get((name, v))
            both = [i for i in b if i in a] if a and b else []
            if both: print(VERSIONS[v], len(both), show(mean({i: a[i] - b[i] for i in both}, context)), sep='\t')


if __name__ == '__main__': main()
