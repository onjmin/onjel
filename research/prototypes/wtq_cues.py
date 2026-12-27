"""onjel の書き出し（手順と次点の候補）から、言葉と操作の結び付きと、次点の正解に混じる偶然の一致を調べる（research/19 の 19.13）。

    python -I -X utf8 research/prototypes/wtq_cues.py data/wtq/v1.0.2 data/m1 data/m1/onjel/onjel
"""
import collections, os, re, sys
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wtq_lm import official  # noqa: E402
from wtq_m1 import VERSIONS, lines  # noqa: E402

CUES = [(r'next', '次の行'), (r'after', '次の行|以降の行'), (r'before|previous', '前の行|以前の行'), (r'difference', '差'),
        (r'how many', '数える'), (r'how many more', '差'), (r'most|highest|largest', '最大の行|最も多い値|最大'),
        (r'least|lowest|smallest|fewest', '最小の行|最も少ない値|最小'), (r'better', '最大の行|最小の行'), (r'last', '末尾'), (r'first', '先頭')]


def acts(program):
    """手順の操作の名前。「全行 前の行」は最後の行を除くという意味なので、前の行とは数えない"""
    program = re.sub(r'^全行 前の行', '全行', program)
    return {re.sub(r'\[.*', '', t, flags=re.S) for t in re.split(r' (?=[^\[\]]*(?:\[|$))', program)}


def main():
    E, folder, prefix = official(sys.argv[1]), sys.argv[2], sys.argv[3]
    Q = {v: lines(f'{folder}/{v}.jsonl') for v in VERSIONS}
    A = {v: lines(f'{prefix}-{v}.jsonl') for v in VERSIONS}
    q, a = Q['dev'], A['dev']
    print('質問の言葉', '操作', 'ある質問', 'その操作を使う', '言葉が無い質問で使う', sep='\t')
    for word, ops in CUES:
        has = {i for i in q if re.search(rf'\b({word})\b', q[i]['question'])}
        use = lambda I: 100 * sum(bool(acts(a[i]['program']) & set(ops.split('|'))) for i in I) / len(I)
        print(word, ops, len(has), f'{use(has):.1f}%', f'{use([i for i in q if i not in has]):.1f}%', sep='\t')

    by = collections.defaultdict(list)
    for i in q: by[q[i]['context']].append(i)
    value = E.to_value_list
    hit = lambda i, j: any(o['pred'] and E.check_denotation(value(q[j]['answer'], q[j]['canon']), value(o['pred'])) for o in a[i]['others'])
    print('\n外した質問', '数', '次点4つに正解がある', '次点4つに、同じ表の別の質問の正解がある（偶然の目安）', sep='\t')
    for name, ids in (('全体', q), ('SQL で作り直せる', Q['base'])):
        own, other = [], []
        for i in ids:
            js = [j for j in by[q[i]['context']] if j != i and q[j]['answer'] != q[i]['answer']]
            if a[i]['correct'] or not js: continue
            own.append(hit(i, i)); other.append(sum(hit(i, j) for j in js) / len(js))
        print(name, len(own), f'{100 * sum(own) / len(own):.1f}%', f'{100 * sum(other) / len(other):.1f}%', sep='\t')

    print('\n元の表で外し、次点に正解があった手順は、答えの変わる表でも正しいか')
    for v in ('fewer', 'columns'):
        c = collections.Counter()
        for i, d in Q[v].items():
            good = [o['program'] for o in A['base'][i]['others'] if o['correct']]
            if A['base'][i]['correct'] or not d['changed'] or not good: continue
            same = [o['correct'] for o in [A[v][i], *A[v][i]['others']] if o['program'] == good[0]]
            c['候補5つに同じ手順が無い' if not same else '正しい' if same[0] else '間違い'] += 1
        print(VERSIONS[v], dict(c), sep='\t')


if __name__ == '__main__': main()
