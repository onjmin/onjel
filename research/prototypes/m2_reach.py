"""網（N2）に渡す手順の候補で、上位 K 個に正解の答えを出すものが入る割合を数える（research/20.10 の「K の決め方」）。

    python -I -X utf8 research/prototypes/m2_reach.py data/wtq/v1.0.2 問題の一覧.jsonl 候補.jsonl...

試験の問題（test.jsonl）では動かさない。候補の作り方を選ぶことに使うため。
"""
import collections, json, os, sys
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wtq_lm import official  # noqa: E402
from wtq_m1 import lines, mean  # noqa: E402

KS = (1, 16, 64, 256, 1024)


def main():
    if os.path.basename(sys.argv[2]) == 'test.jsonl': raise SystemExit('試験の問題では数えません')
    E, asked = official(sys.argv[1]), lines(sys.argv[2])
    context = {i: q['context'] for i, q in asked.items()}
    print('候補', '問題', '候補の数（平均）', '仕事量（平均）', *(f'K={k}' for k in KS), '費用の順の確からしさで答える', sep='\t')
    for path in sys.argv[3:]:
        first, best, size, work = {}, {}, [], []
        with open(path, encoding='utf-8') as f:
            for d in map(json.loads, f):
                q = asked.get(d['id'])
                if q is None: continue
                gold, memo, sums = E.to_value_list(q['answer'], q['canon']), {}, collections.defaultdict(float)
                for at, c in enumerate(d['candidates']):
                    a = tuple(c['answer'])
                    if a not in memo: memo[a] = bool(a) and E.check_denotation(gold, E.to_value_list(list(a)))
                    if memo[a]: first.setdefault(d['id'], at)
                    sums[a] += 2 ** -c['cost']
                best[d['id']] = int(bool(sums) and memo[max(sums, key=sums.get)])
                size.append(len(d['candidates'])); work.append(d['work'])
        assert best.keys() == asked.keys(), '候補の無い問題があります'
        rate = lambda k: '{:.1f} ±{:.1f}'.format(*mean({i: int(first.get(i, 1 << 30) < k) for i in asked}, context))
        print(os.path.basename(path), len(asked), round(sum(size) / len(size)), round(sum(work) / len(work)), *map(rate, KS), '{:.1f} ±{:.1f}'.format(*mean(best, context)), sep='\t')


if __name__ == '__main__': main()
