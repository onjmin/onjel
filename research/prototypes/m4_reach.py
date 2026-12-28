"""M2 の相手が、手順の一覧の抜けでどれだけ不利だったかを、取り置きの問題で数える（research/22.5）。

    python -I -X utf8 research/prototypes/m4_reach.py data/m2/onjel-hold 候補.jsonl \
        400=出力/l-a-n400-s{}.hold.jsonl 1600=出力/s-a-n1600-s{}.hold.jsonl 6400=出力/m-c-n6400-s{}.hold.jsonl

1. onjel が正解した手順が、経験なしの順に並べた一覧（`onjel experiment candidates --ways 数` の出力）に入っている割合を、手順の
   長さごとに出す。M2 の相手（m2_n2.py）は、この一覧の中から手順を選んだ。長い手順が抜けるなら、長い手順の要る領域では、同じ
   作り方の相手は不利になる。
2. onjel だけが正解し、その手順が一覧に無かった問題の割合を出す。相手が答えるときに、抜けで損をした分は、これを超えない
   （学ぶときに本来の手順が無かった影響は、含まない）。
試験の問題では動かさない。相手の作り方を選ぶことに使うため。
"""
import collections, json, os, sys
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m2_n2 import STEP  # noqa: E402
from m2_onjel import SEEDS, SIZES  # noqa: E402


def rows(path):
    with open(path, encoding='utf-8') as f: yield from map(json.loads, f)


def main():
    folder, path = sys.argv[1:3]
    rivals = {int(a.split('=', 1)[0]): a.split('=', 1)[1] for a in sys.argv[3:]}
    if any('test' in os.path.basename(os.path.normpath(p)) for p in (folder, path, *rivals.values())): raise SystemExit('試験の問題では数えません')
    own = {(n, s): {q['id']: q['program'] if q['correct'] else None for q in rows(f'{folder}/{n}-s{s}.jsonl')} for n in SIZES for s in SEEDS}
    wanted = {(i, p) for d in own.values() for i, p in d.items() if p}
    listed = {(q['id'], c['text']) for q in rows(path) for c in q['candidates'] if (q['id'], c['text']) in wanted}
    for n in SIZES:
        by = collections.defaultdict(list)
        for s in SEEDS:
            for x in own[n, s].items():
                if x[1]: by[len(STEP.findall(x[1]))].append(x in listed)
        print(f'\n学ぶ問題 {n}（種{len(SEEDS)}つの合計）')
        print('手順の長さ', '正解した手順', '一覧にある', sep='\t')
        for size, hit in [*sorted(by.items()), ('計', [x for v in by.values() for x in v])]:
            print(size, len(hit), f'{100 * sum(hit) / len(hit):.1f}%', sep='\t')
        if n in rivals:
            lost = asked = 0
            for s in SEEDS:
                other = {q['id']: q['correct'] for q in rows(rivals[n].format(s))}
                if other.keys() != own[n, s].keys(): raise SystemExit('問題がそろっていません')
                asked += len(other)
                lost += sum(bool(p) and (i, p) not in listed and not other[i] for i, p in own[n, s].items())
            print(f'答えるときの、相手の損の上限\t{lost}/{asked}\t{100 * lost / asked:.2f}ポイント')


if __name__ == '__main__': main()
