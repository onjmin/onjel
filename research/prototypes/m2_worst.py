"""M2 の判定が、相手（N2）の一覧の抜けに左右されないかを、最も厳しく見積もって確かめる（research/20.14）。合否には使わない。

    python -I -X utf8 research/prototypes/m2_worst.py data/wtq/v1.0.2 data/m2/test.jsonl data/m2/onjel-test 候補.jsonl 400=N2の答え 1600=N2の答え 6400=N2の答え

N2 は、経験なしの順に並べた一覧（`onjel experiment candidates --ways 1024` の出力）から手順を選ぶ。onjel だけが正解し、その手順が
一覧に無かった問題を、すべて N2 も正解だったとみなして、差の95%の幅を出し直す。下限が0を超えれば、答えるときの抜けだけでは、
結果は変わらない。N2 が学ぶときに、抜けた手順から学べなかった影響は含まない。N2 の答えの書き方は m2_judge.py と同じ。
"""
import json, os, re, sys
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wtq_lm import official  # noqa: E402
from wtq_m1 import lines, mean  # noqa: E402

SEEDS = (1, 2, 3)


def main():
    data, asked, folder, ways, *stages = sys.argv[1:]
    E, asked = official(data), lines(asked)
    context = {i: q['context'] for i, q in asked.items()}
    gold = {i: E.to_value_list(q['answer'], q['canon']) for i, q in asked.items()}
    stages = {int(a.split('=', 1)[0]): a.split('=', 1)[1] for a in stages}

    def right(path):
        """正解した問題と、その手順（N2 の答えには手順が無いので空）"""
        got = lines(path)
        if got.keys() != asked.keys(): raise SystemExit(f'{path}: 質問が一覧と違います')
        return {i: d.get('program') or '' for i, d in got.items() if d['pred'] and E.check_denotation(gold[i], E.to_value_list(d['pred']))}

    own = {(n, s): right(f'{folder}/{n}-s{s}.jsonl') for n in stages for s in SEEDS}
    other = {(n, s): right(path.format(s)) for n, path in stages.items() for s in SEEDS}
    wanted, listed, seen = {x for d in own.values() for x in d.items()}, set(), set()
    with open(ways, 'rb') as f:
        for line in f:  # 一覧は大きいので、試験の問題の行だけを読む
            i = re.findall(rb'"id":"([^"]+)"', line)[-1].decode()
            if i not in asked: continue
            seen.add(i)
            listed |= {(i, c['text']) for c in json.loads(line)['candidates']} & wanted
    if seen != asked.keys(): raise SystemExit('一覧に無い質問があります')

    print('学ぶ問題', '正解した手順が一覧にある', '抜けで onjel だけが正解', '差', '抜けをすべて N2 の正解とみなした差', '95%の幅', sep='\t')
    for n in stages:
        gone = {s: {x[0] for x in own[n, s].items() if x not in listed} for s in SEEDS}
        plain = {i: sum((i in own[n, s]) - (i in other[n, s]) for s in SEEDS) / len(SEEDS) for i in asked}
        worst = {i: sum((i in own[n, s]) - (i in other[n, s] or i in gone[s]) for s in SEEDS) / len(SEEDS) for i in asked}
        (a, _), (b, h) = mean(plain, context), mean(worst, context)
        have = 1 - sum(map(len, gone.values())) / sum(len(own[n, s]) for s in SEEDS)
        print(n, f'{100 * have:.1f}%', f'{a - b:.2f}ポイント', f'{a:+.1f}', f'{b:+.1f}', f'{b - h:+.2f} 〜 {b + h:+.2f}', sep='\t')


if __name__ == '__main__': main()
