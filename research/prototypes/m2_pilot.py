"""M2 の試運転（research/20 の 20.6 の5）に使う問題の一覧を作る。

  python -I -X utf8 m2_pilot.py DATA_DIR OUT_DIR

M2 の試験の候補（20.4 の B）は、学習用のうち、まだ試験に使っていない表から取る。どの表になるかは
まだ決まっていない（#10）ので、試運転で正答率を見る問題は、B に入らないことが確かな表からだけ取る。

- 素子を作るときに見た表（training-before300 の表）
- 学び方の調整に使った表（onjel の src/table/trial.rs の tuning：学習用1の表を Rng(7) で並べ替えた先頭2割）
- 開発用（random-split-1-dev、段2と M1 で試験に使った）

これらの表を種 1 で並べ替え、先頭から1,000問に届くまでの表を、学習を止める時点を選ぶ問題（stop.txt）に、
残りを試運転の成績を見る問題（eval.txt）にする。
学ぶ問題の元（pool.txt）は、training.tsv のうち、この2つに入らない表の質問。B の候補も含むが、学ぶだけで、
結果は見ない。出力は、質問の番号を1行に1つ書いたもの（m2_n1.py の TRAIN・TEST・--hold に渡せる）。
stop_tables.txt には、stop の表を1行に1つ書く。M2 の本番で学ぶ問題は、この表から取らない（research/20.10）。
その写しが m2_hold_tables.txt で、同じものが作れるかを確かめる。
"""
import csv
import random
import sys
from pathlib import Path

M = (1 << 64) - 1


class Rng:
    """onjel の src/rng.rs と同じ乱数（同じ種で同じ並べ替えになる）。"""

    def __init__(self, seed):
        self.x = ((seed * 0x9E3779B97F4A7C15) & M) ^ 0x5851F42D4C957F2D
        self.bits()

    def bits(self):
        self.x = (self.x + 0x9E3779B97F4A7C15) & M
        z = self.x
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M
        return z ^ (z >> 31)

    def shuffle(self, xs):
        for i in range(len(xs) - 1, 0, -1):
            j = self.bits() % (i + 1)
            xs[i], xs[j] = xs[j], xs[i]


def rows(path):
    with open(path, encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f, delimiter='\t', quoting=csv.QUOTE_NONE))


def main():
    data, out = Path(sys.argv[1]), Path(sys.argv[2])
    d = data / 'data'
    allq = rows(d / 'training.tsv')
    ctx = {q['id']: q['context'] for q in allq}
    split = lambda name: [q['id'] for q in rows(d / name)]
    own, dev, first = split('random-split-1-train.tsv'), split('random-split-1-dev.tsv'), split('training-before300.tsv')

    names = sorted({ctx[i] for i in own})          # BTreeSet と同じ順（文字コード順）
    Rng(7).shuffle(names)
    tuning = set(names[:len(names) // 5])
    n_tuning = sum(ctx[i] in tuning for i in own)
    prim = {ctx[i] for i in first}
    safe = sorted(tuning | prim | {ctx[i] for i in dev})

    random.Random(1).shuffle(safe)
    size = {t: 0 for t in safe}
    for q in allq:
        if q['context'] in size:
            size[q['context']] += 1
    stop_t, n = set(), 0
    for t in safe:
        if n >= 1000:
            break
        stop_t.add(t); n += size[t]
    eval_t = set(safe) - stop_t
    stop = [q['id'] for q in allq if q['context'] in stop_t]
    ev = [q['id'] for q in allq if q['context'] in eval_t]
    pool = [q['id'] for q in allq if q['context'] not in stop_t | eval_t]

    out.mkdir(parents=True, exist_ok=True)
    for name, ids in (('stop', stop), ('eval', ev), ('pool', pool)):
        (out / f'{name}.txt').write_text('\n'.join(ids) + '\n', encoding='utf-8')
    tables = sorted(stop_t)
    (out / 'stop_tables.txt').write_text('\n'.join(tables) + '\n', encoding='utf-8')
    kept = Path(__file__).with_name('m2_hold_tables.txt')
    if kept.exists() and kept.read_text(encoding='utf-8').split() != tables:
        raise SystemExit(f'{kept.name} と、作った stop の表が違う')
    print(f'調整の表 {len(tuning)}枚（学習用1の {n_tuning}問）、素子作りの表 {len(prim)}枚、開発用の表 {len({ctx[i] for i in dev})}枚')
    print(f'stop {len(stop)}問（表 {len(stop_t)}枚）、eval {len(ev)}問（表 {len(eval_t)}枚）、pool {len(pool)}問')


if __name__ == '__main__':
    main()
