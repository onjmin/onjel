import random, statistics
from selfimp import score, run

START = {"解": [0.0] * 4, "改善手順": [("解を変える", 1.0), ("手順を変える", 1.0)]}

def advance(d, rng, frozen, steps, width=5):   # dの手順だけで先へ進める
    for _ in range(steps):
        d = max([d] + [run(d, rng, frozen=True) for _ in range(width)], key=score)
    return d

def evolve2(seed, budget, frozen=False, steps=4, cands=4):
    rng = random.Random(seed); best = START; used = 0
    while used < budget:
        # 候補を「今の点数」でなく「その手順で先へ進んだ後の点数」で選ぶ
        pool = [best] + [run(best, rng, frozen) for _ in range(cands)]
        best = max([advance(d, rng, frozen, steps) for d in pool], key=score)
        used += cands + len(pool) * steps * 5
    return best

for budget in (500, 1000, 2000, 6000):
    for frozen in (True, False):
        s = [-score(evolve2(i, budget, frozen)) for i in range(30)]
        print(budget, "手順固定" if frozen else "自己改変", "%.3g" % statistics.median(s), "最悪 %.3g" % max(s))
print(evolve2(0, 2000))
