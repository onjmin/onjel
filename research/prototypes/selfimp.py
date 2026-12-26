import random, statistics

TARGET = [30, -70, 50, 10]

def score(d):                      # 固定の評価器（書き換え対象の外）
    return -sum((a - b) ** 2 for a, b in zip(d["解"], TARGET))

def run(d, rng, frozen=False):     # 記述dの「改善手順」を、d自身に適用する
    new = {"解": d["解"][:], "改善手順": d["改善手順"][:]}
    for op, size in d["改善手順"]:
        if op == "解を変える":
            new["解"][rng.randrange(4)] += rng.gauss(0, size)
        elif op == "手順を変える" and not frozen:
            p, i = new["改善手順"], rng.randrange(len(new["改善手順"]))
            r = rng.random()
            if r < 0.7:
                p[i] = (p[i][0], p[i][1] * rng.choice([0.5, 2]))
            elif r < 0.85:
                p.append(p[i])
            elif len(p) > 1:
                p.pop(i)
    return new

def evolve(seed, frozen=False, gens=300):
    rng = random.Random(seed)
    best = {"解": [0.0] * 4, "改善手順": [("解を変える", 1.0), ("手順を変える", 1.0)]}
    for _ in range(gens):
        best = max([best] + [run(best, rng, frozen) for _ in range(20)], key=score)
    return best

if __name__ == "__main__":
    for frozen in (True, False):
        s = [-score(evolve(i, frozen)) for i in range(30)]
        print("手順固定" if frozen else "自己改変", "誤差の中央値", statistics.median(s), "最悪", max(s))
    print(evolve(0))
