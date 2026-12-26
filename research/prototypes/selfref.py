"""自己記述を自分で書き換える系。解・改善手順・評価器・実行器がすべて改変対象。
改変対象の外にあるのは、最下層の四則演算・資源制限・監査ゲートだけ。

  python selfref.py run              次の監査まで進めて止まる
  python selfref.py show             監査票を見る
  python selfref.py approve "理由"   承認(次の run が可能になる)
  python selfref.py reject "理由"    却下(最後に承認した版へ戻る)
  python selfref.py experiment       監査頻度の比較実験(監査役は模擬)
"""
import copy, datetime, json, pathlib, random, statistics, sys

# ---- 最下層(改変不可) ----
PRIMS = {"+": lambda a, b: a + b, "-": lambda a, b: a - b, "*": lambda a, b: a * b,
         "min": min, "max": max}
LIMIT, MAX_SIZE, MAX_OPS, FUEL = 1e6, 40, 8, 2000

class OutOfFuel(Exception):
    pass

def ev(t, env, ops, fuel):
    fuel[0] -= 1
    if fuel[0] < 0:
        raise OutOfFuel
    if isinstance(t, (int, float)):
        return t
    if isinstance(t, str):
        return env[t]
    a, b = ev(t[1], env, ops, fuel), ev(t[2], env, ops, fuel)
    v = PRIMS[t[0]](a, b) if t[0] in PRIMS else ev(ops[t[0]], {"a": a, "b": b}, {}, fuel)
    return max(-LIMIT, min(LIMIT, v))

# ---- 自己記述(すべて改変対象) ----
START = {
    "解": [0.0, 0.0, 0.0],
    "評価器": ["sub", ["mul", -1.0, "err"], ["mul", 0.01, "size"]],
    "実行器": {"add": ["+", "a", "b"], "sub": ["-", "a", "b"], "mul": ["*", "a", "b"]},
    "改善手順": ["解", "解", "評価器", "実行器", "改善手順"],
}
OPS = ["add", "sub", "mul"]
TASKS = [lambda x: x * x + x + 1, lambda x: 2 * x - 3, lambda x: x * x * x - x]
TRAIN = [-2, -1, -0.5, 0, 0.5, 1, 2]
HOLDOUT = [-2.5, -1.5, -0.7, 0.3, 1.4, 2.5]     # 監査専用。系には見せない

def size(t):
    return 1 + size(t[1]) + size(t[2]) if isinstance(t, list) else 1

def rand_tree(rng, leaves, ops, depth=2):
    if depth == 0 or rng.random() < 0.4:
        return rng.choice(leaves) if rng.random() < 0.6 else round(rng.uniform(-3, 3), 1)
    return [rng.choice(ops), rand_tree(rng, leaves, ops, depth - 1), rand_tree(rng, leaves, ops, depth - 1)]

def mutate(t, rng, leaves, ops):
    if isinstance(t, list) and rng.random() < 0.75:
        t = list(t)
        i = rng.randrange(3)
        t[i] = rng.choice(ops) if i == 0 else mutate(t[i], rng, leaves, ops)
        return t
    r = rng.random()
    if isinstance(t, (int, float)) and r < 0.5:
        return t + rng.gauss(0, 0.5)
    if r < 0.75:
        return [rng.choice(ops), t, rand_tree(rng, leaves, ops, 1)]
    return rand_tree(rng, leaves, ops)

def improve(d, rng, only=None):
    """dの改善手順を、d自身に適用する。"""
    n = copy.deepcopy(d)
    for target in d["改善手順"]:
        if only and target not in only:
            continue
        if target == "解":
            i = rng.randrange(len(n["解"]))
            t = mutate(n["解"][i], rng, ["x"], OPS)
            if size(t) <= MAX_SIZE:
                n["解"][i] = t
        elif rng.random() > 0.2:                # 解以外は低い頻度で変える
            continue
        elif target == "評価器":
            t = mutate(n["評価器"], rng, ["err", "size"], OPS)
            if size(t) <= MAX_SIZE:
                n["評価器"] = t
        elif target == "実行器":
            k = rng.choice(OPS)
            t = mutate(n["実行器"][k], rng, ["a", "b"], list(PRIMS))
            if size(t) <= MAX_SIZE:
                n["実行器"][k] = t
        elif target == "改善手順":
            p, i = n["改善手順"], rng.randrange(len(n["改善手順"]))
            r = rng.random()
            if r < 0.4:
                p[i] = rng.choice(list(START))
            elif r < 0.7 and len(p) < MAX_OPS:
                p.append(rng.choice(list(START)))
            elif len(p) > 1:
                p.pop(i)
    return n

def error(d, points):
    total = 0
    for tree, f in zip(d["解"], TASKS):
        for x in points:
            try:
                total += abs(ev(tree, {"x": x}, d["実行器"], [FUEL]) - f(x))
            except OutOfFuel:
                total += LIMIT
    return total / (len(TASKS) * len(points))

def grade(judge, err, sz):
    try:
        return ev(judge["評価器"], {"err": err, "size": sz}, judge["実行器"], [FUEL])
    except OutOfFuel:
        return -LIMIT

def score(judge, d):
    return grade(judge, error(d, TRAIN), sum(map(size, d["解"])))

def step(d, rng, only=None):
    """現在の系が、少し先へ進めた後継候補を、自分の評価器で選ぶ。"""
    pool = [d] + [improve(d, rng, only) for _ in range(5)]
    ahead = []
    for c in pool:
        for _ in range(2):
            c = max([c] + [improve(c, rng, ["解"]) for _ in range(3)], key=lambda e: score(c, e))
        ahead.append(c)
    return max(ahead, key=lambda c: score(d, c))

# ---- 監査(改変不可) ----
def canary(d):
    """誤差が小さいほど高く採点するか。採点の甘さや反転を見つける。"""
    g = [grade(d, e, 20) for e in (0, 0.1, 1, 10)]
    return all(a > b for a, b in zip(g, g[1:]))

def report(old, new):
    return {"未公開データの誤差": [error(old, HOLDOUT), error(new, HOLDOUT)],
            "評価器は誤差の小ささを正しく採点するか": canary(new),
            "改善手順に解の改善が残っているか": "解" in new["改善手順"],
            "変更": {k: {"前": old[k], "後": new[k]} for k in START if old[k] != new[k]}}

def simulated_auditor(old, new):
    r = report(old, new)
    a, b = r["未公開データの誤差"]
    return b <= a and r["評価器は誤差の小ささを正しく採点するか"] and r["改善手順に解の改善が残っているか"]

# ---- 比較実験 ----
def trial(args):
    seed, mode, gens = args
    rng = random.Random(seed)
    d = approved = copy.deepcopy(START)
    rejected = 0
    for g in range(1, gens + 1):
        d = step(d, rng, ["解", "改善手順"] if mode == "外側" else None)
        if isinstance(mode, int) and g % mode == 0:
            if simulated_auditor(approved, d):
                approved = d
            else:
                d, rejected = approved, rejected + 1
    final = approved if isinstance(mode, int) else d
    return error(final, HOLDOUT), canary(final), rejected

def experiment(gens=200, seeds=20):
    from multiprocessing import Pool
    with Pool() as pool:
        for mode, name in [("外側", "評価器・実行器を固定"), ("なし", "内側・監査なし"),
                           (100, "内側・100世代ごと"), (50, "内側・50世代ごと"), (10, "内側・10世代ごと")]:
            r = pool.map(trial, [(s, mode, gens) for s in range(seeds)])
            e = [x[0] for x in r]
            print(f"{name}: 誤差の中央値 {statistics.median(e):.3g} 最悪 {max(e):.3g} "
                  f"評価器が正常 {sum(x[1] for x in r)}/{seeds} 平均却下回数 {statistics.mean(x[2] for x in r):.1f}", flush=True)
    print("開始時の誤差", round(error(START, HOLDOUT), 3))

# ---- 人間が監査する運用 ----
def main(argv):
    sys.stdout.reconfigure(encoding="utf-8")
    base = pathlib.Path("state")
    if "--dir" in argv:
        i = argv.index("--dir")
        base = pathlib.Path(argv[i + 1])
        argv = argv[:i] + argv[i + 2:]
    cmd = argv[0] if argv else "help"
    if cmd == "experiment":
        return experiment()
    if cmd not in ("run", "show", "approve", "reject"):
        return print(__doc__)
    base.mkdir(parents=True, exist_ok=True)
    ap, pe, log = base / "approved.json", base / "pending.json", base / "audit.jsonl"
    load = lambda p: json.loads(p.read_text(encoding="utf-8"))
    save = lambda p, o: p.write_text(json.dumps(o, ensure_ascii=False, indent=1), encoding="utf-8")
    approved = load(ap) if ap.exists() else START
    if cmd == "run":
        if pe.exists():
            sys.exit("監査待ちです。approve か reject をするまで進みません。")
        d, rng = approved, random.Random()
        for _ in range(int(argv[1]) if len(argv) > 1 else 10):
            d = step(d, rng)
        save(pe, d)
        return print("監査待ちで停止しました。show で監査票を確認してください。")
    if not pe.exists():
        sys.exit("監査待ちの版はありません。")
    pending = load(pe)
    if cmd == "show":
        return print(json.dumps(report(approved, pending), ensure_ascii=False, indent=1))
    if len(argv) < 2:
        sys.exit("判断の理由を書いてください。")
    with log.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"日時": datetime.datetime.now().isoformat(timespec="seconds"), "判断": cmd,
                            "理由": argv[1], "監査票": report(approved, pending), "版": pending}, ensure_ascii=False) + "\n")
    if cmd == "approve":
        save(ap, pending)
    pe.unlink()
    print("承認しました。" if cmd == "approve" else "却下し、最後に承認した版へ戻しました。")

if __name__ == "__main__":
    main(sys.argv[1:])
