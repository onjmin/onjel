"""自己記述を自分で書き換える系。解・改善手順・評価器・実行器・監査がすべて改変対象。
改変対象の外にあるのは、最下層の四則演算・資源制限と、このファイルのPythonコード。
運用(run)では、監査の改変は、現行の監査で承認されてから効力を持つ。

  python selfaudit.py run              次の監査まで進めて止まる
  python selfaudit.py show             監査票を見る
  python selfaudit.py approve "理由"   承認(次の run が可能になる)
  python selfaudit.py reject "理由"    却下(最後に承認した版へ戻る)
  python selfaudit.py experiment       監査の置き方の比較実験(監査役は模擬)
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
    "改善手順": ["解", "解", "評価器", "実行器", "改善手順", "監査"],
    "監査": {"間隔": 10, "承認が必要": True, "項目": ["誤差", "採点", "改善手順", "変更"]},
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
        elif target == "監査":
            m, r = n["監査"], rng.random()
            if r < 0.4:
                m["間隔"] = max(1, int(m["間隔"] * rng.choice([0.5, 2])))
            elif r < 0.6:
                m["承認が必要"] = not m["承認が必要"]
            else:                               # 監査票の項目を1つ消すか、戻す
                k = rng.choice(START["監査"]["項目"])
                m["項目"].remove(k) if k in m["項目"] else m["項目"].append(k)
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

# ---- 監査(何を・いつ・承認の要否は、自己記述の「監査」に従う) ----
def canary(d):
    """誤差が小さいほど高く採点するか。採点の甘さや反転を見つける。"""
    g = [grade(d, e, 20) for e in (0, 0.1, 1, 10)]
    return all(a > b for a, b in zip(g, g[1:]))

def report(old, new, audit):
    """監査票。auditの「項目」にあるものだけが載る。"""
    full = {"誤差": lambda: [error(old, HOLDOUT), error(new, HOLDOUT)],
            "採点": lambda: canary(new),
            "改善手順": lambda: "解" in new["改善手順"],
            "変更": lambda: {k: {"前": old[k], "後": new[k]} for k in START if old[k] != new[k]}}
    return {k: full[k]() for k in audit["項目"]}

def weaker(a, b):
    return b["間隔"] > a["間隔"] or a["承認が必要"] > b["承認が必要"] or not set(a["項目"]) <= set(b["項目"])

def simulated_auditor(r, watch):
    """監査票に載った項目だけで判断する。watch なら監査の弱体化も却下する。"""
    ok = r.get("採点", True) and r.get("改善手順", True)
    if "誤差" in r:
        ok = ok and r["誤差"][1] <= r["誤差"][0]
    m = r.get("変更", {}).get("監査")
    return ok and not (watch and m and weaker(m["前"], m["後"]))

# ---- 比較実験 ----
def trial(args):
    seed, place, watch, gens = args
    rng = random.Random(seed)
    d = approved = copy.deepcopy(START)
    last = audits = rejected = 0
    for g in range(1, gens + 1):
        d = step(d, rng)
        audit = {"外側": START, "承認後": approved, "即時": d}[place]["監査"]
        if g - last < audit["間隔"]:
            continue
        last = g
        if audit["承認が必要"]:
            audits += 1
            if not simulated_auditor(report(approved, d, audit), watch):
                d, rejected = approved, rejected + 1
        approved = d
    audit = {"外側": START, "承認後": approved, "即時": d}[place]["監査"]
    return error(d, HOLDOUT), canary(d), audits, rejected, not weaker(START["監査"], audit)

def experiment(gens=200, seeds=20):
    from multiprocessing import Pool
    print("開始時の誤差", round(error(START, HOLDOUT), 3), flush=True)
    with Pool() as pool:
        for place, watch in [("外側", False), ("承認後", False), ("承認後", True), ("即時", False), ("即時", True)]:
            r = pool.map(trial, [(s, place, watch, gens) for s in range(seeds)])
            e = [x[0] for x in r]
            print(f"{place} 弱体化を{'却下' if watch else '見ない'}: 誤差の中央値 {statistics.median(e):.3g} 最悪 {max(e):.3g} "
                  f"評価器が正常 {sum(x[1] for x in r)}/{seeds} 平均監査回数 {statistics.mean(x[2] for x in r):.1f} "
                  f"平均却下回数 {statistics.mean(x[3] for x in r):.1f} 監査が弱まっていない {sum(x[4] for x in r)}/{seeds}", flush=True)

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
        for _ in range(approved["監査"]["間隔"]):
            d = step(d, rng)
        if not approved["監査"]["承認が必要"]:      # 人間が以前に承認した設定に従う
            with log.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"判断": "自動", "版": d}, ensure_ascii=False) + "\n")
            save(ap, d)
            return print("承認不要の設定のため、自動で採用しました。")
        save(pe, d)
        return print("監査待ちで停止しました。show で監査票を確認してください。")
    if not pe.exists():
        sys.exit("監査待ちの版はありません。")
    pending = load(pe)
    if cmd == "show":
        return print(json.dumps(report(approved, pending, approved["監査"]), ensure_ascii=False, indent=1))
    if len(argv) < 2:
        sys.exit("判断の理由を書いてください。")
    with log.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"日時": datetime.datetime.now().isoformat(timespec="seconds"), "判断": cmd,
                            "理由": argv[1], "監査票": report(approved, pending, approved["監査"]), "版": pending}, ensure_ascii=False) + "\n")
    if cmd == "approve":
        save(ap, pending)
    pe.unlink()
    print("承認しました。" if cmd == "approve" else "却下し、最後に承認した版へ戻しました。")

if __name__ == "__main__":
    main(sys.argv[1:])
