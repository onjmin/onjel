"""「数回の直しで、教えていない似た場面も直るか」の試験を作る（research/21 の 21.12）。

    python -I -X utf8 talk_teach.py real-persona-chat-v1.0.0.zip 出力先 [--show]

返し方：「それは大変ですね」「お仕事大変でしたね」のように、語尾・前置き・綴りの違いを除いた芯が、同じ言葉で終わる短い文の組。
学ぶ対話（学ぶ話者どうし）だけを見て、次の条件をすべて満たすものを、話の中身で決まる度合いの順に並べ、交互に開発用と試験用にする。
    人数：LEAST_PEOPLE 人以上が使い、LEAST_USES 回以上使われた。MOST_USES 回を超えるもの（いいですね、なるほど）は、どこでも使うので除く
    中身：直前の発言の文字2つ組だけから、使う場面かどうかを LEAST_FIT 以上の確かさ（AUC）で当てられる。相づちや質問は落ちる
    くり返しでない：相手の言葉をそのまま返しただけの場合が MOST_ECHO 以下
    数：組ごとの問題と、教える例の候補が、それぞれ LEAST_ASKS 個以上ある
選んだ返し方の文（長さは問わない）を含む返事は、onjel が学ぶ対話では隠す（会話の途中の発言としては見える）。だから、どれも「まだ教わっていない返し方」になる。

出力：
    teach-learn.jsonl : 学ぶ対話（learn-s1 と同じ）。hide は、返事として学んではいけない発言の番号
    teach-dev.jsonl / teach-test.jsonl : 1行目は返し方の一覧、2行目以降は場面（直前の2発言と、人が実際に返した返し方）
        use=teach は教える例（DRAWS 通りの取り方で、返し方ごとに MOST_SHOTS 個）、use=ask は問題
    teach-known.jsonl : 教える例と同じ対話の、隠していない返事。どの手がかりが似た場面を見分けるかを、onjel が学ぶ材料
"""
import bisect, collections, json, math, os, re, sys, unicodedata

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from talk_split import Rng, load, parts, LEAST

LEAST_PEOPLE, LEAST_USES, MOST_USES, LEAST_FIT, MOST_ECHO, LEAST_ASKS = 40, 80, 1200, 0.72, 0.25, 12
SHORT, DRAWS, MOST_SHOTS = 14, 10, 10

SPELL = [('美味し', 'おいし'), ('羨まし', 'うらやまし'), ('面白', 'おもしろ'), ('可愛', 'かわい'), ('格好い', 'かっこい'), ('凄', 'すご'),
         ('良', 'よ'), ('怖', 'こわ'), ('嬉', 'うれ'), ('辛い', 'つらい'), ('懐か', 'なつか'), ('寂し', 'さみし'), ('さびし', 'さみし'),
         ('分か', 'わか'), ('疲れさま', '疲れ様'), ('つかれさま', '疲れ様'), ('素晴ら', 'すばら'), ('有難', 'ありがた'), ('有り難', 'ありがた')]
HEAD = re.compile(r'^(?:それは|それも|これは|とても|とっても|めちゃくちゃ|めちゃ|めっちゃ|本当に|ほんとに|ほんと|本当|なんか|すごく|確かに|たしかに|やっぱり|やはり|私も|僕も|自分も'
                  r'|ちょっと|少し|かなり|結構|けっこう|まあ|でも|いやー|うわー|うわ|わー|へー|へえ|えー|えっ|おー|おお|あー|ああ|はい|そうですね|なんと|もう|また)+')
TAIL = re.compile(r'(?:です|でした|ます|ました|でしょう|だ|だった|よね|ね|よ|な|か|ー|〜|笑|w|けど)+$')
EDGE = re.compile(r'(?<=[。!?♪…\n])')


def core(sentence):
    for a, b in SPELL:
        sentence = sentence.replace(a, b)
    return TAIL.sub('', HEAD.sub('', sentence))


def sentences(text):
    return [x for x in (re.sub(r'[^\w]', '', p) for p in EDGE.split(unicodedata.normalize('NFKC', text))) if x]


def cores(text):
    """返事の初めの2文のうち、短い文の芯"""
    return [core(x) for x in sentences(text)[:2] if len(x) <= SHORT]


def kind(sentence, names):
    """芯がその言葉で終わる返し方。いくつもあれば、いちばん長いもの"""
    c = core(sentence)
    return max((n for n in names if c.endswith(n)), key=len, default=None)


def kinds_in(text, names, most):
    return {k for x in sentences(text)[:2 if most else None] if len(x) <= (most or 999) for k in [kind(x, names)] if k}


def grams(text):
    text = unicodedata.normalize('NFKC', text)
    return {text[i:i + 2] for i in range(len(text) - 1)}


def fit(data, name, half):
    """直前の発言の文字2つ組から、この返し方を使う場面かどうかを当てる確かさ。半分の話者で数え、残りの話者で確かめる"""
    know, rest = [d for d in data if d[0] in half], [d for d in data if d[0] not in half]
    base, n = collections.Counter(g for d in know for g in d[1]), len(know)
    pos = [d for d in know if name in d[2]]
    seen = collections.Counter(g for d in pos for g in d[1])
    w = {g: math.log((k + 20 * base[g] / n) / (len(pos) + 20) / (base[g] / n)) for g, k in seen.items() if k >= 2}
    score = lambda d: sum(w.get(g, 0) for g in d[1]) / math.sqrt(len(d[1]) + 1)
    yes, no = [score(d) for d in rest if name in d[2]], sorted(score(d) for d in rest[::12] if name not in d[2])
    return sum((bisect.bisect_left(no, x) + bisect.bisect_right(no, x)) / 2 for x in yes) / max(len(yes), 1) / len(no)


def choose(learn):
    data, who, uses, forms, echo = [], collections.defaultdict(set), collections.Counter(), collections.defaultdict(collections.Counter), collections.Counter()
    for t in learn:
        for i in range(2, len(t['text'])):
            found, before = set(cores(t['text'][i])), core(re.sub(r'[^\w]', '', unicodedata.normalize('NFKC', t['text'][i - 1])))
            person = t['who'][i % 2]
            for c in found:
                who[c].add(person), uses.update([c]), echo.update([c] if c[:3] in before else [])
            for x in sentences(t['text'][i])[:2]:
                if len(x) <= SHORT:
                    forms[core(x)][x] += 1
            data.append((person, grams(t['text'][i - 1]), found))
    people = sorted({d[0] for d in data})
    Rng(200).shuffle(people)
    half = set(people[:len(people) // 2])
    some = [c for c in who if len(c) >= 2 and len(who[c]) >= LEAST_PEOPLE and LEAST_USES <= uses[c] <= MOST_USES and echo[c] <= MOST_ECHO * uses[c]]
    ranked = sorted(((fit(data, c, half), c) for c in some), reverse=True)
    return [dict(name=c, say=forms[c].most_common(1)[0][0], fit=round(f, 3), people=len(who[c]), uses=uses[c], echo=round(echo[c] / uses[c], 2)) for f, c in ranked if f >= LEAST_FIT]


def main():
    talks, to = list(load(sys.argv[1])), sys.argv[2]
    _, group, (learn, dev, test) = parts(talks)
    order = learn[:]
    Rng(101).shuffle(order)
    order = order[:LEAST[0]]
    kinds = choose(order)
    if '--show' in sys.argv:
        for k in kinds:
            print(k)
    names = [k['name'] for k in kinds]

    with open(f'{to}/teach-learn.jsonl', 'w', encoding='utf-8', newline='\n') as f:
        lost = total = 0
        for t in order:
            hide = [i for i in range(len(t['text'])) if kinds_in(t['text'][i], names, None)]
            lost, total = lost + len(hide), total + len(t['text'])
            f.write(json.dumps({**t, 'hide': hide}, ensure_ascii=False) + '\n')
    print(f'返し方 {len(kinds)}、隠した発言 {lost}/{total}（{lost / total:.1%}）')
    pair = lambda t: tuple(sorted(group[w] for w in t['who']))
    pools = collections.defaultdict(list)
    for t in talks:
        pools[pair(t)].append(t)
    print('話者の組ごとの対話', {k: len(v) for k, v in sorted(pools.items())})
    mixed = pools[(0, 1)]
    taught = [(t, None) for t in mixed if t['id'] % 2 == 0]
    asks = {'dev': [(t, None) for t in dev] + [(t, 1) for t in mixed if t['id'] % 2], 'test': [(t, None) for t in test] + [(t, 2) for t in pools[(1, 2)]]}

    def scenes(pool):
        """直前の2発言と、人が実際に返した返し方。2つ以上の返し方が混ざった返事は除く"""
        for t, only in pool:
            for i in range(2, len(t['text'])):
                found = kinds_in(t['text'][i], names, SHORT)
                if len(found) == 1 and (only is None or group[t['who'][i % 2]] == only):
                    yield dict(talk=t['id'], at=i, said=t['text'][i - 2:i], kind=found.pop(), real=t['text'][i])

    pool = {name: list(scenes(some)) for name, some in (('teach', taught), *asks.items())}
    with open(f'{to}/teach-known.jsonl', 'w', encoding='utf-8', newline='\n') as f:
        for t, _ in taught:
            for i in range(2, len(t['text'])):
                if not kinds_in(t['text'][i], names, None):
                    f.write(json.dumps(dict(talk=t['id'], at=i, said=t['text'][i - 2:i], who=t['who'][i % 2], real=t['text'][i]), ensure_ascii=False) + '\n')
    for turn, name in enumerate(('dev', 'test')):
        enough = lambda k: all(sum(s['kind'] == k['name'] for s in pool[p]) >= LEAST_ASKS for p in ('teach', name))
        some = [k for k in kinds[turn::2] if enough(k)]
        own = [k['name'] for k in some]
        teach, ask = ([dict(s, kind=own.index(s['kind'])) for s in pool[p] if s['kind'] in own] for p in ('teach', name))
        rows, rng = [], Rng(300 if name == 'dev' else 301)
        for draw in range(DRAWS):
            for k in range(len(own)):
                own_scenes = [s for s in teach if s['kind'] == k]
                rng.shuffle(own_scenes)
                rows += [dict(use='teach', draw=draw, **s) for s in own_scenes[:MOST_SHOTS]]
        with open(f'{to}/teach-{name}.jsonl', 'w', encoding='utf-8', newline='\n') as f:
            f.write(json.dumps(dict(kinds=some), ensure_ascii=False) + '\n')
            for r in rows + [dict(use='ask', **s) for s in ask]:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')
        count = collections.Counter(s['kind'] for s in ask)
        print(f'{name}: 問題 {len(ask)}、教える例の候補 {len(teach)}\n  ' + '\n  '.join(f"{k['say']}（{k['name']}） 問題{count[i]} 教える候補{sum(s['kind'] == i for s in teach)}" for i, k in enumerate(some)))


if __name__ == '__main__':
    main()
