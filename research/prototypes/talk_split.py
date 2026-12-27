"""雑談の段1（research/21 の 21.9）の、学ぶ対話と、返事を選ぶ問題を作る。

    python -I -X utf8 research/prototypes/talk_split.py real-persona-chat-v1.0.0.zip 出力のフォルダ

    learn-s種.jsonl : 学ぶ対話。種で並べ替えた6,400対話。段は先頭の 400・1,600・6,400対話
    learn-all.jsonl : 段2の試作（21.11）が学ぶ対話。開発用と試験の対話を除いた全部。話者は分けていない
    dev.jsonl       : 開発用の問題。どの系の設定も、これだけで選ぶ
    test.jsonl      : 試験の問題。設定を research/21 に記録した後に、1回だけ測る

話者で分ける。2人とも同じ組に入った対話だけを使うので、開発用と試験の話者は、学ぶ対話に一度も出ない。
問題は、対話の途中までを見せ、次の返事を10個から選ばせる。混ぜる9個の取り方で2種類ある。
    other : 別の対話の返事（話題が合うかを見る）
    same  : 同じ対話の、同じ話者の、もっと後の返事（流れが読めるかを見る）
"""
import collections, json, os, sys, unicodedata, zipfile
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m2_pilot import Rng  # noqa: E402

SHARES, LEAST = (.70, .12), (6400, 200, 400)  # 話者の割合（学ぶ・開発）と、要る対話の数
SEEDS, EACH, OTHERS = (1, 2, 3), 5, 9  # 1対話から作る問題の数（種類ごと）、混ぜる返事の数
START = 2  # 最初の2発話（挨拶）は問題にしない


def load(path):
    z = zipfile.ZipFile(path)
    names = sorted(n for n in z.namelist() if '/dialogues/' in n and n.endswith('.json'))
    for d in (json.loads(z.read(n)) for n in names):
        who = [u['interlocutor_id'] for u in d['utterances']]
        assert all(a != b for a, b in zip(who, who[1:])) and len(set(who)) == 2
        yield {'id': d['dialogue_id'], 'who': who[:2], 'text': [u['text'] for u in d['utterances']]}


def parts(talks):
    """必要な対話の数を満たす、最初の種での分け方"""
    people = sorted({w for t in talks for w in t['who']})
    for seed in range(100):
        order = people[:]
        Rng(seed).shuffle(order)
        a, b = (int(len(order) * s) for s in (SHARES[0], sum(SHARES)))
        group = {w: (i >= a) + (i >= b) for i, w in enumerate(order)}
        out = [[t for t in talks if {group[w] for w in t['who']} == {g}] for g in range(3)]
        if all(len(o) >= n for o, n in zip(out, LEAST)):
            return seed, group, out
    raise SystemExit('分けられません')


def questions(talks, rng):
    below = lambda n: rng.bits() % n
    plain = lambda s: unicodedata.normalize('NFKC', s).strip()
    for t in talks:
        text, n = t['text'], len(t['text'])
        for kind, last in (('other', n - 1), ('same', n - 1 - 2 * OTHERS)):
            spots = list(range(START, last + 1))
            rng.shuffle(spots)
            for at in sorted(spots[:EACH]):
                own, seen, wrong = text[at], {plain(text[at])}, []
                pool = text[at + 2::2] if kind == 'same' else None
                if pool:
                    pool = pool[:]
                    rng.shuffle(pool)
                while len(wrong) < OTHERS and (pool is None or pool):
                    if pool is None:
                        o = talks[below(len(talks))]
                        w = o['text'][START + below(len(o['text']) - START)] if o is not t else own
                    else:
                        w = pool.pop()
                    if plain(w) not in seen:
                        seen.add(plain(w))
                        wrong.append(w)
                if len(wrong) < OTHERS:
                    continue
                answer = below(OTHERS + 1)
                yield {'id': f"{t['id']}:{at}:{kind}", 'kind': kind, 'dialogue': t['id'], 'context': text[:at],
                       'choices': wrong[:answer] + [own] + wrong[answer:], 'answer': answer}


def write(path, rows):
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')


def main():
    talks, to = list(load(sys.argv[1])), sys.argv[2]
    os.makedirs(to, exist_ok=True)
    seed, group, (learn, dev, test) = parts(talks)
    print(f'対話 {len(talks)}、話者 {len(group)}。分ける種 {seed}：話者 {[sum(g == k for g in group.values()) for k in range(3)]}、対話 {len(learn)}・{len(dev)}・{len(test)}')
    for s in SEEDS:
        order = learn[:]
        Rng(100 + s).shuffle(order)
        write(f'{to}/learn-s{s}.jsonl', order[:LEAST[0]])
    held = {t['id'] for t in dev + test}
    rest = [t for t in talks if t['id'] not in held]
    Rng(100).shuffle(rest)
    write(f'{to}/learn-all.jsonl', rest)
    for name, own, s in (('dev', dev, 11), ('test', test, 12)):
        rows = list(questions(own, Rng(s)))
        write(f'{to}/{name}.jsonl', rows)
        print(f"{name}: 問題 {len(rows)} {dict(collections.Counter(r['kind'] for r in rows))}、正解の番号の偏り {[sum(r['answer'] == i for r in rows) for i in range(OTHERS + 1)]}")


if __name__ == '__main__':
    main()
