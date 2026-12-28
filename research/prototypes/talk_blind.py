"""雑談の読み比べ（research/21 の 21.13）。onjel を足した返事と、LLM だけの返事を、どちらか伏せて比べる。

    python -X utf8 talk_blind.py alone モデル 場面.jsonl 直し.jsonl 書き出し先.jsonl [--gpu]   LLM だけの側の返事を作る
    python -X utf8 talk_blind.py sheet 場面.jsonl 直し.jsonl onjel側.jsonl LLM側.jsonl 組.json 対応.json   左右と順番をでたらめに決める（左右は半々）
    python -X utf8 talk_blind.py score 対応.json 答え.json                                    先に決めた線で合否を出す

onjel の側は `onjel experiment talk-say --lent … --dump` で作る。どちらも、行の順は場面と同じで、返事は `reply`。
「組」には、どちらの返事かを書かない。「対応」は、答えがそろうまで見せない。答えは {"組の番号": "左"・"右"・"同じ"}。
"""
import json, math, pathlib, secrets, sys
sys.dont_write_bytecode = True


def read(path):
    return [json.loads(l) for l in open(path, encoding='utf-8')]


def alone(name, scenes, taught, to, gpu):
    """直しを会話の例として見せ、いちばんありそうな返事を書かせる。開発用の場面で、4通りのうちいちばんよかった聞き方"""
    sys.path.insert(0, str(pathlib.Path(__file__).parent))
    from talk_words import ROLE, Words
    words, scenes = Words(name, gpu), read(scenes)
    turns = [{'role': r, 'content': c} for t in read(taught) for r, c in (('user', t['before'][-1]), ('assistant', t['say']))]
    full = [words.chat(ROLE, s['before'], turns) for s in scenes]
    texts = words.all(full, words.chat(ROLE, ['会話'], turns), most=60)
    with open(to, 'w', encoding='utf-8', newline='\n') as f:
        for s, (text, _) in zip(scenes, texts): f.write(json.dumps({'before': s['before'], 'reply': text}, ensure_ascii=False) + '\n')


def sheet(scenes, taught, ours, theirs, to, key):
    scenes, taught, ours, theirs = map(read, (scenes, taught, ours, theirs))
    assert [s['before'] for s in scenes] == [r['before'] for r in ours] == [r['before'] for r in theirs]
    pairs, answer, same, dice = [], {}, [], secrets.SystemRandom()
    for s, a, b in zip(scenes, ours, theirs):
        a, b = a['reply'].strip(), b['reply'].strip()
        if a == b: same.append(s['no'])
        else: pairs.append({'before': s['before'], 'lesson': taught[s['lesson'] - 1] if 'lesson' in s else None, 'left': a, 'right': b, 'no': s['no'], 'own': '左', 'part': s['part']})
    # 「いつも左」のような癖が有利にならないように、ふだんと直しのそれぞれで、左右を半々にする
    for part in {p['part'] for p in pairs}:
        own = [p for p in pairs if p['part'] == part]
        dice.shuffle(own)
        for p in own[:(len(own) + dice.randrange(2)) // 2]: p.update(left=p['right'], right=p['left'], own='右')
    dice.shuffle(pairs)
    for i, p in enumerate(pairs, 1): answer[str(i)] = {k: p.pop(k) for k in ('no', 'own', 'part')}
    json.dump(pairs, open(to, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    parts = {s['no']: s['part'] for s in scenes}
    json.dump({'pairs': answer, 'same': [{'no': n, 'part': parts[n]} for n in same]}, open(key, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(f'見せる組 {len(pairs)}、同じ返事になった組 {len(same)}')


def score(key, answers):
    key, answers = json.load(open(key, encoding='utf-8')), json.load(open(answers, encoding='utf-8'))
    assert set(answers) == set(key['pairs']) and set(answers.values()) <= {'左', '右', '同じ'}, '答えがそろっていません'
    def count(part):
        own = [(k['own'], answers[i]) for i, k in key['pairs'].items() if part in (None, k['part'])]
        even = sum(a == '同じ' for _, a in own) + sum(part in (None, s['part']) for s in key['same'])
        return sum(a == k for k, a in own), sum(a not in (k, '同じ') for k, a in own), even
    luck = lambda win, lose: sum(math.comb(win + lose, k) for k in range(win, win + lose + 1)) / 2 ** (win + lose)
    for part in ('ふだん', '直し', None):
        win, lose, even = count(part)
        print(f"{part or '全体'}\tonjel を足したほう {win}　LLM だけ {lose}　同じくらい {even}\t偶然でこうなる見込み {100 * luck(win, lose):.1f}%")
    (win, lose, _), (more, less, _) = count(None), count('ふだん')
    clear = win > lose and luck(win, lose) < .05
    print('合格' if clear and more >= less else '直しだけに残すかを諮る' if clear else '不合格')


if __name__ == '__main__':
    what, *rest = [a for a in sys.argv[1:] if a != '--gpu']
    {'alone': lambda *x: alone(*x, '--gpu' in sys.argv), 'sheet': sheet, 'score': score}[what](*rest)
