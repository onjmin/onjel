"""WikiTableQuestions の学習用の表を、見出し・中身・質問の語から5分野に分ける（段3の測定用）。

配布版にはページの題名もIDも入っていないので、手がかりの語で確かな表だけを先に決め、
残りはそれらに似た語を持つ分野に割り当てる（単純ベイズを数回繰り返す）。
分け方は測定にだけ使い、onjel には渡さない。

    python -X utf8 research/prototypes/wtq_topics.py data/wtq/v1.0.2 data/wtq/topics.tsv
"""
import collections, math, random, re, sys
D, out = sys.argv[1:3]
SEEDS = {
 'スポーツ': 'opponent venue score player team club goals coach league tournament laps driver rider grid points wins losses played championship cup race season match football soccer basketball baseball hockey tennis golf cricket rugby olympics medal medals gold silver bronze athlete swimmer defeated stadium quarterback inning innings touchdown attendance surface runner finish heat lane boxer fight knockout constructor',
 '文化': 'album albums single singles song songs artist label chart film films movie director producer role actor actress episode episodes television tv show genre novel author book books publisher magazine theatre theater musical band lyrics composer starring aired viewers game games platform developer award nominated nominee character voice soundtrack',
 '政治・歴史': 'party election elections elected votes voters president minister governor mayor senator senate parliament candidate candidates office republican democrat democratic incumbent congress constituency seats king queen reign emperor dynasty monarch army navy regiment battle war commander squadron treaty bishop ambassador deputy prince died succession',
 '地理・交通': 'population county district province region city town village municipality area km miles river lake island mountain elevation coordinates station stations line railway railroad route highway road bridge airport tunnel terminus platforms built building buildings floors height lighthouse park census capital street dam canal builder locomotive locomotives',
 'その他': 'species chemical element formula mass atomic planet star galaxy orbit moon satellite spacecraft launch processor cpu memory windows linux software version model models engine horsepower manufacturer aircraft missile weapon caliber rifle vehicle vehicles company companies revenue bank currency stock price students school university degree letter alphabet unicode language languages dialect vowel disease drug gene protein calorie food',
}
seed = {w: k for k, ws in SEEDS.items() for w in ws.split()}
rows = [l.rstrip('\n').split('\t') for l in open(D+'/data/training.tsv', encoding='utf-8')][1:]
asked = collections.defaultdict(list)
for r in rows: asked[r[2]].append(r[1])
words = lambda s: re.findall(r'[a-z]{2,}', s.lower())
docs = {}
for c in sorted(asked):
    L = open(D+'/'+c.replace('.csv', '.tsv'), encoding='utf-8').read().split('\n')
    head = set(words(L[0])); body = set(words(' '.join(L[1:9]))); q = collections.Counter(w for x in asked[c] for w in set(words(x)))
    docs[c] = (head, body, q)
label = {}
for c, (head, body, q) in docs.items():
    s = collections.Counter()
    for w in head: s[seed.get(w)] += 2
    for w, n in q.items(): s[seed.get(w)] += min(n, 3)
    for w in body: s[seed.get(w)] += 0.5
    del s[None]
    top = s.most_common(2) + [('', 0), ('', 0)]
    if top[0][1] >= 4 and top[0][1] >= 2*top[1][1]: label[c] = top[0][0]
first = len(label)
feats = {c: {'h:'+w for w in h} | {'b:'+w for w in b} | {'q:'+w for w in q} for c, (h, b, q) in docs.items()}
fixed = dict(label)
for _ in range(8):
    n = collections.Counter(label.values()); f = {k: collections.Counter() for k in SEEDS}
    for c, k in label.items(): f[k].update(feats[c])
    df = collections.Counter(w for c in label for w in feats[c]); N = len(label)
    use = {w for w, d in df.items() if d >= 4}
    new = {}
    for c in docs:
        if c in fixed: new[c] = fixed[c]; continue
        s = {k: math.log(n[k]/N) + sum(math.log((f[k][w]+0.5*df[w]/N)/(n[k]+0.5)) for w in feats[c] if w in use) for k in SEEDS}
        new[c] = max(s, key=s.get)
    if new == label: break
    label = new
with open(out, 'w', encoding='utf-8', newline='\n') as o:
    for c in sorted(label): o.write(f'{c}\t{label[c]}\n')
t = collections.Counter(label.values()); qn = collections.Counter()
for c, k in label.items(): qn[k] += len(asked[c])
print('語だけで決まった表', first, '/', len(docs)); [print(k, t[k], '枚', qn[k], '問') for k in SEEDS]
if len(sys.argv) > 3:
    pick = random.Random(int(sys.argv[3])).sample(sorted(label), 60)
    for c in pick:
        L = open(D+'/'+c.replace('.csv', '.tsv'), encoding='utf-8').read().split('\n')
        print(label[c], '' if c in fixed else '*', '|', L[0].replace('\t', ', ')[:75], '|', L[1].replace('\t', ', ')[:60], '|', asked[c][0][:80])
