"""onjel が見つけた手順が、たまたま正解になっただけでないかを調べる。

WikiTableQuestions の最初の300問には、人が付けた手順（lambda DCS）がある。それを、中身を入れ替えた
表で実行し、onjel の手順がどの表でも同じ答えを出すなら「正しい手順」とみなす。

    onjel experiment reach --dump reach.jsonl
    python -X utf8 research/prototypes/wtq_gold.py data/wtq/v1.0.2 reach.jsonl
"""
import collections, functools, json, re, sys, types
D,dump=sys.argv[1:3]

def official():
    """配布されている公式の採点（Python 2 用）を、規則を変えずに読み込む。"""
    s=open(D+'/evaluator.py',encoding='utf-8').read()
    s=s.replace('from codecs import open\n','')
    s=s.replace("if not isinstance(x, unicode):\n        x = x.decode('utf8', errors='ignore')","pass")
    s=re.sub(r'\bur"','r"',s); s=re.sub(r"\bur'","r'",s); s=re.sub(r'\bu"""','"""',s)
    s=s.replace('basestring','str').replace('unicode(','str(').replace('(int, long, float)','(int, float)')
    m=types.ModuleType('evaluator'); exec(s[:s.index('def main():')],m.__dict__)
    m.normalize=functools.lru_cache(None)(m.normalize)
    return m
E=official()
un=lambda x:x.replace(r'\n','\n').replace(r'\p','|').replace('\\\\','\\')
def sexp(s,i=0):
    out=[]
    while i<len(s):
        c=s[i]
        if c.isspace(): i+=1
        elif c==';' : i=s.index('\n',i)
        elif c=='#' : i=s.index('\n',i)
        elif c=='(': x,i=sexp(s,i+1); out.append(x)
        elif c==')': return out,i+1
        elif c=='"':
            j=i+1
            while s[j]!='"': j+=2 if s[j]=='\\' else 1
            out.append(('str',s[i+1:j])); i=j+1
        else:
            j=i
            while j<len(s) and not s[j].isspace() and s[j] not in '()': j+=1
            out.append(s[i:j]); i=j
    return out,i
ex={}
for e in sexp(open(D+'/data/annotated-all.examples',encoding='utf-8').read())[0]:
    if e and e[0]=='example':
        d={k[0]:k[1:] for k in e[1:] if isinstance(k,list)}
        ex[d['id'][0]]=d.get('targetFormula',[None])[0]
Cell=collections.namedtuple('Cell','id text num date num2 parts')
class Table:
    def __init__(s,ctx):
        L=open(D+'/'+ctx.replace('csv/','tagged/').replace('-csv/','-tagged/').replace('.csv','.tagged'),encoding='utf-8').read().split('\n')
        h=L[0].split('\t'); s.cols={}; s.g={}; n=-1; s.names={}
        for l in L[1:]:
            if not l: continue
            r=dict(zip(h,l.split('\t'))); i,c=int(r['row']),int(r['col'])
            if i<0: s.names[c]=r['id'].split('.')[-1]; continue
            f=lambda k:(float(r[k].split('|')[0]) if r.get(k) else None)
            dt=None
            if r.get('date'):
                p=r['date'].split('|')[0].split('-'); dt=tuple(int(x) if x.lstrip('x') else -1 for x in p) if len(p)==3 else None
            parts=(r.get('listId') or '').split('|')
            s.g[c,i]=Cell(r['id'].split('.',1)[1] if '.' in r['id'] else r['id'],un(r['content']),f('number'),dt,f('num2'),tuple(x.split('.',1)[-1] for x in parts if x)); n=max(n,i)
        s.n=n+1
    def shuffled(s,o):
        t=object.__new__(Table); t.names=s.names; t.n=s.n; t.n=len(o[0]); t.g={(c,i):s.g[c,o[c][i]] for c in s.names for i in range(t.n)}; return t
class Bad(Exception): pass
class Cond:  # 数や日付の条件
    def __init__(s,f): s.f=f
def atom(x):
    try: return float(x)
    except Exception: return None
class Ev:
    def __init__(s,t,bag=True):
        s.t=t; s.bag=bag; s.byid=collections.defaultdict(list)
        for k,c in t.g.items(): s.byid[c.id].append(c)
    def col(s,name):
        c=[i for i,n in s.t.names.items() if n==name]
        if not c: raise Bad('col '+name)
        return c[0]
    def has(s,S,x):
        if isinstance(S,Cond): return S.f(x)
        if isinstance(x,Cell): return any(isinstance(y,Cell) and y.id==x.id for y in S)
        return x in S
    def cond(s,op,v):
        w=s.ev(v) if not isinstance(v,str) or atom(v) is None else [atom(v)]
        if op=='!=': return Cond(lambda x:not s.has(w,x))
        if len(w)!=1: raise Bad('cond')
        w=w[0]
        def f(x):
            if x is None: return False
            if isinstance(x,tuple) and not isinstance(x,Cell) and isinstance(w,tuple):
                a=[p for p,q in zip(x,w) if p!=-1 and q!=-1]; b=[q for p,q in zip(x,w) if p!=-1 and q!=-1]
            elif isinstance(x,float) and isinstance(w,float): a,b=x,w
            else: return False
            return {'>=':a>=b,'>':a>b,'<':a<b,'<=':a<=b}[op]
        return Cond(f)
    def inter(s,A,B):
        if isinstance(A,Cond) and isinstance(B,Cond): return Cond(lambda x:A.f(x) and B.f(x))
        if isinstance(A,Cond): A,B=B,A
        return [x for x in A if s.has(B,x)]
    def bin(s,b,x,env):  # 関係 b を集合 x に当てる（b の左側を返す）
        if isinstance(b,list):
            if b[0]=='reverse': return s.rev(b[1],x,env)
            if b[0]=='lambda': return s.lam(b,x,env)
            raise Bad('bin')
        m=re.match(r'(!?)(?:fb:row\.row\.|r\.)(.*)',b)
        if m:
            c=s.col(m[2])
            if m[1]: return [s.t.g[c,r] for r in x]
            return [r for r in range(s.t.n) if s.has(x,s.t.g[c,r])]
        if b in('@next','fb:row.row.next'): return [r for r in range(s.t.n) if r+1 in x]
        if b in('@!next','!fb:row.row.next'): return [r+1 for r in x if r+1<s.t.n]
        if b=='@index': return [r for r in range(s.t.n) if s.has(x,float(r))]
        if b=='@!index': return [float(r) for r in x]
        m=re.match(r'@(!?)p\.(num2|num|date|part)$',b)
        if m:
            g={'num':lambda c:[c.num],'num2':lambda c:[c.num2],'date':lambda c:[c.date],'part':lambda c:list(c.parts)}[m[2]]
            if m[1]: return [v for c in x for v in g(c) if v is not None]
            seen={}; 
            for c in s.t.g.values(): seen[c.id]=c
            return [c for c in seen.values() if any(v is not None and s.has(x,v) for v in g(c))]
        raise Bad('rel '+b)
    def lam(s,l,x,env): raise Bad('lambda join')
    def rev(s,l,x,env): raise Bad('rev join')
    def ev(s,e,env=None):
        env=env or {}
        if isinstance(e,tuple): raise Bad('str')
        if isinstance(e,str):
            if atom(e) is not None: return [atom(e)]
            m=re.match(r'(?:c|q|fb:cell|fb:part)\.(.*)',e)
            if m:
                k=m[1]
                if e.startswith(('q.','fb:part')): return [k]
                if k in s.byid: return [s.byid[k][0]]
                k2=[i for i in s.byid if i.split('.')[-1]==k]
                if k2: return [s.byid[k2[0]][0]]
                raise Bad('cell '+e)
            raise Bad('atom '+e)
        h=e[0]
        if h=='@type': return list(range(s.t.n))
        if h=='var': return env[e[1]]
        if h=='mark': raise Bad('mark')
        if h=='number': return [float(e[1])]
        if h=='date': return [tuple(int(x) for x in e[1:4])]
        if h in('>=','>','<','<=','!='): return s.cond(h,e[1])
        if h=='and': return s.inter(s.ev(e[1],env),s.ev(e[2],env))
        if h=='or':
            A,B=s.ev(e[1],env),s.ev(e[2],env)
            if isinstance(A,Cond) or isinstance(B,Cond): raise Bad('or cond')
            return A+[b for b in B if not s.has(A,b)]
        if h=='count': return [float(len(s.uniq(s.ev(e[1],env)) if not s.bag else s.ev(e[1],env)))]
        if h in('sum','avg','max','min'):
            v=s.ev(e[1],env); v=v if s.bag else s.uniq(v)
            if not v or not all(isinstance(x,float) for x in v): raise Bad('agg')
            return [{'sum':sum,'avg':lambda v:sum(v)/len(v),'max':max,'min':min}[h](v)]
        if h in('-','+'):
            a,b=s.uniq(s.ev(e[1],env)),s.uniq(s.ev(e[2],env))
            if len(a)!=1 or len(b)!=1 or not isinstance(a[0],float) or not isinstance(b[0],float): raise Bad('arith')
            return [abs(a[0]-b[0]) if h=='-' else a[0]+b[0]]
        if h in('argmax','argmin'):
            S=s.uniq(s.ev(e[3],env)); f=e[4]; best=[]
            for x in S:
                if f=='@index': v=[float(x)]
                elif isinstance(f,list) and f[0]=='reverse' and f[1][0]=='lambda': v=s.ev(f[1][2],{**env,f[1][1]:[x]})
                elif isinstance(f,list) and f[0]=='reverse': v=s.bin('!'+f[1] if not f[1].startswith('@') else f[1].replace('@','@!'),[x],env)
                else: raise Bad('arg fn')
                v=[y for y in v if isinstance(y,(float,tuple)) and not isinstance(y,Cell)]
                if v: best.append((max(v) if h=='argmax' else min(v),x))
            if not best: return []
            m=(max if h=='argmax' else min)(b[0] for b in best); return [x for v,x in best if v==m]
        if isinstance(h,(str,list)): return s.bin(h,s.ev(e[1],env),env)
        raise Bad('expr')
    def uniq(s,v):
        if isinstance(v,Cond): raise Bad('cond set')
        out=[];seen=set()
        for x in v:
            k=x.id if isinstance(x,Cell) else x
            if k not in seen: seen.add(k); out.append(x)
        return out
def num(x):
    try: return float(x)
    except Exception: return None
def eq(gold,out):  # 表記の違い（7,169 と 7169）は許して、集合として同じか
    G=[]
    for g in gold:
        if isinstance(g,Cell): k=(E.normalize(g.text),g.num if re.fullmatch(r'[\d.,\s$%+-]+',g.text or '') else None)
        elif isinstance(g,float): k=('%g'%g if abs(g-round(g))>1e-6 else str(int(round(g))),g)
        elif isinstance(g,str): k=(g.replace('_',' '),None)
        else: return None
        if k not in G: G.append(k)
    O=[]
    for o in out:
        k=(E.normalize(o),num(o.replace(',','')))
        if k not in O: O.append(k)
    m=lambda g,o:g[0]==o[0] or (g[1] is not None and o[1] is not None and abs(g[1]-o[1])<1e-6)
    return len(G)==len(O) and all(any(m(g,o) for o in O) for g in G)
tg={}
L=open(D+'/tagged/data/training.tagged',encoding='utf-8').read().split('\n'); h=L[0].split('\t')
for l in L[1:301]:
    r=dict(zip(h,l.split('\t'))); tg[r['id']]=E.to_value_list([un(x) for x in r['targetValue'].split('|')],[un(x) for x in r['targetCanon'].split('|')])
st=collections.Counter(); why=collections.Counter(); rows=[]; blind=[]; steps={}
for l in open(dump,encoding='utf-8'):
    d=json.loads(l); f=ex.get(d['id'])
    if f is None: st['手順の注釈なし']+=1; continue
    T=Table(d['context']); ok=None
    for bag in(True,False):
        try:
            g=Ev(T,bag).uniq(Ev(T,bag).ev(f)); s=[x.text if isinstance(x,Cell) else ('%d'%x if isinstance(x,float) and x==int(x) else str(x)) for x in g]
            alt=[str(x.num) if isinstance(x,Cell) else str(x) for x in g]
            if E.check_denotation(tg[d['id']],E.to_value_list(s)) or E.check_denotation(tg[d['id']],E.to_value_list(alt)): ok=bag; break
        except Bad as e: err=str(e).split(' ')[0]
        except Exception as e: err=type(e).__name__
        else: err='答えが合わない'
    if ok is None: st['注釈を実行できない']+=1; why[err]+=1; continue
    G=[]
    for o in d['orders']:
        try:
            t=T.shuffled(o); e=Ev(t,ok); g=e.uniq(e.ev(f)); G.append(g if g and len(g)<=max(3,T.n//2+1) else None)
        except Exception: G.append(None)
    use=[i for i,g in enumerate(G) if g]; kinds={repr([x.id if isinstance(x,Cell) else x for x in G[i]]) for i in use}
    if len(use)<4 or len(kinds)<2: st['入れ替えで見分けられない']+=1; continue
    st['調べられた']+=1
    right=lambda p:all(p['outs'][i] is not None and eq(G[i],p['outs'][i]) for i in use)
    if 'chosen' in d: blind.append((d['id'],bool(d['correct']),bool(d['chosen']) and right(d['chosen'][0])))
    good=[all(p['outs'][i] is not None and eq(G[i],p['outs'][i]) for i in use) for p in d['programs']]
    n1=sum(p['count'] for p in d['programs']); n2=sum(p['count'] for p,g in zip(d['programs'],good) if g)
    steps[d['id']]=next((p.get('steps') for p,g in zip(d['programs'],good) if g),None)
    rows.append((d['id'],d['question'],n1,n2,good.index(True) if any(good) else None,[p['text'] for p in d['programs'][:1]],next((p['text'] for p,g in zip(d['programs'],good) if g),None)))
print(dict(st),dict(why)); n=len(rows)
if blind:
    k=len(blind); a=sum(b[1] for b in blind); g=sum(b[2] for b in blind); b2=sum(b[1] and b[2] for b in blind)
    print(f'正解を見ずに答えた結果：調べた{k}問のうち、答えが正しい {a} ({a/k:.1%})、手順も正しい {b2} ({b2/k:.1%})。答えが正しいもののうち手順も正しい {b2/max(a,1):.1%}（手順だけ正しい {g-b2}）')
hit=[r for r in rows if r[2]]; tr=[r for r in rows if r[3]]
print(f'調べた{n}問：正解に着いた {len(hit)} ({len(hit)/n:.1%})、正しい手順が候補にある {len(tr)} ({len(tr)/n:.1%})、最安の手順が正しい {sum(r[4]==0 for r in rows)} ({sum(r[4]==0 for r in rows)/n:.1%})')
print(f'正解に着いた手順のうち正しいもの {sum(r[3] for r in rows)}/{sum(r[2] for r in rows)}（問ごとの平均 {sum(r[3]/r[2] for r in hit)/len(hit):.1%}）、候補が上限に達した問 {sum(r[2]>=1000 for r in rows)}')
for nm,R in (('見た75問',[r for r in rows if int(r[0][3:])<75]),('見ていない225問',[r for r in rows if int(r[0][3:])>=75])):
    k=len(R); print(f'  {nm}：調べた{k}、正しい手順が候補にある {sum(r[3]>0 for r in R)/k:.1%}、最安の手順が正しい {sum(r[4]==0 for r in R)/k:.1%}')
L=[v for v in steps.values() if v]
if L: print(f'  見つかった正しい手順の長さ：平均 {sum(L)/len(L):.2f}')
if len(sys.argv)>3: json.dump({'steps':steps,'reach':{r[0]:r[3]>0 for r in rows},'answer':{b[0]:b[1] for b in blind},'right':{b[0]:b[1] and b[2] for b in blind}},open(sys.argv[3],'w'))
print('--- 正しい手順が候補に無い問')
for r in rows:
    if not r[3]: print(r[0],r[1][:95],'|',r[2],'|',(r[5] or ['-'])[0][:90])
