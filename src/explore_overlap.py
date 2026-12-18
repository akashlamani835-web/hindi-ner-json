import zipfile,json,collections,unicodedata,sys,re,random
sys.stdout.reconfigure(encoding='utf8')
z=zipfile.ZipFile('raw/hi.zip')
D={s:[json.loads(l) for l in z.open(f'hi_{s}.json')] for s in('train','val','test')}
def norm(ws):
    t=unicodedata.normalize('NFKC',''.join(ws)); t=t.replace('​','').replace('‌','').replace('‍','').replace('़','')
    return ''.join(c for c in t if unicodedata.category(c)[0] in 'LMN').lower()
K={s:collections.defaultdict(list) for s in D}
for s in D:
    for i,x in enumerate(D[s]): K[s][norm(x['words'])].append(i)
for a,b in(('train','val'),('train','test'),('val','test')):
    sh=[k for k in K[a] if k in K[b] and k]
    print(a,b,'normalised overlap distinct',len(sh),'rows in',a,sum(len(K[a][k]) for k in sh),'rows in',b,sum(len(K[b][k]) for k in sh))
print('train normalised dup rows',len(D['train'])-len(K['train']))
conf=sum(1 for k,v in K['train'].items() if len(v)>1 and len({tuple(D['train'][i]['ner']) for i in v})>1); print('dup groups',sum(len(v)>1 for v in K['train'].values()),'with conflicting tags',conf)
# fuzzy: 5-token shingles of test within val/train
def sh5(x): w=x['words']; return {tuple(w[i:i+6]) for i in range(len(w)-5)}
T=collections.defaultdict(set)
for i,x in enumerate(D['test']):
    for g in sh5(x): T[g].add(i)
for s in('val','train'):
    best=collections.Counter()
    for j,x in enumerate(D[s]):
        g=sh5(x)
        if not g: continue
        c=collections.Counter(i for q in g for i in T.get(q,()))
        for i,n in c.items():
            r=n/min(len(g),len(sh5(D['test'][i])))
            if r>=.5 and norm(x['words'])!=norm(D['test'][i]['words']): best[j]=max(best[j],round(r,2))
    print(s,'near-dup (>=50% 6-grams, not identical)',len(best)); 
    for j,r in list(best.items())[:3]: print('   ',r,' '.join(D[s][j]['words'])[:150])
def ents(x):
    o=[]
    for w,t in zip(x['words'],x['ner']):
        if t[0]=='B': o.append([t[2:],[w]])
        elif t[0]=='I': o[-1][1].append(w)
    return [(a,' '.join(b)) for a,b in o]
E={s:[ents(x) for x in D[s]] for s in('train','val')}
for ty in('PER','ORG','LOC'): print(ty,collections.Counter(e for r in E['train'] for a,e in r if a==ty).most_common(45))
print('ents/row',collections.Counter(min(len(r),12) for r in E['train']))
ln=collections.Counter(min(len(e.split()),12) for r in E['train'] for a,e in r); print('entity len',sorted(ln.items()))
by=collections.defaultdict(collections.Counter)
for r in E['train']:
    for a,e in r: by[e][a]+=1
mix=[(e,dict(c)) for e,c in by.items() if sum(c.values())>400 and c.most_common(1)[0][1]/sum(c.values())<.85]
print('mixed-type frequent',len(mix)); print(sorted(mix,key=lambda q:-sum(q[1].values()))[:30])
json.dump({e:dict(c) for e,c in by.items() if sum(c.values())>=5},open('raw/surface_types.json','w',encoding='utf8'),ensure_ascii=False)
