"""Check bundled aggregate inputs. Optionally rebuild the four tables and the interval plot data."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

D = Path(__file__).resolve().parent
E = D/'evidence'
DATASETS = ('mldr-heldout', 'covid-qa')
POLICIES = [('CA+/plain','CA+'),('LL/plain','Long Late'),
            ('CA+/A1','CA+ with A1'),('LL/A1','Long Late with A1'),
            ('CA+/A4','CA+ with A4'),('LL/A4','Long Late with A4')]

def csvrows(name):
    with (E/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def one(name, **filters):
    items=[r for r in tables[name] if all(r[k]==str(v) for k,v in filters.items())]
    assert len(items)==1,(name,filters)
    return items[0]

def close(x,y,tol=1e-10):
    assert abs(float(x)-float(y))<tol,(x,y)

def quality(method,key):
    if method in ('ca','head'):
        return one('r016-metrics',dataset=key,arm=method)
    return one('r018-metrics',dataset=key,method=method,panel='archive')

def check():
    for name in ('insent-original-edits','transfer-jina-edits','transfer-jina'):
        assert len([r for r in tables[name] if r['primary']=='True'])==7
    for panel in ('new','prior'):
        for arm in ('ll','ca','A1'):
            x=[one(f'r{i:03}-{panel}-metrics',method=arm) for i in (12,13,14)]
            assert len({v['n'] for v in x})==1
            for v in x[1:]:close(x[0]['ndcg10'],v['ndcg10'])
    for arm,n in [('head',85822),('A1',708737)]:
        build=lambda m:int(one('r015-build',library='all',method=m)['tokens'])
        assert build(arm)-build('ca')==n
    for arm,val in zip(('ca','head','A1','ll'),(.86972,.87283,.87392,.87451)):
        m=one('r015-metrics',library='joint',source='fresh',method=arm)
        assert m['n']=='1301' and round(float(m['ndcg10']),5)==val
    for name,fix,harm in [('CA+/A1',74,27),('CA+/A4',94,47)]:
        r=one('r017-changes',panel='primary',method=name)
        assert (int(r['n']),int(r['fix']),int(r['break_first']))==(2814,fix,harm)
        s=one('r017-metrics',panel='primary',method=name)
        assert int(s['first'])==2206
    for key,n,edits,save in zip(DATASETS,(100,1111),(900,1035),(47.9,62.1)):
        for arm,label in [('ca','Content-Anchored'),('ll','Long Late')]:
            old=one('insent-original',dataset=key,method=label,query_variant='primary',run='colbert-insent')
            link=one('r016-historical',dataset=key,arm=arm)
            close(old['ndcg@10'],link['v2_ndcg'])
            close(one('r016-metrics',dataset=key,arm=arm)['ndcg10'],link['current_ndcg'])
        for b,arm in [('CA+','A1'),('LL','ll')]:
            close(quality(b+'/plain',key)['ndcg10'],one('r016-metrics',dataset=key,arm=arm)['ndcg10'])
            u=one('r018-updates',dataset=key,base=b,event='all')
            assert int(u['n'])==edits
            assert float(one('r018-spot',dataset=key,base=b)['min_cos'])>.9999996
            for col in ('tokens','writes','warm_ms'):
                close(u[col],one('r016-edits',dataset=key,arm=arm,group='body')[col])
        tokens=lambda a:float(one('r016-edits',dataset=key,arm=a,group='body')['tokens'])
        assert round(100*(1-tokens('A1')/tokens('ll')),1)==save
        assert round(100*(tokens('A1')/tokens('ca')-1),1)==2.3
        for name,_ in POLICIES:
            b,k=name.split('/')
            q=quality(name,key)
            live=one('r018-online-metrics',dataset=key,method=name,panel='live')
            for col in ('ndcg10','recall10','hit1','first','fix','harm'):close(q[col],live[col])
            assert int(q['n'])==n
            close(q['recall10'],quality(b+'/plain',key)['recall10'])
            assert int(one('r018-agreement',dataset=key,method=name)['order_changed'])==0
            t=one('r018-timing',dataset=key,base=b,rule=k)
            assert int(t['n'])==3*n
            close(t['total_ms'],sum(float(t[c+'_ms']) for c in ('encode','search','fetch','finish')))
            if k!='plain':
                sl=one('r018-slots',dataset=key,method=name)
                assert sum(int(sl[c]) for c in ('original_first','first_other_document_with_gold_inside','missing_top10','can_fix_first'))==n
                for col in ('fix','harm'):close(sl[col],q[col])
                close(float(q['first'])-float(quality(b+'/plain',key)['first']),float(sl['fix'])-float(sl['harm']))
    assert sum(int(r['n']) for r in tables['r018-timing'])==21798
    assert sum(int(r['n']) for r in tables['r018-agreement'])==7266

def render():
    def emit(name,lines):
        put('tables/'+name+'.tex','\n'.join(lines)+'\n')
    def line(label,cells):
        return ' & '.join([label,*cells])+r'\\'
    qr=[]
    combined=[]
    for j,(name,label) in enumerate([('ca','Original anchors'),('head','First-only repair'),*POLICIES]):
        if j in (2,4,6):
            qr.append(r'\midrule')
            combined.append(r'\midrule')
        c=[]
        for key in DATASETS:
            r=quality(name,key)
            c+=[f"{float(r['ndcg10']):.5f}",f"{float(r['recall10']):.4f}",r['first']]
        qr.append(line(label,c))
        cells=[]
        for i,key in enumerate(DATASETS):
            cells.extend(c[3*i:3*i+3])
            if j < 2:
                cells.extend([r'\textemdash']*3)
            else:
                base,rule=name.split('/')
                t=one('r018-timing',dataset=key,base=base,rule=rule)
                cells.extend(f"{float(t[k]):.{p}f}" for k,p in [('fetch_ms',3),('total_ms',2),('p95_ms',2)])
        combined.append(line(label,cells))
    emit('matched',combined)
    emit('quality',qr)
    timing=[]
    for j,(name,label) in enumerate(POLICIES):
        if j in (2,4):timing.append(r'\midrule')
        base,rule=name.split('/')
        c=[]
        for key in DATASETS:
            t=one('r018-timing',dataset=key,base=base,rule=rule)
            c+=[f"{float(t[field]):.{p}f}" for field,p in [('fetch_ms',3),('total_ms',2),('p95_ms',2)]]
        timing.append(line(label,c))
    emit('latency',timing)
    work=[]
    for arm,label in [('ca','Original anchors'),('head','First-only repair'),('A1','CA+'),('ll','Long Late')]:
        c=[]
        for key in DATASETS:
            r=one('r016-edits',dataset=key,arm=arm,group='body')
            c+=[f"{float(r['tokens']):,.1f}",f"{float(r['writes']):.2f}",f"{float(r['warm_ms']):.2f}"]
        work.append(line(label,c))
    emit('refresh',work)
    paired=[]
    for name,a,b in [('CA+ gain with A1','CA+/A1','CA+/plain'),
                     ('LL gain with A1','LL/A1','LL/plain'),
                     ('CA+ minus LL','CA+/plain','LL/plain'),
                     ('Both with A1','CA+/A1','LL/A1'),
                     ('Both with A4','CA+/A4','LL/A4')]:
        row={'contrast':name}
        for key in DATASETS:
            d=one('r018-paired',dataset=key,a=a,b=b,kind='paired',metric='ndcg10')
            close(d['delta'],float(quality(a,key)['ndcg10'])-float(quality(b,key)['ndcg10']))
            row[key]=[float(d[x]) for x in ('lo','delta','hi')]
        paired.append(row)
    put('tables/intervals.json',json.dumps(paired,indent=2)+'\n')

def put(name,text):
    file=D/name
    if rebuild:
        file.parent.mkdir(exist_ok=True)
        file.write_bytes(text.encode('utf8'))
    if file.read_bytes().replace(b'\r\n',b'\n')!=text.encode('utf8'):
        raise ValueError('Mismatched generated table '+name)

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks require assertions')
    p=argparse.ArgumentParser()
    p.add_argument('--build',action='store_true',help='Regenerate the four table bodies and interval data.')
    rebuild=p.parse_args().build
    tables={}
    for r in csvrows('inputs'):
        path=E/r['copy']
        assert hashlib.sha256(path.read_bytes()).hexdigest()==r['sha256'],path.name
        tables[path.stem]=csvrows(path.stem)
    code=csvrows('code')
    assert len(tables)==31 and len(code)==4
    for r in code:
        path=D/'methods'/r['copy']
        assert hashlib.sha256(path.read_bytes()).hexdigest()==r['sha256'],path.name
    check()
    render()
    print('Verified',len(tables),'input tables, four method files, four LaTeX tables and paired interval data.')
