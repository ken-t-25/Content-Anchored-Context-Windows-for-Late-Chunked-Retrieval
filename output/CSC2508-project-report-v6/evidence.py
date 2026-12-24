"""Reconstruct the original CSC2508 tables in memory and verify their bundled copies."""
from pathlib import Path
import csv, io, json, zipfile, math, hashlib, statistics
if not __debug__:
    raise RuntimeError("Run this evidence check with Python assertions enabled.")
D = Path(__file__).resolve().parent
BASE = D.parents[1]
DATA = BASE/'results/research-integration'
dirs = ['mldr-development/colab-final-20261206', 'mldr-held-out/phase1-20261215',
        'mldr-held-out/phase2-20261215', 'mldr-held-out/phase3-20261216',
        'mldr-resynchronization/phase4-20261216','anchor-research-20261216','anchor-followup-20261216']
P=[DATA/x for x in dirs]
checks={}
def inp(path):
    checks[path.relative_to(BASE).as_posix()]=hashlib.sha256(path.read_bytes()).hexdigest()
    return path
def rows(i,path):
    with inp(P[i]/path).open(encoding='utf-8-sig',newline='') as t:
        return list(csv.DictReader(t))
def obtain(i,path):return json.loads(inp(P[i]/path).read_bytes())
def one(rows,**args):
    match=[r for r in rows if all(r[k]==str(v) for k,v in args.items())]
    assert len(match)==1,args
    return match[0]
def close(left,right,eps=1e-10):
    assert abs(float(left)-float(right))<eps,(left,right)
def write(name,tab):
    f=io.StringIO()
    w=csv.DictWriter(f,list(tab[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(tab)
    assert (D/name).read_text(encoding='utf8')==f.getvalue(),name
sf=json.loads(inp(BASE/'benchmarks/scifact-content-anchored/comparison.json').read_bytes())
assert sf['config']['documents']==5183 and sf['config']['queries']==300
assert [sf['sizes'][str(k)]['chunks'] for k in (256,128,64)]==[9356,16193,29726]
assert round(sf['sizes']['256']['methods']['late']['ndcg@10'],4)==.6578
assert round(sf['sizes']['256']['methods']['naive']['ndcg@10'],4)==.6418
fr=obtain(0,'frozen-overall.json')
dev=fr['development_selection']['selected']
assert len(dev)==7
assert all(fr['policy_configs'][k]==v['policy_config'] for k,v in dev.items())
all_vars=sorted((P[0]/'variants').glob('*/result.json'))
assert len(all_vars)==27
devdata=[]
dev_ids=None
for path in all_vars:
    it=json.loads(inp(path).read_bytes())
    assert it['status']=='complete' and it['chunks']==219987 and len(it['per_query'])==8606
    assert it['fingerprints']==fr['development_fingerprints']
    if dev_ids is None:
        dev_ids=set(it['per_query'])
    assert set(it['per_query'])==dev_ids
    for metric in ('ndcg@10','recall@10'):
        close(statistics.mean(a[metric] for a in it['per_query'].values()),it[metric])
    devdata.append({k:it[k] for k in ('variant_id','ndcg@10','recall@10','input_tokens')})
write('development.csv',devdata)
metrics=rows(1,'metrics.csv')
observed=rows(1,'per_query.csv')
assert len(observed)==1500 and len(metrics)==15
assert len({r['chunk_fingerprint'] for r in metrics})==len({r['query_vectors_sha256'] for r in metrics})==1
gold={}
for m in metrics:
    a=m['variant_id']
    u=[r for r in observed if r['variant_id']==a]
    assert len({r['query_id'] for r in u})==len(u)==100
    assert int(m['chunks'])==1536
    for r in u:
        assert gold.setdefault(r['query_id'],(r['source_doc_id'],r['positive_chunk']))==(r['source_doc_id'],r['positive_chunk'])
        top=[r['rank_'+str(i)] for i in range(1,11)]
        assert all(top) and len(set(top))==10
        hit=r['positive_chunk'] in top
        rank=top.index(r['positive_chunk'])+1 if hit else 0
        assert (rank==1)==(r['positive_rank_at_10']=='1')
        close(r['ndcg@10'],1/math.log2(1+rank) if hit else 0)
        close(r['recall@10'],int(hit))
    for k in ('ndcg@10','recall@10'):close(statistics.mean(float(r[k]) for r in u),m[k])
    close(sum(r['positive_rank_at_10']=='1' for r in u)/100,m['chunk_hit_at_1'])
assert len(gold)==len(set(d for d,c in gold.values()))==100
quality=rows(1,'bootstrap.csv')
qc=one(quality,profile='overall',metric='ndcg@10')
assert qc['noninferiority_established']=='False'
assert float(qc['lower_95'])<-.02<float(qc['upper_95'])
ev=rows(2,'tables/events.csv')
cost=rows(2,'tables/metrics.csv')
cb=rows(2,'tables/bootstrap.csv')
audit=obtain(2,'tables/verification.json')
assert len(ev)==audit['verified_events']==31500 and audit['warmed_trials']==63000
for k,v in audit['table_digests'].items():
    assert hashlib.sha256(inp(P[2]/'tables'/k).read_bytes()).hexdigest()==v,k
noops=[t for t in ev if t['operation'].startswith('noop')]
assert len(noops)==13500 and all(all(int(t[k])==0 for k in ('refreshed_input_tokens','rewritten_vectors','removed_vectors','encoder_calls')) for t in noops)
close(max(float(t['max_rebuild_error']) for t in ev),audit['max_rebuild_error'])
record=[]
for m in metrics:
    if m['primary']!='True':continue
    key,entry=next((k,e) for k,e in dev.items() if e['variant_id']==m['variant_id'])
    src=one(devdata,variant_id=entry['variant_id'])
    close(src['ndcg@10'],entry['ndcg@10'])
    branch=one(cost,profile='overall',method=key,position='all',operation='body')
    orig=[r for r in ev if r['variant_id']==entry['variant_id'] and r['operation'] in ('replace','insert','delete')]
    assert len(orig)==900 and len({(r['doc_id'],r['operation'],r['position']) for r in orig})==900
    for k in ('refreshed_input_tokens','encoder_calls','rewritten_vectors','removed_vectors'):
        close(sum(int(r[k]) for r in orig),branch[k])
    close(statistics.mean(float(r['total_ms']) for r in orig),branch['mean_total_ms'])
    record.append(dict(method=m['method'],config=m['variant_id'],development_ndcg=src['ndcg@10'],
        test_ndcg=m['ndcg@10'],test_recall=m['recall@10'],test_hit1=m['chunk_hit_at_1'],
        initial_s=m['encode_seconds'],tokens_per_edit=branch['mean_refreshed_input_tokens'],
        writes_per_edit=branch['mean_rewritten_vectors'],calls_for_900=branch['encoder_calls'],
        mean_ms=branch['mean_total_ms'],p95_ms=branch['p95_ms']))
assert len(record)==7
write('primary.csv',record)
left=one(record,method='Content-Anchored')
right=one(record,method='Long Late')
close(float(left['test_ndcg'])-float(right['test_ndcg']),qc['delta_a_minus_b'])
for label,metric in [('tokens_per_edit','refreshed_input_tokens'),('writes_per_edit','rewritten_vectors'),('mean_ms','total_ms'),('calls_for_900','encoder_calls')]:
    x=one(cb,profile='overall',baseline='long_late',metric=metric)
    close((1-float(left[label])/float(right[label]))*100,x['relative_saving_pct'])
paired=rows(3,'tables/paired.csv')
replay=[one(paired,cap=4096,control_arm='replay',metric='refreshed_input_tokens',segment=a) for a in ('replace','insert','delete','body')]
assert round(float(replay[-1]['saving_pct']),1)==20.6
census=rows(4,'tables/census.csv')
for cap in (1024,2048,4096):
    mark=one(census,cap=cap,segment='observable')
    assert int(mark['edits'])==int(mark['synchronized'])==143042
assert one(census,cap=4096,segment='all')['synchronized']=='144682'
for i,n in ((3,'tables/comparison.csv'),(4,'tables/deletion_controls.csv'),(4,'tables/updates.csv'),
            (4,'tables/contrasts.csv'),(5,'09-validation/means.csv'),(5,'09-validation/cosine.csv'),
            (6,'14-retrieval/agreement.csv'),(6,'14-retrieval/paired.csv'),(6,'16-replication/archive_summary.csv'),
            (6,'17-neighbors/paired.csv'),(6,'18-access/means.csv'),(6,'19-falsification/factorial.csv')):
    assert rows(i,n)
lex=rows(6,'17-neighbors/scores.csv')
for method,name in [('independent','Independent'),('text','Content-Anchored'),('full','Full Late'),('local','Local Contextual')]:
    part=[x for x in lex if x['scope']=='all' and x['arm']==method]
    assert sum(int(r['n']) for r in part)==8606
    close(sum(int(r['n'])*float(r['ndcg']) for r in part)/8606,one(record,method=name)['development_ndcg'])
with zipfile.ZipFile(inp(next(P[4].glob('mldr-p4-060*.zip')))) as z:
    example=json.loads(z.read('p4-results/documents/018.json'))
assert example['doc_id']=='4350'
arms=example['arms']
example_rows=[arms['anchored']['noop'],arms['anchored']['early/insert'],arms['replay']['early/insert']]
assert [r['ends'] for r in example_rows]==[[3,8,1,1],[4,8,1,1],[3,8,1,2]]
assert [r['rewritten_vectors'] for r in example_rows]==[0,4,14]
write('source-digests.csv',[dict(path=k,sha256=v) for k,v in sorted(checks.items())])
plot_data={'example':[dict(ends=r['ends'],writes=r['rewritten_vectors']) for r in example_rows],
           'quality':[one(quality,profile=k,metric='ndcg@10') for k in ('overall','cap2048','cap1024')],
           'edits':replay}
assert json.loads((D/'figure-values.json').read_bytes())==plot_data
print('Validated inputs',len(checks),'files.',len(observed),'rankings and',len(ev),'edit records.')
