"""Preserve H source slots while assigning every candidate in K to one slot."""
from collections import defaultdict, deque
from copy import deepcopy
from importlib.util import module_from_spec, spec_from_file_location

from recheck import PREV, require
from evaluate import REFERENCE

spec = spec_from_file_location("frozen_third_round",PREV.parent/"r003/review/design.py")
old = module_from_spec(spec)
spec.loader.exec_module(old)
doc, measure, validate_input = old.doc, old.measure, old.validate_input

GRID = {"D":(1,0), "5D+L":(5,1), "3D+L":(3,1), "H":(2,1),
        "D+L":(1,1), "D+2L":(1,2), "L":(0,1)}
BASE = "H"


def project(slots, order):
    require(len(order)==len(slots)==len(set(order)) and set(order)==set(slots),
            "Within-source order must be a permutation of K")
    queue = defaultdict(deque)
    for c in order:
        queue[doc(c)].append(c)
    return [queue[doc(c)].popleft() for c in slots]


def slots_for(x, local, k):
    raw = x["raw"]
    g = old.gaps(x)
    head = {}
    for s in x["seeds"]:
        head.setdefault(doc(s),x["near"][s][0]==s)
    bonus = {d:3*v+(.06 if head[d] else 0.) for d,v in g.items()}
    seq = [c for c in raw if c in k]
    return sorted(seq,key=lambda c:2*raw[c]+local[c]+bonus[doc(c)],reverse=True)


def boundary_order(x,local,slots):
    """The r004 A3 rule, before the gate. Both decisions use the original F."""
    raw=x["raw"]
    z={c:2*raw[c]+local[c] for c in raw if c in slots}
    adjusted=z.copy()
    for s,near in x["near"].items():
        others=[c for c in z if c!=s and doc(c)==doc(s)]
        if not others:
            continue
        if near[0]==s and max(others,key=z.get) in near[1:]:
            adjusted[s]+=.02
        if near[-1]==s:
            adjusted[s]-=.06
    return project(slots,sorted(z,key=adjusted.get,reverse=True))


def controls(x, local):
    prev = old.controls(x,local)
    ref = {k:prev[k] for k in (*REFERENCE,"full+B","C3+B","closed","K100","raw+B","prior_gate")}
    ref["gate3"] = prev["combo"]
    k = ref["K100"][1]
    slots = slots_for(x,local,k)
    domain = [c for c in x["raw"] if c in k]
    for key,(a,b) in GRID.items():
        priority = sorted(domain,key=lambda c:a*x["raw"][c]+b*local[c],reverse=True)
        ordering = project(slots,priority)
        if key==BASE:
            require(slots==ordering,"Floating-point ordering in H")
        ref[key] = ordering[:10],k
    ref["P"]=boundary_order(x,local,slots)[:10],k
    ref["G"]=ref[BASE] if ref["gate3"][1] else ref["closed"]
    ref["combo"]=ref["P"] if ref["G"][1] else ref["closed"]
    return ref,slots


def verify_policy(a, module, row, pred, ref, slots):
    top, paid = pred["ranking"], pred["requested"]
    if a=="A6":
        require((top,paid)==ref["combo"] and paid==ref["G"][1],"Incorrect gate")
        return
    require(paid==ref[BASE][1],a+" requested a different K")
    scores = {c:row["local"][c] for c in paid}
    order = module.order(deepcopy(row["x"]),scores)
    require(isinstance(order,(tuple,list)) and scores=={c:row["local"][c] for c in paid},"Bad order API")
    require(project(slots,order)[:10]==top,a+" ranking mismatch")
    require(list(map(doc,top))==list(map(doc,slots[:10])),"Source slots changed")


def diagnostics(row, ids, ref, slots):
    gold,source = row["gold"],row["source"]
    raw = row["x"]["raw"]
    seeds = row["x"]["seeds"]
    same = [c for c in slots if doc(c)==source]
    idx = lambda c:ids[c][1]
    correct = doc(slots[0])==source
    within = same.index(gold)+1 if gold in same else 0
    best = slots.index(same[0])+1 if within else 0
    require((gold in slots)==bool(within),"Wrong gold source")
    if not within:
        why = "outside_shortlist" if gold in raw else "outside_pool"
    elif not correct:
        why = "wrong_document_first"
    elif within==1:
        why = "already_first"
    else:
        why = "can_promote"
    leaders=[c for c in slots if doc(c)==doc(slots[0])]
    def tight(scores):
        values=sorted([scores[c] for c in leaders], reverse=True)
        return len(values)>1 and values[0]-values[1]<=.005
    terms=row["x"]["text"].casefold().split()
    definition=" ".join(terms[:2]) in ("what is","who is","who was","where is")
    form=("digits" if any(ch.isdigit() for ch in row["x"]["text"]) else
          "brief" if 0<len(terms)<8 else "definition" if definition and len(terms)<12 else "other")
    return dict(qid=row["qid"],source=source,why=why,within=within,best=best,form=form,
        close_head=tight(raw) or tight(row["local"]),
        adjacent=bool(within>1 and abs(idx(same[0])-idx(gold))==1),
        same_count=len(same),first_gold=idx(gold)==0,in_seeds=gold in seeds,
        end_seed=gold in seeds and row["x"]["near"][gold][-1]==gold,
        on=bool(ref["G"][1]),extra=len(raw)-10,head_source_ok=correct,
        conflict=ref["D"][0][0]!=ref["L"][0][0],
        crossed=any((c in seeds)!=(j in seeds) for c,j in zip(ref["D"][0],ref["L"][0],strict=True)),out={})
