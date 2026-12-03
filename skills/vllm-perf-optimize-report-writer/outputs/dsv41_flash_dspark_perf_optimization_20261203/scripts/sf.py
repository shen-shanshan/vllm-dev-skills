import json, bisect, collections, sys, re
eng=sys.argv[1]
def vllm_steps(r):
    V=json.load(open(f"v{r}.json")); ks=V["k"]; ga=V["ga"]
    marks=[i for i,k in enumerate(ks) if k[0].startswith("_expand_idx_mapping_kernel")]
    ctx=[(t,n) for n,t,d in ga if n.startswith("execute_context")]
    out=[]
    for a,b in zip(marks,marks[1:]):
        seq=ks[a:b]; ph="pre"; L=[]
        for nm,t,d,rt,s in seq:
            if nm.startswith("_prepare_dflash_inputs"): ph="draft_prep"
            elif ph=="draft_prep" and rt=="hipGraphLaunch": ph="draft"
            elif ph=="pre" and rt=="hipGraphLaunch": ph="target"
            elif ph=="target" and rt!="hipGraphLaunch" and not nm.startswith("__amd_rocclr"): ph="post"
            L.append((ph,nm,d))
        t0=seq[0][1]
        lab=[n for t,n in ctx if t<=t0+50]
        out.append((t0, lab[-1] if lab else "?", L))
    return out
def atom_steps(r):
    A=json.load(open(f"a{r}.json")); ks=A["k"]; ga=A["ga"]
    fw=[]
    for n,t,d in ga:
        if n.startswith("ATOM::forward") and (not fw or t>fw[-1][0]+1): fw.append((t,n))
    ann=sorted([(t,t+d,n.split("[")[0]) for n,t,d in ga if n.startswith(("draft_kv","propose_dspark","decode[","prefill[","ATOM::postprocess","ATOM::prepare_model"))])
    st=[t for t,n in fw]; out=[[t,n,[]] for t,n in fw]
    for nm,t,d,rt,s in ks:
        j=bisect.bisect_right(st,t)-1
        if j<0: continue
        best=None; ph="other"
        lo=bisect.bisect_right([a[0] for a in ann],t)-1
        for q in range(max(0,lo-8),lo+1):
            a,b,p=ann[q]
            if a<=t<b and (best is None or b-a<best): best=b-a; ph=p
        out[j][2].append((ph,nm,d))
    return [tuple(x) for x in out[:-1]]
R={r:(vllm_steps(r) if eng=="vllm" else atom_steps(r)) for r in range(8)}
# align by nearest start to rank0
base=R[0]; rows=[]
for t0,lab,L in base:
    if eng=="vllm" and not lab.startswith("execute_context_0(0)"): continue
    if eng=="atom" and "prefill=0" not in lab: continue
    row=[L]
    for r in range(1,8):
        ss=[x[0] for x in R[r]]; j=bisect.bisect_left(ss,t0)
        c=[q for q in (j-1,j) if 0<=q<len(ss)]; q=min(c,key=lambda q:abs(ss[q]-t0))
        if abs(ss[q]-t0)>3000: break
        row.append(R[r][q][2])
    else: rows.append(row)
print("aligned decode steps", len(rows))
KEEP={"vllm":("post","draft_prep","draft"),"atom":("draft_kv","propose_dspark","ATOM::postprocess","ATOM::prepare_model")}[eng]
acc=collections.defaultdict(list); raw=collections.defaultdict(list); order=None
for row in rows:
    per=[]
    for L in row:
        occ=collections.Counter(); d={}
        for ph,nm,du in L:
            if ph not in KEEP: continue
            k=(ph,nm,occ[(ph,nm)]); occ[(ph,nm)]+=1; d[k]=du
        per.append(d)
    keys=set(per[0]).intersection(*per[1:])
    for k in keys: acc[k].append(min(p[k] for p in per)); raw[k].append(per[0][k])
    if order is None or len(keys)>len(order): order=[k for k in per[0] if k in keys]
n=len(rows); tot=collections.defaultdict(float)
for k in order:
    sf=sum(acc[k])/n; rw=sum(raw[k])/n
    tot[k[0]]+=sf
    print(f"{k[0][:12]:12s} {sf:7.1f} {rw:7.1f} {len(acc[k]):3d}  {k[1][:120]}")
print({k:round(v,1) for k,v in tot.items()})
