import json, bisect, collections, sys
exec(open("sf.py").read().split("R={r:")[0].split("eng=sys.argv[1]")[1])  # reuse vllm_steps/atom_steps
GEMM=("bmm_a8w8","flydsl_mxpsh","grouped_mxfp8","Cijk","hgemm","bf16_gemm")
def buckets(eng, L):
    """L: list of (phase,name,dur) of one step -> list of bucket labels (None = not draft-related)."""
    out=[]; state="pre"; seen_attn=False; after=0; in_head=False; seen_mhc=False; post_moe=False
    for ph,n,d in L:
        b=None
        if eng=="vllm":
            if ph=="post": b="target_head+verify" 
            elif ph=="draft_prep": b="draft_prep(eager)"
            elif ph=="draft":
                if not seen_mhc and not n.startswith("mhc_"):
                    b="draft_kv" if not n.startswith(("void at::native::elementwise_kernel_manual_unroll","void at::native::vectorized_gather")) else "prologue"
                    # fusedDeepseekV4FullCache etc.
                elif "bfloat16tofloat32" in n or n.startswith("Cijk_Ailk_Bjlk_S_B") or in_head and not n.startswith(("Cijk_Alik","markov")) and state!="sample":
                    in_head=True; b="hc_head+final_norm"
                elif n.startswith("Cijk_Alik"): b="draft_lm_head_gemm"; state="sample"
                elif n.startswith("markov"): b="markov_sampling"; state="sample"
                elif state=="sample": b="tail(eager bookkeeping)"
                else: b=None
        else:
            if ph=="ATOM::prepare_model": b="prepare(eager)"
            elif ph=="ATOM::postprocess": b="target_head+verify"
            elif ph=="draft_kv": b="draft_kv"
            elif ph=="propose_dspark":
                if not seen_mhc and not n.startswith("void aiter::(anonymous namespace)::mega_mhc"): b="prologue"
                elif n.startswith(("void aiter::mhc_post_kernel",)) or (in_head and state!="sample" and not n.startswith(("Cijk","void aiter::allgather_vec<std::bfloat16","void at::native::vectorized_elementwise_kernel<8, at::native::FillFunctor","__amd_rocclr","void at::native::elementwise_kernel_manual_unroll"))):
                    in_head=True; b="hc_head+final_norm"
                elif in_head and state!="sample" and not n.startswith("Cijk"): b="draft_head_allgather(vocab-shard)"
                elif n.startswith("Cijk"): b="draft_lm_head_gemm"; state="sample"
                elif state=="sample" and n.startswith(("_markov","_dspark_markov","void aiter::allgather_vec<float","_argmax")): b="markov_sampling"
                elif state=="sample": b="tail(eager bookkeeping)"
        if b is None and (eng=="vllm" and ph=="draft" or eng=="atom" and ph=="propose_dspark"):
            seen_mhc=True
            if "mhc" in n: b="L:mhc"; 
            elif n.startswith(("sparse_mla","_sparse_attn")): b="L:attn_core"; seen_attn=True; after=0
            elif n.startswith(("router_","_remap","hgemm")): b="L:router"
            elif n.startswith(("megamoe","ep_combine","ep_dispatch")): b="L:moe(dispatch+experts+combine)"; post_moe=True
            elif n.startswith(GEMM) and "skreduce" not in n:
                if not seen_attn: b="L:attn_in_gemm(q/kv)"
                else:
                    after+=1; b="L:attn_out_gemm(wo_a/wo_b)" if after<=2 else "L:shared_expert"
                last_g=b
            elif "skreduce" in n: b=last_g
            elif n.startswith(("_silu","void aiter::seg_fuse::silu","quantize_fp8_kernel")): b="L:shared_expert"
            elif "CUDAFunctor_add<c10::BFloat16>" in n: b="L:moe+shared add"; seen_attn=False
            elif n.startswith(("rmsnorm_dual","_fused_dual_rmsnorm","rope_fp8_kv_insert","_rope_window","_ZN5aiter31inverse_rope")): b="L:attn_norm/rope/kv_insert"
            else: b="L:other"
            if b.startswith("L:") and b!="L:moe+shared add" and n.startswith(("mhc","void aiter::(anonymous namespace)::mega_mhc")) and post_moe: post_moe=False
        out.append(b)
    return out
eng=sys.argv[1]
R={r:(vllm_steps(r) if eng=="vllm" else atom_steps(r)) for r in range(8)}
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
tot=collections.defaultdict(float); cnt=collections.defaultdict(float); raw=collections.defaultdict(float); kern=collections.defaultdict(lambda: collections.defaultdict(float))
for row in rows:
    per=[]
    for L in row:
        bl=buckets(eng,L); occ=collections.Counter(); d={}
        for (ph,n,du),b in zip(L,bl):
            if b is None: continue
            k=(n,occ[n]); occ[n]+=1; d[k]=(du,b)
        per.append(d)
    keys=set(per[0]).intersection(*per[1:])
    for k in keys:
        b=per[0][k][1]; m=min(p[k][0] for p in per)
        tot[b]+=m; cnt[b]+=1; raw[b]+=per[0][k][0]; kern[b][k[0][:70]]+=m
n=len(rows)
print(f"{eng}: {n} decode steps; skew-free us/step | rank0 raw | kernels/step")
S=0
for b in sorted(tot,key=lambda b:-tot[b]):
    S+=tot[b] if b not in ("target_head+verify","prepare(eager)") else 0
    print(f"  {b:36s} {tot[b]/n:7.1f} {raw[b]/n:7.1f} {cnt[b]/n:5.1f}")
print(f"  draft total (excl target head/verify, prepare): {S/n:.1f}")
json.dump({b:{k:v/n for k,v in kk.items()} for b,kk in kern.items()}, open(f"{eng}_bucket_kernels.json","w"), indent=0)
