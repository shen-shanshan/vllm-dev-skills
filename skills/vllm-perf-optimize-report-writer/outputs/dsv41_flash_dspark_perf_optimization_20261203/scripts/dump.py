import gzip, json, sys, collections, bisect
eng, path, out = sys.argv[1], sys.argv[2], sys.argv[3]
ev = json.load(gzip.open(path))["traceEvents"]
ks = sorted([e for e in ev if e.get("cat") in ("kernel","gpu_memcpy","gpu_memset") and e.get("ph")=="X"], key=lambda e:e["ts"])
rt = {e["args"].get("correlation"): e["name"] for e in ev if e.get("cat")=="cuda_runtime" and "args" in e}
for k in ks: k["_rt"] = rt.get(k.get("args",{}).get("correlation"), "?")
ga = sorted([e for e in ev if e.get("cat")=="gpu_user_annotation"], key=lambda e:e["ts"])
ua = sorted([e for e in ev if e.get("cat")=="user_annotation"], key=lambda e:e["ts"])
json.dump(dict(k=[(k["name"],k["ts"],k["dur"],k["_rt"],k.get("args",{}).get("stream")) for k in ks],
               ga=[(a["name"],a["ts"],a["dur"]) for a in ga],
               ua=[(a["name"],a["ts"],a["dur"]) for a in ua if a["dur"]<2e6]), open(out,"w"))
print(eng, len(ks), len(ga), len(ua))
