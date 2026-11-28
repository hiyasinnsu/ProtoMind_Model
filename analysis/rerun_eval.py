"""評価スクリプトを 1 シードだけ再実行し、記録済みの集計（シード別の値）と比べる（再現の確認）。
元の集計 JSON と可視化 HTML は控えてから実行し、終わったら必ず元に戻す。再実行の出力は runs/<元の名前>_rerun_s<seed>.json。
Run: python -X utf8 analysis/rerun_eval.py <module> <summary.json> <html> [seed]"""
import sys, json, shutil, importlib, time, os
sys.path.insert(0, ".")
mod_name, summ, html = sys.argv[1], sys.argv[2], sys.argv[3]
seed = int(sys.argv[4]) if len(sys.argv) > 4 else 42
bak = {p: p + ".bak_rerun" for p in (summ, html) if os.path.exists(p)}
for p, b in bak.items(): shutil.copy2(p, b)
old = json.load(open(summ, encoding="utf-8"))
t0 = time.time()
try:
    m = importlib.import_module(mod_name)
    if hasattr(m, "SEEDS"): m.SEEDS = (seed,)
    sys.argv = [mod_name + ".py", "--seeds", str(seed)] if "--seeds" in open(mod_name + ".py", encoding="utf-8").read() else [mod_name + ".py"]
    m.main()
    new = json.load(open(summ, encoding="utf-8"))
    out = summ.replace(".json", f"_rerun_s{seed}.json"); shutil.copy2(summ, out)
finally:
    for p, b in bak.items(): shutil.move(b, p)
def walk(d, p=""):
    if isinstance(d, dict):
        for k, v in d.items(): yield from walk(v, p + str(k) + ".")
    elif isinstance(d, list):
        for i, v in enumerate(d): yield from walk(v, p + str(i) + ".")
    elif isinstance(d, (int, float)) and not isinstance(d, bool): yield p[:-1], float(d)
def seed_part(s):
    ps = s.get("per_seed")
    if isinstance(ps, dict): return ps.get(str(seed)) or ps.get(seed)
    if isinstance(ps, list):
        for x in ps:
            if isinstance(x, dict) and int(x.get("seed", -1)) == seed: return x
        return ps[0]
    return None
o, n = seed_part(old), seed_part(new)
O, N = dict(walk(o)), dict(walk(n))
skip = ("sec", "vram", "time", "elapsed", "wall")
ks = [k for k in O if not any(s in k.lower() for s in skip)]
bad = [(k, O[k], N.get(k)) for k in ks if N.get(k) is None or abs(O[k] - N[k]) > 1e-9]
print(f"[{mod_name}] シード {seed}: 比較した項目 {len(ks)}, 一致しない {len(bad)}, 所要 {time.time()-t0:.0f} 秒")
for b in bad[:15]: print("   ", b)
