"""学習用と評価用の問題の重複を調べる（データ監査）。各ファイルの問題ごとに、例の入力（support_x / support_y / edges）と
クエリ入力の内容から指紋を作り、学習用ファイルの指紋と一致する評価用の問題の割合を数える。
Run: python -X utf8 analysis/split_overlap.py"""
import sys, glob, os, hashlib, torch
sys.path.insert(0, ".")
def load(p):
    try: return torch.load(p, weights_only=True)
    except Exception:
        try: return torch.load(p, weights_only=False)
        except Exception as e: return e
def flatten(d, pre=""):
    if isinstance(d, dict):
        for k, v in d.items(): yield from flatten(v, f"{pre}{k}.")
    elif torch.is_tensor(d): yield pre[:-1], d
def fingerprints(d):
    ts = dict(flatten(d)) if isinstance(d, dict) else {}
    keys = [k for k in ts if any(s in k.split(".")[-1] for s in ("support_x", "support_y", "support_edges", "sx", "sy", "query_x", "qx", "x_in", "obs"))]
    if not keys: return None, []
    n = ts[keys[0]].shape[0]
    keys = [k for k in keys if ts[k].ndim >= 1 and ts[k].shape[0] == n]
    fps = []
    for i in range(n):
        h = hashlib.md5()
        for k in sorted(keys): h.update(ts[k][i].contiguous().cpu().numpy().tobytes())
        fps.append(h.hexdigest())
    return fps, sorted(keys)
for ph in sorted(glob.glob("data_graph/*/")):
    files = sorted(glob.glob(ph + "*.pt"))
    trains = [f for f in files if "train" in os.path.basename(f)]
    if not trains: print(f"== {ph}: 学習用ファイルなし（{len(files)} 個）"); continue
    tr_fp = {}
    for f in trains:
        fp, keys = fingerprints(load(f))
        if fp: tr_fp[f] = set(fp)
        print(f"== {f}: 問題 {len(fp) if fp else 0}, 指紋の項目 {keys}")
    allfp = set().union(*tr_fp.values()) if tr_fp else set()
    for f in files:
        if f in trains: continue
        fp, keys = fingerprints(load(f))
        if not fp: print(f"   {os.path.basename(f)}: 指紋を作れない（項目なし）"); continue
        ov = sum(x in allfp for x in fp); dup = len(fp) - len(set(fp))
        print(f"   {os.path.basename(f)}: 問題 {len(fp)}, 学習用と一致 {ov}（{ov/len(fp):.3f}）, ファイル内の重複 {dup}")
