import glob, hashlib, os, torch
for f in sorted(glob.glob("data_graph/full/*.pt")):
    d = torch.load(f, weights_only=True); h = hashlib.md5()
    for k in sorted(d):
        h.update(k.encode()); h.update(str(d[k].dtype).encode()); h.update(d[k].contiguous().numpy().tobytes())
    print(os.path.basename(f), h.hexdigest())
