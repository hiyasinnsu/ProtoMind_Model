"""雑音の判定を推論時だけ入れたとき、セッション（記憶）の振る舞いが崩れないか（推論のみ）。
g15 の Stage B のチェックポイントに noise_attr を入れて、セッション評価（役割別）を判定なしと比べる。
Run: python -X utf8 analysis/session_noise_check.py <stage_b_ckpt>"""
import sys, torch
sys.path.insert(0, ".")
from pathlib import Path
from config import ModelConfigV2
from models.protomind_v2 import ProtoMindV2
from evaluate_phase2 import eval_sessions
dev = torch.device("cuda")
pl = torch.load(sys.argv[1], map_location=dev, weights_only=False)
for on in (False, True):
    cfg = ModelConfigV2(**pl["model_config"]); cfg.noise_attr = on; cfg.noise_reinduce_at = "last"
    m = ProtoMindV2(cfg).to(dev); m.load_state_dict(pl["model_state"]); m.eval()
    res = eval_sessions(m, "protomind_v2", Path("data_graph/full"), dev)
    br = {k: v["by_role"] for k, v in res.items() if "by_role" in v}
    off, onm, unp = br["std_mem_off"], br["std_mem_on"], br["std_unprotected"]
    print(f"## 雑音の判定 {'あり' if on else 'なし'}: RECALL OFF {off['RECALL']['acc']:.3f} → ON {onm['RECALL']['acc']:.3f}（保護なし {unp['RECALL']['acc']:.3f}）、"
          f"REVISION OFF {off['REVISION']['acc']:.3f} → ON {onm['REVISION']['acc']:.3f}、DIST {off['DIST']['acc']:.3f} → {onm['DIST']['acc']:.3f}、"
          f"POISON の書き込み {onm['POISON'].get('write_gate', float('nan')):.3f}、TEACH の書き込み {onm['TEACH'].get('write_gate', float('nan')):.3f}", flush=True)
