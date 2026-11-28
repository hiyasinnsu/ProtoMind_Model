import os
import subprocess
import sys
import time

os.chdir("/content")
os.makedirs("runs", exist_ok=True)
subprocess.run(
    ["bash", "-lc", "tar -xzf /v3_code.tgz && cat /v3_caches.tar.* | tar -xf - && ls -lh data_jpn_v2/*.pt docs/curriculum_v3.json"],
    check=True,
)
subprocess.run(["nvidia-smi"], check=False)

cmd = (
    f"cd /content && {sys.executable} -u train_char_lm.py "
    "--curriculum docs/curriculum_v3.json --data-dir data_jpn_v2 "
    "--tokenizer unit --vocab-size 32768 "
    "--tokenizer-path data_jpn_v2/unit_tokenizer_32k.json "
    "--buckets-cache data_jpn_v2/buckets_unit32768.pt "
    "--model-type protomind --d-model 768 --n-layers 12 --n-heads 12 --ctx 512 --dropout 0.1 "
    "--steps 20000 --batch 16 --grad-accum 2 --lr 5e-4 --eval-every 500 --bf16 "
    "--out runs/stage2_pm_v3_l4 "
    "&& touch /content/runs/stage2_v3.done || echo FAIL > /content/runs/stage2_v3.fail"
)
with open("/content/runs/stage2_v3.log", "w", encoding="utf-8") as logf:
    proc = subprocess.Popen(
        ["bash", "-lc", cmd],
        stdin=subprocess.DEVNULL,
        stdout=logf,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
time.sleep(3)
print("Launched Stage 2 v3 PID:", proc.pid, flush=True)
