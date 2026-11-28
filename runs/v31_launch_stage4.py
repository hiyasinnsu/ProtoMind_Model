import os
import subprocess
import sys
import time

os.chdir("/content")
os.makedirs("runs", exist_ok=True)
subprocess.run(
    ["bash", "-lc", "tar -xzf /v31_code.tgz && cat /v31_assets.tar.* | tar -xf - && ls -lh runs/stage2_pm_v3_l4/model.pt data_jpn_v2/stage4_examples_unit32768.pt"],
    check=True,
)
subprocess.run(["nvidia-smi"], check=False)

cmd = (
    f"cd /content && {sys.executable} -u train_stage4_dialogue.py "
    "--init-from runs/stage2_pm_v3_l4 --data-dir data_jpn_v2 "
    "--examples-cache data_jpn_v2/stage4_examples_unit32768.pt "
    "--lang-stats data_jpn_v2/lang_stats.json "
    "--steps 2000 --freeze-lm-steps 1000 --cf-weight 0.15 "
    "--batch 16 --grad-accum 2 --lr 1e-5 --eval-every 250 --bf16 "
    "--out runs/stage4_pm_v3_1_l4 "
    "&& touch /content/runs/stage4_v31.done || echo FAIL > /content/runs/stage4_v31.fail"
)
with open("/content/runs/stage4_v31.log", "w", encoding="utf-8") as logf:
    proc = subprocess.Popen(
        ["bash", "-lc", cmd],
        stdin=subprocess.DEVNULL,
        stdout=logf,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
time.sleep(3)
print("Launched Stage 4 v3.1 PID:", proc.pid, flush=True)
