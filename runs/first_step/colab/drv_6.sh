cd /content/pm
export PYTHONIOENCODING=utf-8
echo start $(date +%T)
python train_char_lm.py --chars 1000000000 --steps 24000 --out runs/first_step/b24_c_all --reverse > runs/first_step/b24_c_all.train.log 2>&1
echo "[done] rc=$?"
echo "ALL DONE $(date +%T)"
