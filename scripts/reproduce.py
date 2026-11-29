# reproduce.py: one command that redoes the numbers and compares them with the saved ones.
# Run: python scripts/reproduce.py         (a few minutes, from the saved result files, needs no scans)
#      python scripts/reproduce.py full    (hours: trains the five models again and repeats every edit, needs the dataset and data/slices/train.npz)

import os
import sys
import glob
import shutil
import filecmp
import tempfile
import subprocess

root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
full = sys.argv[1:] == ["full"]
work = tempfile.mkdtemp(prefix="pancreaai_")
os.makedirs(work + "/outputs/paper")
os.makedirs(work + "/models")
shutil.copytree(root + "/scripts", work + "/scripts")
shutil.copy(root + "/splits.json", work)
if full:
    os.symlink(root + "/data", work + "/data")

def step(*command):
    print("running", *command, flush=True)
    subprocess.run([sys.executable, *command], cwd=work, check=True, stdout=subprocess.DEVNULL)

for name in ["causal_edit.py", "failure_types.py", "causal_stats.py"]:
    step("scripts/" + name, "test")
if full:
    step("scripts/cv_train_eval.py", "1")
    step("scripts/failure_types.py", "run")
    step("scripts/causal_edit.py", "run")
else:
    for path in glob.glob(root + "/outputs/paper/*.csv"):
        shutil.copy(path, work + "/outputs/paper")
step("scripts/cv_stats.py", "1")
step("scripts/causal_stats.py", "run")
step("scripts/causal_explore.py")

same = True
for name in ["cv_tables_1.md", "causal_tables.md", "causal_explore.md"]:
    ok = filecmp.cmp(f"{root}/outputs/paper/{name}", f"{work}/outputs/paper/{name}", shallow=False)
    same &= ok
    print("same" if ok else "DIFFERENT", name)
print("Every table is identical." if same else f"Compare the tables by hand: {work}/outputs/paper")
if full and not same:
    print("Another computer can round differently while training. Small differences are expected, other conclusions are not.")
sys.exit(0 if same else 1)
