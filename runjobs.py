import sys, subprocess, os
from concurrent.futures import ThreadPoolExecutor
jobs = [l.strip() for l in open(sys.argv[1]) if l.strip()]
P = int(sys.argv[2]) if len(sys.argv) > 2 else 4
env = {**os.environ, "NJ": os.environ.get("NJ", str(max(1, 4 // P)))}
def run(c):
    r = subprocess.run(c, shell=True, env=env, cwd=os.path.dirname(os.path.abspath(__file__)), capture_output=True, text=True)
    if r.returncode: print("FAIL", c, r.stderr[-500:], flush=True)
with ThreadPoolExecutor(P) as ex: list(ex.map(run, jobs))
print("all done", len(jobs))
