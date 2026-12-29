"""Round 4: confirm the split by answers on fresh seeds. Resumes if stopped."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
from concurrent.futures import ProcessPoolExecutor
from run3 import READ, job

if __name__ == "__main__":
    jobs = [(s, k, "both", READ) for k in range(60, 72) for s in ("narrow", "strip")]
    with ProcessPoolExecutor(8) as ex:
        for a, m, t in ex.map(job, jobs):
            print(a, f"{t:.0f}s", flush=True)
