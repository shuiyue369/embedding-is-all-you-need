import os, shutil, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
ARCHS = ("std", "std_h1152", "axial_split", "axial_shared", "axial_lean")
STEPS, EVAL_EVERY, SEED = 1200, 150, 1234

def main():
    os.makedirs(RES, exist_ok=True)
    for f in os.listdir(RES):
        if f.endswith((".json", ".pt")):
            os.remove(os.path.join(RES, f))
    t_all = time.time()
    for arch in ARCHS:
        cmd = [sys.executable, "train.py", "--arch", arch, "--seed", str(SEED),
               "--steps", str(STEPS), "--eval-every", str(EVAL_EVERY)]
        print(f"\n===== RUN {arch} seed={SEED} =====", flush=True)
        t0 = time.time()
        r = subprocess.run(cmd, cwd=HERE)
        print(f"===== done {arch} rc={r.returncode} {time.time()-t0:.0f}s "
              f"(total {time.time()-t_all:.0f}s) =====", flush=True)

if __name__ == "__main__":
    main()
