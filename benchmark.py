import importlib
import pandas as pd

seq_mod = importlib.import_module("1_sequential")
sync_mod = importlib.import_module("2_synchronous")
async_mod = importlib.import_module("3_asynchronous")

TOTAL_STEPS = 20000
SEEDS = [0, 1, 2, 3, 4]
CORES_LIST = [1, 2, 4, 8]

if __name__ == "__main__":
    rows = []

    print("Running Sequential baseline...")
    for s in SEEDS:
        r = seq_mod.run_sequential(total_steps=TOTAL_STEPS, seed=s)
        rows.append(r)
        print(r)

    for cores in CORES_LIST:
        print(f"\nRunning Synchronous ({cores} workers)...")
        for s in SEEDS:
            r = sync_mod.run_synchronous(num_workers=cores, total_steps=TOTAL_STEPS, seed=s)
            rows.append(r)
            print(r)

        print(f"\nRunning Asynchronous ({cores} workers)...")
        for s in SEEDS:
            r = async_mod.run_asynchronous(num_workers=cores, total_steps=TOTAL_STEPS, seed=s)
            rows.append(r)
            print(r)

    df = pd.DataFrame(rows)
    df.to_csv("results/metrics.csv", index=False)
    print("\nSaved all benchmark runs to results/metrics.csv")