import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("results/metrics.csv")
summary = df.groupby(["mode", "num_cores"]).agg(
    fps_mean=("steps_per_sec", "mean"),
    fps_std=("steps_per_sec", "std"),
    time_mean=("wall_clock_sec", "mean"),
    reward_mean=("mean_reward", "mean"),
).reset_index()

baseline_fps = summary.loc[summary["mode"] == "seq", "fps_mean"].values[0]
summary["speedup"] = summary["fps_mean"] / baseline_fps

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

for mode, color, label in [("sync", "#2563eb", "Synchronous (Barrier)"), ("async", "#16a34a", "Asynchronous (A3C)")]:
    sub = summary[summary["mode"] == mode]
    axes[0].plot(sub["num_cores"], sub["speedup"], marker="o", color=color, label=label)
    axes[1].errorbar(sub["num_cores"], sub["fps_mean"], yerr=sub["fps_std"], marker="o", color=color, label=label, capsize=4)
    axes[2].plot(sub["time_mean"], sub["reward_mean"], marker="o", color=color, label=label)

axes[0].axhline(1.0, color="gray", linestyle="--", label="Sequential Baseline")
axes[0].set_title("Speedup vs. Worker Cores")
axes[0].set_xlabel("Number of Workers")
axes[0].set_ylabel("Speedup (x)")
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].axhline(baseline_fps, color="gray", linestyle="--", label="Sequential Baseline")
axes[1].set_title("Throughput (Steps / Sec)")
axes[1].set_xlabel("Number of Workers")
axes[1].set_ylabel("Steps per Second (FPS)")
axes[1].legend()
axes[1].grid(alpha=0.3)

axes[2].set_title("Mean Reward vs. Wall-Clock Time")
axes[2].set_xlabel("Wall-Clock Time (sec)")
axes[2].set_ylabel("Mean Episode Reward")
axes[2].legend()
axes[2].grid(alpha=0.3)

plt.tight_layout()
plt.savefig("results/benchmark_plots.svg")
plt.savefig("results/benchmark_plots.pdf")
print("Saved results/benchmark_plots.svg and results/benchmark_plots.pdf")