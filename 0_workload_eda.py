import time
import gymnasium as gym
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def profile_env(env_name, episodes=20):
    env = gym.make(env_name)
    step_times, ep_rewards, ep_lengths = [], [], []
    all_states = []

    for ep in range(episodes):
        obs, _ = env.reset(seed=ep)
        done = False
        total_r, length = 0.0, 0
        while not done:
            action = env.action_space.sample()
            t0 = time.perf_counter()
            obs, reward, terminated, truncated, _ = env.step(action)
            t1 = time.perf_counter()

            step_times.append((t1 - t0) * 1000.0)  # ms
            all_states.append(obs)
            total_r += reward
            length += 1
            done = terminated or truncated

        ep_rewards.append(total_r)
        ep_lengths.append(length)

    env.close()
    step_times = np.array(step_times)
    stats = {
        "Environment": env_name,
        "Obs Dim": env.observation_space.shape[0],
        "Total Steps": len(step_times),
        "Mean Ep Length": round(np.mean(ep_lengths), 2),
        "Mean Ep Reward": round(np.mean(ep_rewards), 2),
        "P50 Latency (ms)": round(np.percentile(step_times, 50), 4),
        "P95 Latency (ms)": round(np.percentile(step_times, 95), 4),
        "P99 Latency (ms)": round(np.percentile(step_times, 99), 4),
        "Est. Single-Core FPS": round(1000.0 / np.mean(step_times), 1),
    }
    return stats, step_times, ep_rewards

if __name__ == "__main__":
    results = []
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    for idx, name in enumerate(["BipedalWalker-v3", "LunarLander-v3"]):
        stats, latencies, rewards = profile_env(name, episodes=20)
        results.append(stats)
        axes[idx].hist(latencies, bins=40, color="#2563eb" if idx == 0 else "#16a34a", edgecolor="white")
        axes[idx].set_title(f"{name}: env.step() Latency (ms)")
        axes[idx].set_xlabel("Milliseconds per step")
        axes[idx].set_ylabel("Frequency")

    df = pd.DataFrame(results)
    print("\n=== Preliminary Workload Characterization (EDA) ===")
    print(df.to_string(index=False))
    df.to_csv("results/workload_eda.csv", index=False)

    plt.tight_layout()
    plt.savefig("results/workload_eda.svg")
    print("\nSaved results/workload_eda.csv and results/workload_eda.svg")