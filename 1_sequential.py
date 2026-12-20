import time
import gymnasium as gym
import numpy as np
import torch
import torch.optim as optim
from model import ActorCritic

def run_sequential(total_steps=20000, seed=0, env_name="BipedalWalker-v3", rollout_len=20, gamma=0.99):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)

    env = gym.make(env_name)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]

    model = ActorCritic(state_dim, action_dim)
    optimizer = optim.Adam(model.parameters(), lr=3e-4)

    obs, _ = env.reset(seed=seed)
    steps_done = 0
    ep_reward = 0.0
    ep_rewards = []
    time_env = 0.0
    time_update = 0.0

    t_start = time.perf_counter()
    while steps_done < total_steps:
        log_probs, values, rewards, dones = [], [], [], []
        for _ in range(rollout_len):
            state_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
            dist, value = model(state_t)
            action = dist.sample()
            log_prob = dist.log_prob(action).sum(dim=-1)

            t0 = time.perf_counter()
            next_obs, reward, terminated, truncated, _ = env.step(action.squeeze(0).numpy())
            time_env += time.perf_counter() - t0

            done = terminated or truncated
            log_probs.append(log_prob)
            values.append(value.squeeze(-1))
            rewards.append(reward)
            dones.append(done)

            ep_reward += reward
            steps_done += 1
            if done:
                ep_rewards.append(ep_reward)
                ep_reward = 0.0
                obs, _ = env.reset()
            else:
                obs = next_obs
            if steps_done >= total_steps:
                break

        # Compute returns & update
        t0 = time.perf_counter()
        with torch.no_grad():
            next_val = model(torch.tensor(obs, dtype=torch.float32).unsqueeze(0))[1].squeeze(-1).item()
        returns = []
        R = 0.0 if dones[-1] else next_val
        for r, d in zip(reversed(rewards), reversed(dones)):
            R = r + gamma * R * (1.0 - float(d))
            returns.insert(0, R)

        returns_t = torch.tensor(returns, dtype=torch.float32)
        values_t = torch.cat(values)
        log_probs_t = torch.cat(log_probs)
        advantage = returns_t - values_t

        policy_loss = -(log_probs_t * advantage.detach()).mean()
        value_loss = 0.5 * advantage.pow(2).mean()
        loss = policy_loss + value_loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        time_update += time.perf_counter() - t0

    wall_clock = time.perf_counter() - t_start
    env.close()

    return {
        "mode": "seq",
        "num_cores": 1,
        "seed": seed,
        "wall_clock_sec": round(wall_clock, 4),
        "total_steps": steps_done,
        "steps_per_sec": round(steps_done / wall_clock, 2),
        "mean_reward": round(float(np.mean(ep_rewards)) if ep_rewards else 0.0, 2),
        "env_time_pct": round(100.0 * time_env / wall_clock, 2),
        "update_time_pct": round(100.0 * time_update / wall_clock, 2),
    }

if __name__ == "__main__":
    res = run_sequential(total_steps=20000, seed=0)
    print("Sequential Result:", res)