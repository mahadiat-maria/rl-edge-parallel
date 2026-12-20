import time
import gymnasium as gym
import numpy as np
import torch
import torch.multiprocessing as mp
import torch.optim as optim
from model import ActorCritic

def sync_worker(rank, num_workers, env_name, seed, obs_buf, act_buf, rew_buf, done_buf, barrier, stop_flag):
    torch.set_num_threads(1)  # Crucial: prevents OpenMP thread thrashing
    env = gym.make(env_name)
    obs, _ = env.reset(seed=seed + rank)
    obs_buf[rank].copy_(torch.from_numpy(obs))
    barrier.wait()  # Initial sync

    while not stop_flag.value:
        barrier.wait()  # Wait for master to write actions
        if stop_flag.value:
            break
        action = act_buf[rank].numpy()
        next_obs, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        if done:
            next_obs, _ = env.reset()
        obs_buf[rank].copy_(torch.from_numpy(next_obs))
        rew_buf[rank] = float(reward)
        done_buf[rank] = 1.0 if done else 0.0
        barrier.wait()  # Signal step complete

    env.close()

def run_synchronous(num_workers=4, total_steps=20000, seed=0, env_name="BipedalWalker-v3", rollout_len=20, gamma=0.99):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    env_tmp = gym.make(env_name)
    state_dim = env_tmp.observation_space.shape[0]
    action_dim = env_tmp.action_space.shape[0]
    env_tmp.close()

    model = ActorCritic(state_dim, action_dim)
    optimizer = optim.Adam(model.parameters(), lr=3e-4)

    obs_buf = torch.zeros((num_workers, state_dim), dtype=torch.float32).share_memory_()
    act_buf = torch.zeros((num_workers, action_dim), dtype=torch.float32).share_memory_()
    rew_buf = torch.zeros(num_workers, dtype=torch.float32).share_memory_()
    done_buf = torch.zeros(num_workers, dtype=torch.float32).share_memory_()
    barrier = mp.Barrier(num_workers + 1)
    stop_flag = mp.Value("i", 0)

    procs = []
    for rank in range(num_workers):
        p = mp.Process(
            target=sync_worker,
            args=(rank, num_workers, env_name, seed, obs_buf, act_buf, rew_buf, done_buf, barrier, stop_flag),
        )
        p.start()
        procs.append(p)

    barrier.wait()  # Wait for initial reset
    steps_done = 0
    ep_rewards_tracker = np.zeros(num_workers)
    completed_rewards = []
    t_start = time.perf_counter()

    while steps_done < total_steps:
        log_probs_list, values_list, rewards_list, dones_list = [], [], [], []
        for _ in range(rollout_len):
            dist, values = model(obs_buf)
            actions = dist.sample()
            log_probs = dist.log_prob(actions).sum(dim=-1)
            act_buf.copy_(actions.detach())

            barrier.wait()  # Release workers
            barrier.wait()  # Wait for all workers to finish step

            r = rew_buf.clone()
            d = done_buf.clone()
            log_probs_list.append(log_probs)
            values_list.append(values.squeeze(-1))
            rewards_list.append(r)
            dones_list.append(d)

            ep_rewards_tracker += r.numpy()
            for i in range(num_workers):
                if d[i] > 0.5:
                    completed_rewards.append(ep_rewards_tracker[i])
                    ep_rewards_tracker[i] = 0.0

            steps_done += num_workers
            if steps_done >= total_steps:
                break

        with torch.no_grad():
            next_val = model(obs_buf)[1].squeeze(-1)
        R = next_val * (1.0 - dones_list[-1])
        returns = []
        for r, d in zip(reversed(rewards_list), reversed(dones_list)):
            R = r + gamma * R * (1.0 - d)
            returns.insert(0, R)

        returns_t = torch.stack(returns)
        values_t = torch.stack(values_list)
        log_probs_t = torch.stack(log_probs_list)
        adv = returns_t - values_t

        loss = -(log_probs_t * adv.detach()).mean() + 0.5 * adv.pow(2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    wall_clock = time.perf_counter() - t_start
    stop_flag.value = 1
    barrier.wait()  # Unblock workers to exit cleanly
    for p in procs:
        p.join()

    return {
        "mode": "sync",
        "num_cores": num_workers,
        "seed": seed,
        "wall_clock_sec": round(wall_clock, 4),
        "total_steps": steps_done,
        "steps_per_sec": round(steps_done / wall_clock, 2),
        "mean_reward": round(float(np.mean(completed_rewards)) if completed_rewards else 0.0, 2),
        "env_time_pct": 0.0,
        "update_time_pct": 0.0,
    }

if __name__ == "__main__":
    print("Sync Result (4 workers):", run_synchronous(num_workers=4, total_steps=20000, seed=0))