import time
import gymnasium as gym
import numpy as np
import torch
import torch.multiprocessing as mp
from model import ActorCritic
from shared_adam import SharedAdam

def async_worker(rank, env_name, seed, total_steps, global_model, optimizer, global_steps, reward_queue, rollout_len=20, gamma=0.99):
    torch.set_num_threads(1)  # Crucial: prevents OpenMP thread thrashing
    torch.manual_seed(seed + rank)
    env = gym.make(env_name)
    local_model = ActorCritic(env.observation_space.shape[0], env.action_space.shape[0])
    obs, _ = env.reset(seed=seed + rank)
    ep_reward = 0.0

    while global_steps.value < total_steps:
        local_model.load_state_dict(global_model.state_dict())
        log_probs, values, rewards, dones = [], [], [], []

        for _ in range(rollout_len):
            state_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
            dist, value = local_model(state_t)
            action = dist.sample()
            log_prob = dist.log_prob(action).sum(dim=-1)

            next_obs, reward, terminated, truncated, _ = env.step(action.squeeze(0).numpy())
            done = terminated or truncated

            log_probs.append(log_prob)
            values.append(value.squeeze(-1))
            rewards.append(reward)
            dones.append(done)

            ep_reward += reward
            with global_steps.get_lock():
                global_steps.value += 1

            if done:
                reward_queue.put(ep_reward)
                ep_reward = 0.0
                obs, _ = env.reset()
            else:
                obs = next_obs
            if global_steps.value >= total_steps:
                break

        with torch.no_grad():
            next_val = local_model(torch.tensor(obs, dtype=torch.float32).unsqueeze(0))[1].squeeze(-1).item()
        R = 0.0 if dones[-1] else next_val
        returns = []
        for r, d in zip(reversed(rewards), reversed(dones)):
            R = r + gamma * R * (1.0 - float(d))
            returns.insert(0, R)

        adv = torch.tensor(returns, dtype=torch.float32) - torch.cat(values)
        loss = -(torch.cat(log_probs) * adv.detach()).mean() + 0.5 * adv.pow(2).mean()

        optimizer.zero_grad()
        loss.backward()
        # Lock-free push of local gradients to shared global model (Hogwild! / A3C)
        for lp, gp in zip(local_model.parameters(), global_model.parameters()):
            if lp.grad is not None:
                gp._grad = lp.grad
        optimizer.step()

    env.close()

def run_asynchronous(num_workers=4, total_steps=20000, seed=0, env_name="BipedalWalker-v3"):
    torch.set_num_threads(1)
    env_tmp = gym.make(env_name)
    state_dim = env_tmp.observation_space.shape[0]
    action_dim = env_tmp.action_space.shape[0]
    env_tmp.close()

    global_model = ActorCritic(state_dim, action_dim)
    global_model.share_memory()
    optimizer = SharedAdam(global_model.parameters(), lr=3e-4)

    global_steps = mp.Value("i", 0)
    reward_queue = mp.Queue()

    t_start = time.perf_counter()
    procs = []
    for rank in range(num_workers):
        p = mp.Process(
            target=async_worker,
            args=(rank, env_name, seed, total_steps, global_model, optimizer, global_steps, reward_queue),
        )
        p.start()
        procs.append(p)

    for p in procs:
        p.join()
    wall_clock = time.perf_counter() - t_start

    rewards = []
    while not reward_queue.empty():
        rewards.append(reward_queue.get())

    return {
        "mode": "async",
        "num_cores": num_workers,
        "seed": seed,
        "wall_clock_sec": round(wall_clock, 4),
        "total_steps": global_steps.value,
        "steps_per_sec": round(global_steps.value / wall_clock, 2),
        "mean_reward": round(float(np.mean(rewards)) if rewards else 0.0, 2),
        "env_time_pct": 0.0,
        "update_time_pct": 0.0,
    }

if __name__ == "__main__":
    print("Async Result (4 workers):", run_asynchronous(num_workers=4, total_steps=20000, seed=0))