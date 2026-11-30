import argparse
import csv
import json
import math
import random
import resource
import time
from collections import deque
from pathlib import Path

import gymnasium as gym
import matplotlib
import numpy as np
import torch
import yaml

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from torch import nn
from torch.utils.tensorboard import SummaryWriter


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    output = args.output_dir
    seed = cfg["seed"]
    rng = random.Random(seed)
    torch.manual_seed(seed)

    env = gym.make("CartPole-v1")
    assert env.observation_space.shape == (4,) and env.action_space.n == 2
    online = nn.Sequential(
        nn.Linear(4, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 2)
    )
    target = nn.Sequential(
        nn.Linear(4, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 2)
    )
    target.load_state_dict(online.state_dict())
    optimizer = torch.optim.AdamW(online.parameters(), lr=cfg["learning_rate"])
    replay = deque(maxlen=cfg["replay_capacity"])

    def update(transitions):
        states, actions, rewards, next_states, terminated = zip(
            *transitions, strict=True
        )
        q_values = online(torch.tensor(states, dtype=torch.float32))
        assert q_values.shape == (len(states), 2)
        q = q_values.gather(1, torch.tensor(actions).unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            future = (
                target(torch.tensor(next_states, dtype=torch.float32)).max(1).values
            )
            goal = torch.tensor(rewards) + cfg["discount"] * future * ~torch.tensor(
                terminated
            )
        loss = nn.functional.smooth_l1_loss(q, goal)
        assert torch.isfinite(loss)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        assert all(
            p.grad is not None and torch.isfinite(p.grad).all()
            for p in online.parameters()
        )
        nn.utils.clip_grad_norm_(online.parameters(), 10)
        optimizer.step()
        return loss.item()

    if cfg["mode"] == "smoke" and not args.resume:
        observation, _ = env.reset(seed=seed)
        batch = []
        for i in range(32):
            action = i % 2
            nxt, reward, terminated, truncated, _ = env.step(action)
            batch.append(
                (observation.tolist(), action, reward, nxt.tolist(), terminated)
            )
            observation = (
                env.reset(seed=seed + i + 1)[0] if terminated or truncated else nxt
            )
        weights = {k: v.clone() for k, v in online.state_dict().items()}
        losses = [update(batch) for _ in range(48)]
        if losses[-1] >= 0.7 * losses[0]:
            raise RuntimeError(f"DQN overfit check failed: {losses[0]} -> {losses[-1]}")
        online.load_state_dict(weights)
        optimizer.state.clear()
        (output / "preflight.json").write_text(
            json.dumps(
                {
                    "dataset": "passed",
                    "output_shape": "passed",
                    "loss": "passed",
                    "forward": "passed",
                    "backward": "passed",
                    "overfit": "passed",
                    "initial_loss": losses[0],
                    "final_loss": losses[-1],
                    "peak_vram_bytes": 0,
                },
                indent=2,
            )
        )
    episode_rows = []
    steps = 0
    training_seconds = 0.0
    if args.resume:
        checkpoint = torch.load(args.resume, weights_only=True, map_location="cpu")
        online.load_state_dict(checkpoint["online"])
        target.load_state_dict(checkpoint["target"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        replay.extend(checkpoint["replay"])
        rng.setstate(checkpoint["rng"])
        episode_rows = checkpoint["episodes"]
        steps = checkpoint["steps"]
        training_seconds = checkpoint["training_seconds"]
    with SummaryWriter(str(output / "tensorboard")) as writer:
        for episode in range(len(episode_rows), cfg["episodes"]):
            start = time.perf_counter()
            observation, _ = env.reset(seed=seed + episode)
            total_reward = 0.0
            while True:
                epsilon = 0.05 + 0.95 * math.exp(-steps / cfg["epsilon_decay_steps"])
                if rng.random() < epsilon:
                    action = rng.randrange(2)
                else:
                    with torch.no_grad():
                        action = online(torch.as_tensor(observation)).argmax().item()
                nxt, reward, terminated, truncated, _ = env.step(action)
                replay.append(
                    (observation.tolist(), action, reward, nxt.tolist(), terminated)
                )
                observation = nxt
                steps += 1
                total_reward += reward
                if len(replay) >= cfg["batch_size"] and steps % 4 == 0:
                    loss = update(rng.sample(tuple(replay), cfg["batch_size"]))
                    writer.add_scalar("train/loss", loss, steps)
                if steps % cfg["target_sync_steps"] == 0:
                    target.load_state_dict(online.state_dict())
                if terminated or truncated:
                    break
            training_seconds += time.perf_counter() - start
            window = [row["reward"] for row in episode_rows[-19:]] + [total_reward]
            moving = sum(window) / len(window)
            episode_rows.append(
                {
                    "episode": episode + 1,
                    "reward": total_reward,
                    "moving_mean_20": moving,
                }
            )
            writer.add_scalar("train/reward", total_reward, episode + 1)
            if (episode + 1) % 10 == 0 or episode + 1 == cfg["episodes"]:
                temporary = output / "latest.tmp"
                torch.save(
                    {
                        "online": online.state_dict(),
                        "target": target.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "replay": list(replay),
                        "rng": rng.getstate(),
                        "episodes": episode_rows,
                        "steps": steps,
                        "training_seconds": training_seconds,
                    },
                    temporary,
                )
                temporary.replace(output / "latest.pt")
    test = []
    start = time.perf_counter()
    with torch.inference_mode():
        for offset in range(cfg["test_episodes"]):
            test_seed = seed + 10000 + offset
            observation, _ = env.reset(seed=test_seed)
            total_reward = 0.0
            while True:
                observation, reward, terminated, truncated, _ = env.step(
                    online(torch.as_tensor(observation)).argmax().item()
                )
                total_reward += reward
                if terminated or truncated:
                    break
            test.append({"seed": test_seed, "reward": total_reward})
    inference_seconds = time.perf_counter() - start
    env.close()
    result = {
        "dataset": "CartPole-v1",
        "dataset_version": f"Gymnasium {gym.__version__}",
        "dataset_license": "Gymnasium code: MIT",
        "model": "DQN-64x64",
        "model_license": "Project-trained model",
        "seed": seed,
        "mean_test_reward": float(np.mean([row["reward"] for row in test])),
        "training_seconds": training_seconds,
        "inference_seconds": inference_seconds,
        "peak_vram_bytes": 0,
        "peak_system_memory_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        * 1024,
        "parameter_count": sum(p.numel() for p in online.parameters()),
    }
    (output / "metrics.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    write_csv(output / "metrics.csv", [result])
    write_csv(output / "training-rewards.csv", episode_rows)
    write_csv(output / "test-rewards.csv", test)
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    ax.plot(
        [r["episode"] for r in episode_rows],
        [r["reward"] for r in episode_rows],
        alpha=0.45,
        label="Episode reward",
    )
    ax.plot(
        [r["episode"] for r in episode_rows],
        [r["moving_mean_20"] for r in episode_rows],
        label="20-episode moving mean",
    )
    ax.set(xlabel="Training episode", ylabel="Reward")
    ax.legend()
    fig.savefig(output / "reward.png", dpi=160)
    plt.close(fig)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
