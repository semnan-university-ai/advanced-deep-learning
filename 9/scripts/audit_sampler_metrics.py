import argparse
import json
import math
from pathlib import Path

import torch
from torchmetrics.image.kid import KernelInceptionDistance


def observed_fid(real, fake):
    real = real.double()
    fake = fake.double()
    delta = (real.mean(0) - fake.mean(0)).square().sum()
    a = (real - real.mean(0)) / math.sqrt(len(real) - 1)
    b = (fake - fake.mean(0)) / math.sqrt(len(fake) - 1)
    return (
        (
            delta
            + a.square().sum()
            + b.square().sum()
            - 2 * torch.linalg.svdvals(a @ b.T).sum()
        )
        .clamp_min(0)
        .item()
    )


def audit(root):
    results = []
    for run in sorted(
        [*root.glob("cifar-ddpm-*-full"), *root.glob("celeba-ddpm-full")]
    ):
        if json.loads((run / "status.json").read_text())["state"] != "passed":
            continue
        real = torch.load(
            run / "real-inception-features.pt", map_location="cpu", weights_only=True
        )
        rows = json.loads((run / "metrics.json").read_text())
        expected = {
            (sampler, steps)
            for sampler in ("DDPM", "DDIM")
            for steps in (10, 20, 50, 100, 200)
        }
        assert (
            len(rows) == len(expected)
            and {(r["sampler"], r["steps"]) for r in rows} == expected
        )
        for row in rows:
            stem = f"{row['sampler'].lower()}-{row['steps']}"
            fake = torch.load(
                run / f"{stem}-inception-features.pt",
                map_location="cpu",
                weights_only=True,
            )
            assert (
                len(real) == len(fake) == row["samples"]
                and fake.shape[1] == real.shape[1] == 2048
            )
            assert torch.isfinite(real).all() and torch.isfinite(fake).all()
            fid = observed_fid(real, fake)
            kid = KernelInceptionDistance(
                feature=torch.nn.Identity(), subsets=30, subset_size=min(32, len(fake))
            )
            kid.update(real, real=True)
            kid.update(fake, real=False)
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(row["seed"] + 5)
                mean, std = kid.compute()
            recomputed = {"fid": fid, "kid_mean": mean.item(), "kid_std": std.item()}
            for name, value in recomputed.items():
                if not math.isclose(row[name], value, rel_tol=1e-6, abs_tol=1e-6):
                    raise ValueError(
                        f"{run.name}/{stem}: {name} differs: {row[name]} vs {value}"
                    )
            results.append(
                {
                    "run": run.name,
                    "sampler": row["sampler"],
                    "steps": row["steps"],
                    **recomputed,
                }
            )
    if not results:
        raise ValueError("No passed pixel-space sampler runs were available.")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    results = audit(args.root)
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    print(f"Independently recomputed {len(results)} sampler metric rows.")


if __name__ == "__main__":
    main()
