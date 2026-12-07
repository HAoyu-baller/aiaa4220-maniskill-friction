"""Deterministic, training-only, fixed per-environment friction domains.

The local Generator never consumes NumPy's global RNG or the PPO RNG. M and A
share the same latent quantile/assignment for a given training seed; only the
linear mapping to [low, high] differs. No SAPIEN, Torch, GPU, or gym import.
"""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


DESIGN_VERSION = "fixed-stratified-cube-friction-v1"


def canonical_json_sha256(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def make_domain_spec(training_seed, low=0.5, high=1.5, num_envs=200):
    """One jittered sample per equal-width stratum, randomly assigned to envs."""
    seed, count = int(training_seed), int(num_envs)
    low, high = float(low), float(high)
    if seed not in [0, 1, 2]:
        raise ValueError("Course training seeds are fixed to 0, 1, 2")
    if count != 200:
        raise ValueError("This frozen preparation uses exactly 200 training environments")
    if not np.isfinite([low, high]).all() or not 0 < low <= high:
        raise ValueError("Require finite 0 < low <= high")
    latent_seed = 10000 + seed
    generator = np.random.Generator(np.random.PCG64(latent_seed))
    jitter = generator.random(count)
    assignment = generator.permutation(count)
    quantiles = ((np.arange(count) + jitter) / count)[assignment]
    domains = [dict(env_index=index, stratum_index=int(assignment[index]),
                    latent_quantile=float(quantiles[index]),
                    k=float(low + (high - low) * quantiles[index]))
               for index in range(count)]
    assert len(set(row["stratum_index"] for row in domains)) == count
    spec = dict(design_version=DESIGN_VERSION, training_seed=seed,
                latent_seed=latent_seed, domain_rng_seed=latent_seed,
                rng="numpy.Generator(PCG64)",
                numpy_version=np.__version__, num_envs=count, low=low, high=high,
                sampling="one uniform jitter per stratum, then one independent permutation",
                temporal_sampling="fixed for each environment throughout training; not resampled on reset",
                intervention=["cube static_friction", "cube dynamic_friction"],
                no_runtime_gpu_material_mutation=True,
                effective_contact_coefficient_claim=False, domains=domains,
                latents=quantiles.tolist(), multipliers=[row["k"] for row in domains])
    spec["latent_assignment_sha256"] = canonical_json_sha256([
        {key: row[key] for key in ["env_index", "stratum_index", "latent_quantile"]}
        for row in domains])
    spec["domain_spec_sha256"] = canonical_json_sha256(spec)
    return spec


def build_domain_spec(seed, low, high, num_envs=200):
    """Public preflight/launcher API; alias with the conventional seed name."""
    return make_domain_spec(seed, low, high, num_envs)


def write_domain_spec(spec, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "domain_spec.json").write_text(json.dumps(spec, indent=2) + "\n")
    with (directory / "domains.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "env_index", "stratum_index", "latent_quantile", "k"])
        writer.writeheader()
        writer.writerows(spec["domains"])


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=[0, 1, 2], required=True)
    parser.add_argument("--low", type=float, default=0.5)
    parser.add_argument("--high", type=float, default=1.5)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    spec = make_domain_spec(args.seed, args.low, args.high)
    write_domain_spec(spec, args.output_dir)
    print(json.dumps({"training_seed": args.seed,
                      "domain_spec_sha256": spec["domain_spec_sha256"],
                      "output_dir": str(args.output_dir.resolve())}))


if __name__ == "__main__":
    main()
