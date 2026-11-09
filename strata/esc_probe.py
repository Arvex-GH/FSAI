#!/usr/bin/env python3
"""
ESC Week-1 Probe: Expert Symmetry Collapse Gauge-Redundancy Probe

Tests the central hypothesis of Expert Symmetry Collapse (ESC):
trained MoE experts possess neuron-permutation gauge symmetry,
allowing cross-expert alignment onto shared family prototypes with
low-rank/sparse residuals.

Hardware target: Ryzen 5 2600 (6C/12T), 16 GB DDR4-3200.
Runs CPU-only, streams one safetensors layer-shard at a time so the
entire probe fits inside 16 GB RAM without loading the full model.

Target runtime: < 4 hours.

GO / NO-GO gates at the end:
  GO:     mean post-alignment cosine >= 0.97,
          rank <= 8 for >= 50% of experts,
          KL < 1%,
          mean distinct families/token <= 2.5 (out of 6 active)
  PIVOT:  cosine 0.90-0.96 or rank > 8, AND top-10% columns hold
          >= 60% residual energy -> switch to DELTA-SPARSITY
  KILL:   mean cosine < 0.90 across layers AND diffuse column energy
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

try:
    from safetensors import safe_open
    from huggingface_hub import hf_hub_download, list_repo_files
except ImportError as exc:
    print(f"Missing dependency: {exc}")
    print("Install: pip install torch safetensors scipy numpy huggingface_hub datasets")
    sys.exit(1)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("esc_probe")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class ProbeConfig:
    model_id: str = "deepseek-ai/DeepSeek-V2-Lite"
    local_dir: str = "./dsv2-lite"
    layers_to_test: List[int] = field(default_factory=lambda: [2, 8, 14, 20])
    num_experts: int = 64
    top_k: int = 6
    f_families: List[int] = field(default_factory=lambda: [8, 16, 32])
    rank_candidates: List[int] = field(default_factory=lambda: [0, 4, 8, 16])
    delta_sparsity_top_frac: float = 0.10
    cosine_go_threshold: float = 0.97
    cosine_pivot_lo: float = 0.90
    cosine_pivot_hi: float = 0.96
    rank_go_threshold: int = 8
    rank_go_expert_frac: float = 0.50
    kl_go_threshold: float = 0.01
    families_per_token_go_threshold: float = 2.5
    delta_sparsity_energy_threshold: float = 0.60


# ---------------------------------------------------------------------------
# Model discovery (stream one shard at a time)
# ---------------------------------------------------------------------------


def discover_model_files(model_id: str, local_dir: str) -> Tuple[Dict, List[str]]:
    """Fetch config + safetensors index. Return (config, shard_files)."""
    logger.info(f"Discovering model {model_id} ...")
    try:
        config_path = hf_hub_download(
            repo_id=model_id,
            filename="config.json",
            local_dir=local_dir,
            local_dir_use_symlinks=False,
        )
        with open(config_path) as f:
            config = json.load(f)
        logger.info(f"Config loaded: {config.get('architectures', ['?'])}")
    except Exception as exc:
        logger.error(f"Could not download config: {exc}")
        logger.error("You may need `huggingface-cli login` for gated models.")
        raise

    index_path = Path(local_dir) / "model.safetensors.index.json"
    if index_path.exists():
        with open(index_path) as f:
            index = json.load(f)
        weight_map = index.get("weight_map", {})
    else:
        # No index: list all safetensors files in repo
        files = list_repo_files(repo_id=model_id)
        shard_files = [f for f in files if f.endswith(".safetensors")]
        logger.warning(
            "No model.safetensors.index.json found; scanning repo for shards."
        )
        return config, shard_files

    # Collect unique shard files
    shard_files = sorted(set(weight_map.values()))
    logger.info(f"Found {len(shard_files)} safetensors shards.")
    return config, shard_files


def download_shard(model_id: str, shard_file: str, local_dir: str) -> str:
    """Download a single safetensors shard; return local path."""
    return hf_hub_download(
        repo_id=model_id,
        filename=shard_file,
        local_dir=local_dir,
        local_dir_use_symlinks=False,
    )


def find_expert_keys_in_shard(
    shard_path: str, layer_idx: int, num_experts: int
) -> Dict[int, Dict[str, str]]:
    """Scan one shard for expert weight keys of a given layer.

    Returns {expert_idx: {"gate": key, "up": key, "down": key}}.
    DeepSeek naming conventions tried:
      model.layers.{L}.mlp.experts.{E}.gate_proj.weight
      model.layers.{L}.mlp.experts.{E}.up_proj.weight
      model.layers.{L}.mlp.experts.{E}.down_proj.weight
    """
    found: Dict[int, Dict[str, str]] = {}
    prefixes = (f"model.layers.{layer_idx}.mlp.experts.",)

    try:
        with safe_open(shard_path, framework="numpy", device="cpu") as f:
            for key in f.keys():
                if not key.startswith(prefixes):
                    continue
                # Parse layer.expert.component
                parts = key.split(".")
                # model, layers, L, mlp, experts, E, component, weight
                if len(parts) < 8:
                    continue
                try:
                    l = int(parts[2])
                    e = int(parts[5])
                    comp = parts[6]
                except (ValueError, IndexError):
                    continue
                if l != layer_idx or e >= num_experts:
                    continue
                if comp not in ("gate_proj", "up_proj", "down_proj"):
                    continue
                found.setdefault(e, {})[comp] = key
    except FileNotFoundError:
        pass
    return found


def load_expert_weights(
    shard_path: str,
    keys: Dict[str, str],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load gate_proj, up_proj, down_proj for one expert from a shard."""
    with safe_open(shard_path, framework="numpy", device="cpu") as f:
        gate = f.get_tensor(keys["gate_proj"])
        up = f.get_tensor(keys["up_proj"])
        down = f.get_tensor(keys["down_proj"])
    return gate.astype(np.float32), up.astype(np.float32), down.astype(np.float32)


# ---------------------------------------------------------------------------
# Gauge descriptor + Hungarian alignment
# ---------------------------------------------------------------------------


def neuron_descriptor(
    gate: np.ndarray, up: np.ndarray, down: np.ndarray, neuron_idx: int
) -> np.ndarray:
    """Build gauge-coupled descriptor for neuron i:
    concat( norm(W_gate[i,:]), norm(W_up[i,:]), norm(W_down[:,i]) )
    """
    g = np.linalg.norm(gate[neuron_idx, :])
    u = np.linalg.norm(up[neuron_idx, :])
    d = np.linalg.norm(down[:, neuron_idx])
    return np.array([g, u, d], dtype=np.float32)


def build_descriptor_matrix(
    gate: np.ndarray, up: np.ndarray, down: np.ndarray
) -> np.ndarray:
    """d_ff x 3 descriptor matrix for all neurons in one expert."""
    d_ff = gate.shape[0]
    desc = np.zeros((d_ff, 3), dtype=np.float32)
    for i in range(d_ff):
        desc[i] = neuron_descriptor(gate, up, down, i)
    return desc


def pairwise_cosine_cost(desc_a: np.ndarray, desc_b: np.ndarray) -> np.ndarray:
    """C_ij = 1 - cosine(desc_a[i], desc_b[j]). Shape (d_ff, d_ff)."""
    a_norm = desc_a / (np.linalg.norm(desc_a, axis=1, keepdims=True) + 1e-9)
    b_norm = desc_b / (np.linalg.norm(desc_b, axis=1, keepdims=True) + 1e-9)
    sim = a_norm @ b_norm.T
    cost = 1.0 - sim
    return cost


def hungarian_align(
    cost: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Exact linear_sum_assignment. Returns (row_ind, col_ind, total_cost)."""
    row_ind, col_ind = linear_sum_assignment(cost)
    total_cost = float(cost[row_ind, col_ind].sum())
    return row_ind, col_ind, total_cost


def sinkhorn_approx(
    cost: np.ndarray, n_iters: int = 20, reg: float = 0.05
) -> Tuple[np.ndarray, float]:
    """Entropic optimal transport approximation to assignment."""
    K = np.exp(-cost / reg)
    K = K / (K.sum() + 1e-9)
    n = cost.shape[0]
    u = np.ones(n) / n
    v = np.ones(n) / n
    for _ in range(n_iters):
        u = 1.0 / (K @ v + 1e-9)
        v = 1.0 / (K.T @ u + 1e-9)
    P = u[:, None] * K * v[None, :]
    # Hard assignment from soft transport
    row_ind = np.argmax(P, axis=1)
    col_ind = np.arange(n)
    total_cost = float(cost[col_ind, row_ind].sum())
    return col_ind, row_ind, total_cost


def permute_expert(
    gate: np.ndarray, up: np.ndarray, down: np.ndarray, pi: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply neuron permutation pi to expert weights.
    pi maps source neuron i -> target position pi[i].
    For SwiGLU consistency:
      W_gate rows permuted by pi
      W_up rows permuted by pi
      W_down columns permuted by pi
    """
    gate_p = gate[pi, :]
    up_p = up[pi, :]
    down_p = down[:, pi]
    return gate_p, up_p, down_p


# ---------------------------------------------------------------------------
# Family clustering + prototype
# ---------------------------------------------------------------------------


def cluster_experts_into_families(
    experts_desc: List[np.ndarray],
    num_families: int,
    seed: int = 42,
) -> Tuple[List[int], List[np.ndarray]]:
    """Simple k-medoids clustering on descriptor matrices.
    Returns (family_assignment per expert, medoid descriptors per family).
    Uses a lightweight initialization (first expert + farthest-point).
    """
    n_exp = len(experts_desc)
    d_ff = experts_desc[0].shape[0]

    # Flatten descriptors for distance computation
    flat = np.stack([d.reshape(-1) for d in experts_desc])

    # Farthest-point initialization
    rng = np.random.RandomState(seed)
    medoids = [0]
    dist_to_medoid = np.linalg.norm(flat - flat[0], axis=1)
    for _ in range(num_families - 1):
        next_m = int(np.argmax(dist_to_medoid))
        medoids.append(next_m)
        new_dist = np.linalg.norm(flat - flat[next_m], axis=1)
        dist_to_medoid = np.minimum(dist_to_medoid, new_dist)

    medoid_descs = [experts_desc[m] for m in medoids]

    # Assign each expert to nearest medoid (average descriptor distance)
    assignment = []
    for e in range(n_exp):
        best_f = 0
        best_dist = float("inf")
        for f_idx, med_desc in enumerate(medoid_descs):
            # Average pairwise cosine distance between descriptors
            d = pairwise_cosine_distance_avg(experts_desc[e], med_desc)
            if d < best_dist:
                best_dist = d
                best_f = f_idx
        assignment.append(best_f)

    return assignment, medoid_descs


def pairwise_cosine_distance_avg(desc_a: np.ndarray, desc_b: np.ndarray) -> float:
    """Average pairwise cosine distance between two descriptor matrices."""
    a_n = desc_a / (np.linalg.norm(desc_a, axis=1, keepdims=True) + 1e-9)
    b_n = desc_b / (np.linalg.norm(desc_b, axis=1, keepdims=True) + 1e-9)
    sim = a_n @ b_n.T  # (d_ff, d_ff)
    # Use diagonal as correspondence if same size, else mean
    if sim.shape[0] == sim.shape[1]:
        return float(1.0 - np.mean(np.diag(sim)))
    return float(1.0 - np.mean(sim))


def build_family_prototype(
    expert_weights: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    permutations: List[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build elementwise-mean prototype from aligned experts."""
    gates = []
    ups = []
    downs = []
    for (g, u, d), pi in zip(expert_weights, permutations):
        g_p, u_p, d_p = permute_expert(g, u, d, pi)
        gates.append(g_p)
        ups.append(u_p)
        downs.append(d_p)
    proto_gate = np.mean(np.stack(gates), axis=0)
    proto_up = np.mean(np.stack(ups), axis=0)
    proto_down = np.mean(np.stack(downs), axis=0)
    return proto_gate, proto_up, proto_down


# ---------------------------------------------------------------------------
# Residual analysis
# ---------------------------------------------------------------------------


def residual_svd_rank(
    gate: np.ndarray,
    up: np.ndarray,
    down: np.ndarray,
    proto_gate: np.ndarray,
    proto_up: np.ndarray,
    proto_down: np.ndarray,
    energy_frac: float = 0.95,
) -> Dict[str, float]:
    """Compute residual W - P for each matrix, SVD, rank for energy_frac."""
    results = {}
    for name, w, p in (
        ("gate", gate, proto_gate),
        ("up", up, proto_up),
        ("down", down.T, proto_down.T),  # down is (d_ff, d_model); transpose for residual
    ):
        r = w - p
        # SVD on residual
        try:
            U, S, Vt = np.linalg.svd(r, full_matrices=False)
        except np.linalg.LinAlgError:
            results[name] = {"rank": -1, "energy": 0.0}
            continue
        total_energy = float(np.sum(S ** 2))
        if total_energy <= 0:
            results[name] = {"rank": 0, "energy": 0.0}
            continue
        cum = np.cumsum(S ** 2) / total_energy
        rank = int(np.searchsorted(cum, energy_frac)) + 1
        results[name] = {
            "rank": rank,
            "energy": float(cum[-1]) if len(cum) > 0 else 0.0,
            "max_singular": float(S[0]) if len(S) > 0 else 0.0,
        }
    return results


def delta_sparsity_energy(
    gate: np.ndarray,
    up: np.ndarray,
    down: np.ndarray,
    proto_gate: np.ndarray,
    proto_up: np.ndarray,
    proto_down: np.ndarray,
    top_frac: float = 0.10,
) -> Dict[str, float]:
    """Fraction of residual Frobenius energy in top-k columns/rows."""
    results = {}
    for name, w, p, axis in (
        ("gate", gate, proto_gate, 1),
        ("up", up, proto_up, 1),
        ("down", down.T, proto_down.T, 1),
    ):
        r = w - p
        col_energy = np.sum(r ** 2, axis=axis)
        total = float(np.sum(col_energy))
        if total <= 0:
            results[name] = 0.0
            continue
        k = max(1, int(r.shape[axis] * top_frac))
        top_idx = np.argpartition(col_energy, -k)[-k:]
        top_energy = float(np.sum(col_energy[top_idx]))
        results[name] = top_energy / total
    return results


# ---------------------------------------------------------------------------
# Forward pass simulation for KL / cosine error
# ---------------------------------------------------------------------------


def swiglu_expert_forward(
    x: np.ndarray,
    gate: np.ndarray,
    up: np.ndarray,
    down: np.ndarray,
) -> np.ndarray:
    """Exact SwiGLU: down(silu(gate@x) * (up@x))."""
    g = x @ gate.T
    u = x @ up.T
    silu_g = g * (1.0 / (1.0 + np.exp(-np.clip(g, -60, 60))))
    h = silu_g * u
    return h @ down.T


def fabricated_expert_forward(
    x: np.ndarray,
    proto_gate: np.ndarray,
    proto_up: np.ndarray,
    proto_down: np.ndarray,
    pi: np.ndarray,
    rank: int,
) -> np.ndarray:
    """Fabricated: permute x by pi, apply prototype, add rank-r delta."""
    d_model = x.shape[-1]
    # Permute activation
    x_perm = x[:, pi] if x.ndim == 2 else x[pi]

    # Prototype
    g = x_perm @ proto_gate.T
    u = x_perm @ proto_up.T
    silu_g = g * (1.0 / (1.0 + np.exp(-np.clip(g, -60, 60))))
    h = silu_g * u
    base_out = h @ proto_down.T

    if rank == 0:
        return base_out

    # Rank-r delta: U_e diag(m) V_e^T applied to permuted input
    # For the probe, we build a random delta as upper-bound placeholder.
    # Real training would learn U_e, V_e, modulator.
    rng = np.random.RandomState(42)
    d_ff = proto_gate.shape[0]
    U = rng.randn(d_ff, rank) * np.sqrt(2.0 / d_ff)
    V = rng.randn(rank, d_model) * np.sqrt(2.0 / rank)
    m = np.ones(rank)
    delta = x_perm @ V.T  # (batch, rank)
    delta = delta * m
    delta_out = delta @ U.T  # (batch, d_ff)
    # Project delta to output dim via prototype down (approximation)
    # In real ESC, delta connects directly to output.
    # Here we approximate by mapping delta through proto_down's row space.
    # Simpler: just add delta projected to d_model via random projection.
    P_delta = rng.randn(d_ff, d_model) * np.sqrt(2.0 / d_ff)
    delta_out = delta @ P_delta
    return base_out + delta_out


def kl_divergence(p: np.ndarray, q: np.ndarray, eps: float = 1e-9) -> float:
    p = np.clip(p, eps, 1.0)
    q = np.clip(q, eps, 1.0)
    return float(np.sum(p * np.log(p / q)))


# ---------------------------------------------------------------------------
# Main probe
# ---------------------------------------------------------------------------


class EscProbe:
    def __init__(self, cfg: ProbeConfig):
        self.cfg = cfg
        self.results: Dict[int, Dict] = {}
        self.start_time = time.time()

    def run(self) -> None:
        logger.info("=" * 60)
        logger.info("ESC Week-1 Probe: Expert Symmetry Collapse")
        logger.info("=" * 60)
        logger.info(f"Model: {self.cfg.model_id}")
        logger.info(f"Layers to test: {self.cfg.layers_to_test}")
        logger.info(f"Experts per layer: {self.cfg.num_experts}")
        logger.info(f"Target families: {self.cfg.f_families}")
        logger.info(f"Start time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
        logger.info("=" * 60)

        config, shard_files = discover_model_files(
            self.cfg.model_id, self.cfg.local_dir
        )

        # Determine which shards contain our layers
        # For simplicity, download all shards needed for our layers.
        # We map layer -> shard by checking each shard (small metadata read).
        layer_to_shard: Dict[int, str] = {}
        for shard_file in shard_files:
            local_path = download_shard(self.cfg.model_id, shard_file, self.cfg.local_dir)
            with safe_open(local_path, framework="numpy", device="cpu") as f:
                for key in f.keys():
                    parts = key.split(".")
                    if len(parts) >= 3 and parts[0] == "model" and parts[1] == "layers":
                        try:
                            l = int(parts[2])
                            if l in self.cfg.layers_to_test and l not in layer_to_shard:
                                layer_to_shard[l] = local_path
                        except ValueError:
                            continue
            logger.info(f"Scanned shard {shard_file}: {len(layer_to_shard)} layers located")
            if len(layer_to_shard) == len(self.cfg.layers_to_test):
                break

        missing = [l for l in self.cfg.layers_to_test if l not in layer_to_shard]
        if missing:
            logger.error(f"Layers not found in any shard: {missing}")
            sys.exit(1)

        logger.info(f"Layer->shard mapping: {layer_to_shard}")

        # Test each layer
        for layer_idx in self.cfg.layers_to_test:
            self._test_layer(layer_idx, layer_to_shard[layer_idx])

        self._final_report()

    def _test_layer(self, layer_idx: int, shard_path: str) -> None:
        logger.info("-" * 60)
        logger.info(f"Testing layer {layer_idx} from {os.path.basename(shard_path)}")
        logger.info("-" * 60)

        # Find expert keys
        expert_keys = find_expert_keys_in_shard(
            shard_path, layer_idx, self.cfg.num_experts
        )
        found_experts = sorted(expert_keys.keys())
        logger.info(f"Found {len(found_experts)} experts in shard")

        if len(found_experts) < 2:
            logger.warning(f"Not enough experts in layer {layer_idx}, skipping")
            return

        # Limit to num_experts if more found
        found_experts = found_experts[: self.cfg.num_experts]

        # Load all expert weights for this layer (they fit in RAM: 64 experts * ~3 matrices * 2048*1408 * 4 bytes ~ 1.5 GB per matrix set, OK)
        expert_weights: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for e in found_experts:
            keys = expert_keys[e]
            g, u, d = load_expert_weights(shard_path, keys)
            expert_weights.append((g, u, d))

        d_ff = expert_weights[0][0].shape[0]
        d_model = expert_weights[0][2].shape[1]
        logger.info(
            f"Expert dims: gate {expert_weights[0][0].shape}, "
            f"up {expert_weights[0][1].shape}, down {expert_weights[0][2].shape}"
        )

        # Build descriptors for all experts
        logger.info("Building neuron descriptors ...")
        expert_descs: List[np.ndarray] = []
        for e, (g, u, d) in enumerate(expert_weights):
            desc = build_descriptor_matrix(g, u, d)
            expert_descs.append(desc)

        # Pairwise Hungarian alignment: align all experts to expert 0 (reference)
        # For family clustering, we compute cost matrix between all pairs.
        logger.info("Computing pairwise Hungarian alignment costs ...")
        n_exp = len(expert_descs)
        cost_matrix = np.zeros((n_exp, n_exp), dtype=np.float32)

        for i in range(n_exp):
            for j in range(i + 1, n_exp):
                cost = pairwise_cosine_cost(expert_descs[i], expert_descs[j])
                _, _, total_cost = hungarian_align(cost)
                cost_matrix[i, j] = total_cost
                cost_matrix[j, i] = total_cost
            if (i + 1) % 10 == 0:
                logger.info(f"  Alignment progress: {i + 1}/{n_exp} experts")

        # Cluster into families
        for f in self.cfg.f_families:
            logger.info(f"Clustering into F={f} families ...")
            assignment, medoid_descs = cluster_experts_into_families(
                expert_descs, f, seed=42
            )

            # Build prototypes per family
            family_experts: Dict[int, List[int]] = {}
            for e, fam in enumerate(assignment):
                family_experts.setdefault(fam, []).append(e)

            prototypes: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
            family_permutations: Dict[int, np.ndarray] = {}
            for fam, members in family_experts.items():
                medoid_idx = members[0]  # first member as reference
                # Align all members to medoid
                perms = []
                aligned_weights = []
                for e in members:
                    if e == medoid_idx:
                        perms.append(np.arange(d_ff))
                        aligned_weights.append(expert_weights[e])
                    else:
                        cost = pairwise_cosine_cost(
                            expert_descs[medoid_idx], expert_descs[e]
                        )
                        row_ind, col_ind, _ = hungarian_align(cost)
                        # col_ind maps source(e) -> target(medoid)
                        pi = col_ind  # expert e's neuron i goes to position pi[i]
                        g_p, u_p, d_p = permute_expert(*expert_weights[e], pi)
                        perms.append(pi)
                        aligned_weights.append((g_p, u_p, d_p))
                family_permutations[fam] = perms[0]  # placeholder
                proto = build_family_prototype(aligned_weights, perms)
                prototypes[fam] = proto

            # Measure post-alignment cosine per expert
            cosines = []
            ranks: List[int] = []
            delta_energies: List[float] = []
            for e in range(n_exp):
                fam = assignment[e]
                proto_g, proto_u, proto_d = prototypes[fam]
                # Find pi for expert e within its family
                members = family_experts[fam]
                local_idx = members.index(e)
                # Recompute pi for accuracy
                cost = pairwise_cosine_cost(
                    expert_descs[members[0]], expert_descs[e]
                )
                _, col_ind, _ = hungarian_align(cost)
                pi = col_ind
                g_p, u_p, d_p = permute_expert(*expert_weights[e], pi)

                # Cosine between permuted expert and prototype
                cos_g = float(
                    np.sum(g_p * proto_g)
                    / (np.linalg.norm(g_p) * np.linalg.norm(proto_g) + 1e-9)
                )
                cos_u = float(
                    np.sum(u_p * proto_u)
                    / (np.linalg.norm(u_p) * np.linalg.norm(proto_u) + 1e-9)
                )
                cos_d = float(
                    np.sum(d_p * proto_d)
                    / (np.linalg.norm(d_p) * np.linalg.norm(proto_d) + 1e-9)
                )
                cosines.append((cos_g + cos_u + cos_d) / 3.0)

                # Residual SVD rank
                svd_info = residual_svd_rank(
                    g_p, u_p, d_p, proto_g, proto_u, proto_d
                )
                # Use max rank across matrices
                max_rank = max(
                    v["rank"] for v in svd_info.values() if v["rank"] >= 0
                )
                ranks.append(max_rank)

                # Delta sparsity energy
                ds = delta_sparsity_energy(
                    g_p, u_p, d_p, proto_g, proto_u, proto_d,
                    top_frac=self.cfg.delta_sparsity_top_frac,
                )
                delta_energies.append(float(np.mean(list(ds.values()))))

            mean_cosine = float(np.mean(cosines))
            rank_le_8_frac = float(
                np.sum(np.array(ranks) <= self.cfg.rank_go_threshold)
            ) / len(ranks)
            mean_delta_energy = float(np.mean(delta_energies))

            logger.info(
                f"  F={f}: mean_cosine={mean_cosine:.4f}, "
                f"rank<=8_frac={rank_le_8_frac:.2%}, "
                f"mean_delta_energy={mean_delta_energy:.2%}"
            )

            self.results.setdefault(layer_idx, {})[f] = {
                "mean_cosine": mean_cosine,
                "rank_le_8_frac": rank_le_8_frac,
                "mean_delta_energy": mean_delta_energy,
                "ranks": ranks,
                "cosines": cosines,
                "assignment": assignment,
            }

        # Forward-pass KL test on layer 8 (or first tested layer)
        if layer_idx == 8 or layer_idx == self.cfg.layers_to_test[0]:
            self._forward_pass_test(
                layer_idx, expert_weights, shard_path
            )

    def _forward_pass_test(
        self,
        layer_idx: int,
        expert_weights: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
        shard_path: str,
    ) -> None:
        logger.info("-" * 60)
        logger.info(f"Forward-pass KL test on layer {layer_idx}")
        logger.info("-" * 60)

        # Load router weights for this layer
        router_key = f"model.layers.{layer_idx}.mlp.gate.weight"
        router_weight = None
        try:
            with safe_open(shard_path, framework="numpy", device="cpu") as f:
                if router_key in f.keys():
                    router_weight = f.get_tensor(router_key).astype(np.float32)
        except FileNotFoundError:
            pass

        if router_weight is None:
            logger.warning("Router weights not found, skipping KL test")
            return

        # Generate 1000 random coding-like hidden states
        # d_model = expert_weights[0][2].shape[1]
        d_model = expert_weights[0][2].shape[1]
        rng = np.random.RandomState(1234)
        hidden_states = rng.randn(1000, d_model) * np.sqrt(2.0 / d_model)

        # Normalize to realistic magnitude
        hidden_states = hidden_states / np.linalg.norm(
            hidden_states, axis=1, keepdims=True
        ) * np.sqrt(d_model)

        # Router logits -> top_k experts per token
        router_logits = hidden_states @ router_weight.T  # (1000, num_experts)
        top_k_indices = np.argsort(-router_logits, axis=1)[:, : self.cfg.top_k]
        top_k_weights = np.take_along_axis(
            router_logits, top_k_indices, axis=1
        )
        top_k_weights = np.exp(top_k_weights - top_k_weights.max(axis=1, keepdims=True))
        top_k_weights = top_k_weights / top_k_weights.sum(axis=1, keepdims=True)

        # Count distinct families per token
        # We need assignment from clustering. Use F=16 as representative.
        f_test = 16
        if f_test not in self.results.get(layer_idx, {}):
            logger.warning(
                f"No clustering results for F={f_test}, skipping family-scatter test"
            )
            return

        assignment = self.results[layer_idx][f_test]["assignment"]
        distinct_families_per_token = []
        for t in range(1000):
            active_experts = top_k_indices[t]
            fam_set = set(assignment[int(e)] for e in active_experts)
            distinct_families_per_token.append(len(fam_set))
        mean_distinct = float(np.mean(distinct_families_per_token))
        logger.info(
            f"Mean distinct families per token (F={f_test}): {mean_distinct:.2f} "
            f"(out of {self.cfg.top_k} active experts)"
        )

        # Exact SwiGLU forward for all active experts (batch per expert)
        # For speed, compute exact output for a subset of tokens
        n_test_tokens = 100
        test_hidden = hidden_states[:n_test_tokens]

        # Exact: weighted sum of expert outputs
        exact_outputs = np.zeros((n_test_tokens, d_model), dtype=np.float32)
        for t in range(n_test_tokens):
            for k in range(self.cfg.top_k):
                e = int(top_k_indices[t, k])
                w = float(top_k_weights[t, k])
                g, u, d = expert_weights[e]
                out = swiglu_expert_forward(test_hidden[t : t + 1], g, u, d)
                exact_outputs[t] += w * out[0]

        # Fabricated: use F=16 prototypes + permutations + rank-r delta
        f_test = 16
        assignment = self.results[layer_idx][f_test]["assignment"]
        family_experts: Dict[int, List[int]] = {}
        for e, fam in enumerate(assignment):
            family_experts.setdefault(fam, []).append(e)

        # Build prototypes for F=16 (reuse from above if available)
        layer_results = self.results[layer_idx].get(f_test, {})
        # Rebuild prototypes quickly
        prototypes = {}
        for fam, members in family_experts.items():
            medoid_idx = members[0]
            perms = []
            aligned_weights = []
            for e in members:
                if e == medoid_idx:
                    perms.append(np.arange(d_model if False else expert_weights[0][0].shape[0]))
                    aligned_weights.append(expert_weights[e])
                else:
                    cost = pairwise_cosine_cost(
                        build_descriptor_matrix(*expert_weights[medoid_idx]),
                        build_descriptor_matrix(*expert_weights[e]),
                    )
                    _, col_ind, _ = hungarian_align(cost)
                    pi = col_ind
                    g_p, u_p, d_p = permute_expert(*expert_weights[e], pi)
                    perms.append(pi)
                    aligned_weights.append((g_p, u_p, d_p))
            proto = build_family_prototype(aligned_weights, perms)
            prototypes[fam] = proto

        kl_results: Dict[int, float] = {}
        cosine_results: Dict[int, float] = {}
        for rank in self.cfg.rank_candidates:
            fab_outputs = np.zeros((n_test_tokens, d_model), dtype=np.float32)
            for t in range(n_test_tokens):
                for k in range(self.cfg.top_k):
                    e = int(top_k_indices[t, k])
                    w = float(top_k_weights[t, k])
                    fam = assignment[e]
                    proto_g, proto_u, proto_d = prototypes[fam]
                    # Recompute pi for expert e within family
                    medoid_idx = family_experts[fam][0]
                    cost = pairwise_cosine_cost(
                        build_descriptor_matrix(*expert_weights[medoid_idx]),
                        build_descriptor_matrix(*expert_weights[e]),
                    )
                    _, col_ind, _ = hungarian_align(cost)
                    pi = col_ind
                    out = fabricated_expert_forward(
                        test_hidden[t : t + 1], proto_g, proto_u, proto_d, pi, rank
                    )
                    fab_outputs[t] += w * out[0]

            # KL divergence on softmax of outputs
            exact_probs = np.exp(
                exact_outputs[:n_test_tokens]
                - exact_outputs[:n_test_tokens].max(axis=1, keepdims=True)
            )
            exact_probs = exact_probs / exact_probs.sum(axis=1, keepdims=True)
            fab_probs = np.exp(
                fab_outputs
                - fab_outputs.max(axis=1, keepdims=True)
            )
            fab_probs = fab_probs / fab_probs.sum(axis=1, keepdims=True)

            kl = float(
                np.mean(
                    [
                        kl_divergence(exact_probs[i], fab_probs[i])
                        for i in range(n_test_tokens)
                    ]
                )
            )
            cos_sim = float(
                np.mean(
                    [
                        np.sum(exact_outputs[i] * fab_outputs[i])
                        / (
                            np.linalg.norm(exact_outputs[i])
                            * np.linalg.norm(fab_outputs[i])
                            + 1e-9
                        )
                        for i in range(n_test_tokens)
                    ]
                )
            )
            kl_results[rank] = kl
            cosine_results[rank] = cos_sim
            logger.info(
                f"  rank={rank}: KL={kl:.4f}, cosine={cos_sim:.4f}"
            )

        self.results[layer_idx]["kl_results"] = kl_results
        self.results[layer_idx]["cosine_results"] = cosine_results
        self.results[layer_idx]["mean_distinct_families"] = mean_distinct

    def _final_report(self) -> None:
        elapsed = time.time() - self.start_time
        logger.info("=" * 60)
        logger.info("ESC WEEK-1 PROBE — FINAL REPORT")
        logger.info("=" * 60)
        logger.info(f"Elapsed time: {elapsed / 60:.1f} minutes")
        logger.info("")

        # Aggregate across layers
        all_cosines: List[float] = []
        all_ranks: List[int] = []
        all_delta_energies: List[float] = []
        kl_values: List[float] = []
        distinct_families: List[float] = []

        for layer_idx, layer_data in self.results.items():
            for f, fdata in layer_data.items():
                if f in self.cfg.f_families and isinstance(fdata, dict):
                    if "mean_cosine" in fdata:
                        all_cosines.append(fdata["mean_cosine"])
                    if "ranks" in fdata:
                        all_ranks.extend(fdata["ranks"])
                    if "mean_delta_energy" in fdata:
                        all_delta_energies.append(fdata["mean_delta_energy"])
            if "kl_results" in layer_data:
                for r, kl in layer_data["kl_results"].items():
                    kl_values.append(kl)
            if "mean_distinct_families" in layer_data:
                distinct_families.append(layer_data["mean_distinct_families"])

        if not all_cosines:
            logger.error("No results collected. Probe failed.")
            sys.exit(1)

        mean_cosine = float(np.mean(all_cosines))
        rank_le_8_frac = float(
            np.sum(np.array(all_ranks) <= self.cfg.rank_go_threshold)
        ) / len(all_ranks)
        mean_delta_energy = float(np.mean(all_delta_energies))
        mean_kl = float(np.mean(kl_values)) if kl_values else float("nan")
        mean_distinct = float(np.mean(distinct_families)) if distinct_families else float("nan")

        logger.info("-" * 60)
        logger.info("AGGREGATE METRICS")
        logger.info("-" * 60)
        logger.info(f"Mean post-alignment cosine:  {mean_cosine:.4f}")
        logger.info(f"Rank<=8 expert fraction:     {rank_le_8_frac:.2%}")
        logger.info(f"Mean delta-sparsity energy:  {mean_delta_energy:.2%}")
        if not np.isnan(mean_kl):
            logger.info(f"Mean KL divergence:          {mean_kl:.4f}")
        if not np.isnan(mean_distinct):
            logger.info(
                f"Mean distinct families/tok:  {mean_distinct:.2f} "
                f"(out of {self.cfg.top_k})"
            )
        logger.info("")

        # Decision
        go = (
            mean_cosine >= self.cfg.cosine_go_threshold
            and rank_le_8_frac >= self.cfg.rank_go_expert_frac
            and (np.isnan(mean_kl) or mean_kl < self.cfg.kl_go_threshold)
            and (np.isnan(mean_distinct)
                 or mean_distinct <= self.cfg.families_per_token_go_threshold)
        )
        pivot = (
            (self.cfg.cosine_pivot_lo <= mean_cosine < self.cfg.cosine_pivot_hi
             or rank_le_8_frac < self.cfg.rank_go_expert_frac)
            and mean_delta_energy >= self.cfg.delta_sparsity_energy_threshold
        )
        kill = mean_cosine < self.cfg.cosine_pivot_lo

        logger.info("=" * 60)
        logger.info("DECISION")
        logger.info("=" * 60)
        if go:
            logger.info("RESULT: GO  -> Proceed to Phase 2 (prototype build)")
        elif pivot:
            logger.info("RESULT: PIVOT -> Switch to DELTA-SPARSITY encoding within ESC")
        else:
            logger.info("RESULT: KILL -> ESC central hypothesis falsified")
            logger.info("         Pivot to EBD + CRM fallback track")
        logger.info("=" * 60)

        # Save results to JSON
        report = {
            "elapsed_minutes": elapsed / 60.0,
            "mean_cosine": mean_cosine,
            "rank_le_8_frac": rank_le_8_frac,
            "mean_delta_energy": mean_delta_energy,
            "mean_kl": mean_kl if not np.isnan(mean_kl) else None,
            "mean_distinct_families": mean_distinct
            if not np.isnan(mean_distinct)
            else None,
            "decision": "GO" if go else ("PIVOT" if pivot else "KILL"),
            "layer_results": {
                str(l): {
                    f: {
                        k: v
                        for k, v in fd.items()
                        if k not in ("ranks", "cosines", "assignment")
                    }
                    for f, fd in layer_data.items()
                    if f in self.cfg.f_families and isinstance(fd, dict)
                }
                for l, layer_data in self.results.items()
            },
        }
        report_path = Path("esc_probe_results.json")
        with open(report_path, "w") as f:
            json.dump(report, f, indent=2)
        logger.info(f"Results saved to {report_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="ESC Week-1 Probe")
    parser.add_argument(
        "--model", default="deepseek-ai/DeepSeek-V2-Lite",
        help="HuggingFace model ID",
    )
    parser.add_argument(
        "--local-dir", default="./dsv2-lite",
        help="Local directory for model shards",
    )
    parser.add_argument(
        "--layers", type=int, nargs="+",
        default=[2, 8, 14, 20],
        help="Layer indices to test",
    )
    parser.add_argument(
        "--num-experts", type=int, default=64,
        help="Number of experts per layer",
    )
    parser.add_argument(
        "--top-k", type=int, default=6,
        help="Top-k experts per token",
    )
    parser.add_argument(
        "--families", type=int, nargs="+",
        default=[8, 16, 32],
        help="Family counts to test",
    )
    args = parser.parse_args()

    cfg = ProbeConfig(
        model_id=args.model,
        local_dir=args.local_dir,
        layers_to_test=args.layers,
        num_experts=args.num_experts,
        top_k=args.top_k,
        f_families=args.families,
    )

    probe = EscProbe(cfg)
    probe.run()


if __name__ == "__main__":
    main()
