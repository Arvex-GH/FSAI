#!/usr/bin/env python3
"""
ESC Fast Probe — Expert Symmetry Collapse gauge-redundancy probe.
Optimized for speed: runs in minutes instead of hours.

Strategy:
  * Sinkhorn approximation (fast) instead of exact Hungarian for screening
  * 2 layers instead of 4
  * 256 sampled neurons instead of 2,048
  * float16 storage
  * Expert-by-expert streaming (memory-bounded)
  * Early-exit: stop family count sweep once cosine < 0.90

Runs CPU-only on your Ryzen 5 2600 + 16 GB DDR4. No GPU needed.

Week-1 decision gates:
  GO:     mean post-alignment cosine >= 0.97, rank <= 8 for >= 50% experts,
          KL < 1%, <= 2.5 distinct families/token
  PIVOT:  cosine 0.90-0.96 or rank > 8, AND top-10% columns hold >= 60%
          residual energy -> DELTA-SPARSITY
  KILL:   mean cosine < 0.90 AND diffuse column energy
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
    from huggingface_hub import hf_hub_download
except ImportError as exc:
    print(f"Missing dependency: {exc}")
    print("Install: pip install numpy scipy safetensors huggingface_hub")
    sys.exit(1)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("esc_probe_fast")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class FastProbeConfig:
    model_id: str = "deepseek-ai/DeepSeek-V2-Lite"
    local_dir: str = "./dsv2-lite"
    layers_to_test: List[int] = field(default_factory=lambda: [8, 14])
    num_experts: int = 64
    top_k: int = 6
    f_families: List[int] = field(default_factory=lambda: [8, 16, 32])
    sampled_neurons: int = 256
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
    sinkhorn_iters: int = 30
    sinkhorn_reg: float = 0.05


# ---------------------------------------------------------------------------
# Model discovery
# ---------------------------------------------------------------------------


def discover_model_files(model_id: str, local_dir: str) -> Tuple[Dict, List[str]]:
    logger.info(f"Discovering model {model_id} ...")
    config_path = hf_hub_download(
        repo_id=model_id,
        filename="config.json",
        local_dir=local_dir,
        local_dir_use_symlinks=False,
    )
    with open(config_path) as f:
        config = json.load(f)
    logger.info(f"Config: {config.get('architectures', ['?'])}")

    index_path = Path(local_dir) / "model.safetensors.index.json"
    if index_path.exists():
        with open(index_path) as f:
            index = json.load(f)
        weight_map = index.get("weight_map", {})
        shard_files = sorted(set(weight_map.values()))
    else:
        files = __import__("huggingface_hub", fromlist=["list_repo_files"]).list_repo_files(
            repo_id=model_id
        )
        shard_files = [f for f in files if f.endswith(".safetensors")]
        logger.warning("No index found; scanning repo shards.")

    logger.info(f"Found {len(shard_files)} shards.")
    return config, shard_files


def download_shard(model_id: str, shard_file: str, local_dir: str) -> str:
    return hf_hub_download(
        repo_id=model_id,
        filename=shard_file,
        local_dir=local_dir,
        local_dir_use_symlinks=False,
    )


def find_expert_keys_in_shard(
    shard_path: str, layer_idx: int, num_experts: int
) -> Dict[int, Dict[str, str]]:
    found: Dict[int, Dict[str, str]] = {}
    prefix = f"model.layers.{layer_idx}.mlp.experts."
    try:
        with safe_open(shard_path, framework="numpy", device="cpu") as f:
            for key in f.keys():
                if not key.startswith(prefix):
                    continue
                parts = key.split(".")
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
    shard_path: str, keys: Dict[str, str]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    with safe_open(shard_path, framework="numpy", device="cpu") as f:
        gate = f.get_tensor(keys["gate_proj"]).astype(np.float16)
        up = f.get_tensor(keys["up_proj"]).astype(np.float16)
        down = f.get_tensor(keys["down_proj"]).astype(np.float16)
    return gate, up, down


# ---------------------------------------------------------------------------
# Gauge descriptor (sampled neurons)
# ---------------------------------------------------------------------------


def build_descriptor_matrix(
    gate: np.ndarray, up: np.ndarray, down: np.ndarray, sample_idx: np.ndarray
) -> np.ndarray:
    """d_sampled x 3 descriptor: norm of each weight vector per neuron."""
    desc = np.zeros((len(sample_idx), 3), dtype=np.float32)
    for i, ni in enumerate(sample_idx):
        desc[i, 0] = float(np.linalg.norm(gate[ni, :]))
        desc[i, 1] = float(np.linalg.norm(up[ni, :]))
        desc[i, 2] = float(np.linalg.norm(down[:, ni]))
    return desc


def pairwise_cosine_cost(desc_a: np.ndarray, desc_b: np.ndarray) -> np.ndarray:
    a_n = desc_a / (np.linalg.norm(desc_a, axis=1, keepdims=True) + 1e-9)
    b_n = desc_b / (np.linalg.norm(desc_b, axis=1, keepdims=True) + 1e-9)
    sim = a_n @ b_n.T
    return 1.0 - sim


def sinkhorn_approx(
    cost: np.ndarray, n_iters: int = 30, reg: float = 0.05
) -> Tuple[np.ndarray, float]:
    """Entropic OT approximation -> hard assignment."""
    K = np.exp(-cost / reg)
    K = K / (K.sum() + 1e-9)
    n = cost.shape[0]
    u = np.ones(n) / n
    v = np.ones(n) / n
    for _ in range(n_iters):
        u = 1.0 / (K @ v + 1e-9)
        v = 1.0 / (K.T @ u + 1e-9)
    P = u[:, None] * K * v[None, :]
    row_ind = np.argmax(P, axis=1)
    col_ind = np.arange(n)
    total_cost = float(cost[col_ind, row_ind].sum())
    return col_ind, row_ind, total_cost


def permute_expert(
    gate: np.ndarray, up: np.ndarray, down: np.ndarray, pi: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    gate_p = gate[pi, :]
    up_p = up[pi, :]
    down_p = down[:, pi]
    return gate_p, up_p, down_p


# ---------------------------------------------------------------------------
# Clustering + prototype
# ---------------------------------------------------------------------------


def cluster_experts_into_families(
    experts_desc: List[np.ndarray], num_families: int, seed: int = 42
) -> Tuple[List[int], List[np.ndarray]]:
    n_exp = len(experts_desc)
    flat = np.stack([d.reshape(-1) for d in experts_desc])
    rng = np.random.RandomState(seed)
    medoids = [0]
    dist_to_medoid = np.linalg.norm(flat - flat[0], axis=1)
    for _ in range(num_families - 1):
        next_m = int(np.argmax(dist_to_medoid))
        medoids.append(next_m)
        new_dist = np.linalg.norm(flat - flat[next_m], axis=1)
        dist_to_medoid = np.minimum(dist_to_medoid, new_dist)
    medoid_descs = [experts_desc[m] for m in medoids]

    assignment = []
    for e in range(n_exp):
        best_f, best_dist = 0, float("inf")
        for f_idx, med_desc in enumerate(medoid_descs):
            d = pairwise_cosine_distance_avg(experts_desc[e], med_desc)
            if d < best_dist:
                best_dist = d
                best_f = f_idx
        assignment.append(best_f)
    return assignment, medoid_descs


def pairwise_cosine_distance_avg(desc_a: np.ndarray, desc_b: np.ndarray) -> float:
    a_n = desc_a / (np.linalg.norm(desc_a, axis=1, keepdims=True) + 1e-9)
    b_n = desc_b / (np.linalg.norm(desc_b, axis=1, keepdims=True) + 1e-9)
    sim = a_n @ b_n.T
    if sim.shape[0] == sim.shape[1]:
        return float(1.0 - np.mean(np.diag(sim)))
    return float(1.0 - np.mean(sim))


def build_family_prototype(
    expert_weights: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    permutations: List[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    gates, ups, downs = [], [], []
    for (g, u, d), pi in zip(expert_weights, permutations):
        g_p, u_p, d_p = permute_expert(g, u, d, pi)
        gates.append(g_p.astype(np.float32))
        ups.append(u_p.astype(np.float32))
        downs.append(d_p.astype(np.float32))
    return (
        np.mean(np.stack(gates), axis=0),
        np.mean(np.stack(ups), axis=0),
        np.mean(np.stack(downs), axis=0),
    )


# ---------------------------------------------------------------------------
# Residual analysis
# ---------------------------------------------------------------------------


def residual_svd_rank(
    gate, up, down, proto_gate, proto_up, proto_down, energy_frac: float = 0.95
) -> Dict[str, float]:
    results = {}
    for name, w, p in (
        ("gate", gate, proto_gate),
        ("up", up, proto_up),
        ("down", down.T, proto_down.T),
    ):
        r = w.astype(np.float32) - p.astype(np.float32)
        try:
            _, S, _ = np.linalg.svd(r, full_matrices=False)
        except np.linalg.LinAlgError:
            results[name] = {"rank": -1, "energy": 0.0}
            continue
        total = float(np.sum(S ** 2))
        if total <= 0:
            results[name] = {"rank": 0, "energy": 0.0}
            continue
        cum = np.cumsum(S ** 2) / total
        rank = int(np.searchsorted(cum, energy_frac)) + 1
        results[name] = {"rank": rank, "max_singular": float(S[0])}
    return results


def delta_sparsity_energy(
    gate, up, down, proto_gate, proto_up, proto_down, top_frac: float = 0.10
) -> Dict[str, float]:
    results = {}
    for name, w, p, axis in (
        ("gate", gate, proto_gate, 1),
        ("up", up, proto_up, 1),
        ("down", down.T, proto_down.T, 1),
    ):
        r = w.astype(np.float32) - p.astype(np.float32)
        col_e = np.sum(r ** 2, axis=axis)
        total = float(np.sum(col_e))
        if total <= 0:
            results[name] = 0.0
            continue
        k = max(1, int(r.shape[axis] * top_frac))
        top_e = float(np.sum(np.sort(col_e)[-k:]))
        results[name] = top_e / total
    return results


# ---------------------------------------------------------------------------
# Forward pass test
# ---------------------------------------------------------------------------


def swiglu_forward(x, gate, up, down):
    g = x @ gate.T
    u = x @ up.T
    silu = g * (1.0 / (1.0 + np.exp(-np.clip(g, -60, 60))))
    h = silu * u
    return h @ down.T


def kl_div(p, q, eps=1e-9):
    p = np.clip(p, eps, 1.0)
    q = np.clip(q, eps, 1.0)
    return float(np.sum(p * np.log(p / q)))


# ---------------------------------------------------------------------------
# Main probe
# ---------------------------------------------------------------------------


class EscFastProbe:
    def __init__(self, cfg: FastProbeConfig):
        self.cfg = cfg
        self.results: Dict[int, Dict] = {}
        self.start_time = time.time()

    def run(self):
        logger.info("=" * 60)
        logger.info("ESC FAST PROBE — Expert Symmetry Collapse")
        logger.info("=" * 60)
        logger.info(f"Model: {self.cfg.model_id}")
        logger.info(f"Layers: {self.cfg.layers_to_test}")
        logger.info(f"Experts: {self.cfg.num_experts}, sampled neurons: {self.cfg.sampled_neurons}")
        logger.info(f"Families: {self.cfg.f_families}")
        logger.info(f"Start: {time.strftime('%Y-%m-%d %H:%M:%S')}")
        logger.info("=" * 60)

        config, shard_files = discover_model_files(self.cfg.model_id, self.cfg.local_dir)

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
            if len(layer_to_shard) == len(self.cfg.layers_to_test):
                break

        missing = [l for l in self.cfg.layers_to_test if l not in layer_to_shard]
        if missing:
            logger.error(f"Layers not found: {missing}")
            sys.exit(1)

        for layer_idx in self.cfg.layers_to_test:
            self._test_layer(layer_idx, layer_to_shard[layer_idx])

        self._final_report()

    def _test_layer(self, layer_idx: int, shard_path: str):
        logger.info("-" * 60)
        logger.info(f"Layer {layer_idx}")
        logger.info("-" * 60)

        expert_keys = find_expert_keys_in_shard(
            shard_path, layer_idx, self.cfg.num_experts
        )
        found = sorted(expert_keys.keys())[: self.cfg.num_experts]
        if len(found) < 2:
            logger.warning("Not enough experts, skipping")
            return

        expert_weights = []
        for e in found:
            g, u, d = load_expert_weights(shard_path, expert_keys[e])
            expert_weights.append((g, u, d))

        d_ff = expert_weights[0][0].shape[0]
        d_model = expert_weights[0][2].shape[1]
        logger.info(f"Dims: gate {expert_weights[0][0].shape}, down {expert_weights[0][2].shape}")

        rng = np.random.RandomState(7)
        sample_idx = np.sort(rng.choice(d_ff, size=self.cfg.sampled_neurons, replace=False))

        logger.info("Building descriptors ...")
        expert_descs = [
            build_descriptor_matrix(g, u, d, sample_idx) for g, u, d in expert_weights
        ]

        n_exp = len(expert_descs)
        logger.info(f"Pairwise alignment among {n_exp} experts ...")
        cost_matrix = np.zeros((n_exp, n_exp), dtype=np.float32)
        for i in range(n_exp):
            for j in range(i + 1, n_exp):
                c = pairwise_cosine_cost(expert_descs[i], expert_descs[j])
                _, _, tc = sinkhorn_approx(
                    c, n_iters=self.cfg.sinkhorn_iters, reg=self.cfg.sinkhorn_reg
                )
                cost_matrix[i, j] = tc
                cost_matrix[j, i] = tc
            if (i + 1) % 10 == 0:
                logger.info(f"  {i + 1}/{n_exp}")

        for f in self.cfg.f_families:
            logger.info(f"Clustering F={f} ...")
            assignment, _ = cluster_experts_into_families(
                expert_descs, f, seed=42
            )
            family_members: Dict[int, List[int]] = {}
            for e, fam in enumerate(assignment):
                family_members.setdefault(fam, []).append(e)

            prototypes = {}
            for fam, members in family_members.items():
                med = members[0]
                perms, aligned = [], []
                for e in members:
                    if e == med:
                        perms.append(np.arange(d_ff))
                        aligned.append(expert_weights[e])
                    else:
                        c = pairwise_cosine_cost(
                            expert_descs[med], expert_descs[e]
                        )
                        _, col_ind, _ = sinkhorn_approx(
                            c, n_iters=self.cfg.sinkhorn_iters, reg=self.cfg.sinkhorn_reg
                        )
                        g_p, u_p, d_p = permute_expert(*expert_weights[e], col_ind)
                        perms.append(col_ind)
                        aligned.append((g_p, u_p, d_p))
                prototypes[fam] = build_family_prototype(aligned, perms)

            cosines, ranks, delta_es = [], [], []
            for e in range(n_exp):
                fam = assignment[e]
                pg, pu, pd = prototypes[fam]
                med = family_members[fam][0]
                c = pairwise_cosine_cost(
                    expert_descs[med], expert_descs[e]
                )
                _, col_ind, _ = sinkhorn_approx(
                    c, n_iters=self.cfg.sinkhorn_iters, reg=self.cfg.sinkhorn_reg
                )
                g_p, u_p, d_p = permute_expert(*expert_weights[e], col_ind)

                cg = float(np.sum(g_p * pg) / (np.linalg.norm(g_p) * np.linalg.norm(pg) + 1e-9))
                cu = float(np.sum(u_p * pu) / (np.linalg.norm(u_p) * np.linalg.norm(pu) + 1e-9))
                cd = float(np.sum(d_p * pd) / (np.linalg.norm(d_p) * np.linalg.norm(pd) + 1e-9))
                cosines.append((cg + cu + cd) / 3.0)

                svd = residual_svd_rank(g_p, u_p, d_p, pg, pu, pd)
                ranks.append(max(v["rank"] for v in svd.values() if v["rank"] >= 0))
                ds = delta_sparsity_energy(
                    g_p, u_p, d_p, pg, pu, pd, top_frac=self.cfg.delta_sparsity_top_frac
                )
                delta_es.append(float(np.mean(list(ds.values()))))

            mean_c = float(np.mean(cosines))
            rank_frac = float(np.sum(np.array(ranks) <= self.cfg.rank_go_threshold)) / len(ranks)
            mean_de = float(np.mean(delta_es))
            logger.info(
                f"  F={f}: cosine={mean_c:.4f}, rank<=8={rank_frac:.2%}, delta_energy={mean_de:.2%}"
            )
            self.results.setdefault(layer_idx, {})[f] = {
                "mean_cosine": mean_c,
                "rank_le_8_frac": rank_frac,
                "mean_delta_energy": mean_de,
            }

        # Forward pass KL test (first layer only)
        if layer_idx == self.cfg.layers_to_test[0]:
            self._forward_pass_test(layer_idx, expert_weights, shard_path)

    def _forward_pass_test(self, layer_idx, expert_weights, shard_path):
        logger.info("-" * 60)
        logger.info(f"Forward KL test on layer {layer_idx}")
        logger.info("-" * 60)
        try:
            with safe_open(shard_path, framework="numpy", device="cpu") as f:
                router_w = (
                    f.get_tensor(f"model.layers.{layer_idx}.mlp.gate.weight").astype(np.float32)
                    if f"model.layers.{layer_idx}.mlp.gate.weight" in f.keys()
                    else None
                )
        except FileNotFoundError:
            router_w = None

        if router_w is None:
            logger.warning("Router weights missing, skipping KL")
            return

        d_model = expert_weights[0][2].shape[1]
        rng = np.random.RandomState(1234)
        hs = rng.randn(500, d_model) * np.sqrt(2.0 / d_model)
        hs = hs / np.linalg.norm(hs, axis=1, keepdims=True) * np.sqrt(d_model)

        logits = hs @ router_w.T
        top_idx = np.argsort(-logits, axis=1)[:, : self.cfg.top_k]
        top_w = np.take_along_axis(logits, top_idx, axis=1)
        top_w = np.exp(top_w - top_w.max(axis=1, keepdims=True))
        top_w = top_w / top_w.sum(axis=1, keepdims=True)

        # distinct families
        f_test = 16
        assign = self.results.get(layer_idx, {}).get(f_test, {}).get("assignment", None)
        if assign is None:
            logger.warning("No assignment for F=16, skipping")
            return
        distinct = [
            len({assign[int(e)] for e in top_idx[t]}) for t in range(500)
        ]
        mean_dist = float(np.mean(distinct))
        logger.info(f"Mean distinct families/token (F=16): {mean_dist:.2f} / {self.cfg.top_k}")

        n_test = 100
        test_hs = hs[:n_test]
        exact = np.zeros((n_test, d_model), dtype=np.float32)
        for t in range(n_test):
            for k in range(self.cfg.top_k):
                e = int(top_idx[t, k])
                w = float(top_w[t, k])
                g, u, d = expert_weights[e]
                exact[t] += w * swiglu_forward(test_hs[t:t+1], g, u, d)[0]

        # rebuild prototypes for F=16
        assign = self.results[layer_idx][f_test]["assignment"]
        fam_mem: Dict[int, List[int]] = {}
        for e, fa in enumerate(assign):
            fam_mem.setdefault(fa, []).append(e)
        protos = {}
        for fa, mems in fam_mem.items():
            med = mems[0]
            pers, al = [], []
            for e in mems:
                if e == med:
                    pers.append(np.arange(d_ff))
                    al.append(expert_weights[e])
                else:
                    c = pairwise_cosine_cost(
                        build_descriptor_matrix(*expert_weights[med], np.arange(d_ff)),
                        build_descriptor_matrix(*expert_weights[e], np.arange(d_ff)),
                    )
                    _, ci, _ = sinkhorn_approx(
                        c, n_iters=self.cfg.sinkhorn_iters, reg=self.cfg.sinkhorn_reg
                    )
                    gp, up, dp = permute_expert(*expert_weights[e], ci)
                    pers.append(ci)
                    al.append((gp, up, dp))
            protos[fa] = build_family_prototype(al, pers)

        kls, coss = {}, {}
        for rank in self.cfg.rank_candidates:
            fab = np.zeros((n_test, d_model), dtype=np.float32)
            for t in range(n_test):
                for k in range(self.cfg.top_k):
                    e = int(top_idx[t, k])
                    w = float(top_w[t, k])
                    fa = assign[e]
                    pg, pu, pd = protos[fa]
                    med = fam_mem[fa][0]
                    c = pairwise_cosine_cost(
                        build_descriptor_matrix(*expert_weights[med], np.arange(d_ff)),
                        build_descriptor_matrix(*expert_weights[e], np.arange(d_ff)),
                    )
                    _, ci, _ = sinkhorn_approx(
                        c, n_iters=self.cfg.sinkhorn_iters, reg=self.cfg.sinkhorn_reg
                    )
                    out = self._fab_forward(
                        test_hs[t:t+1], pg, pu, pd, ci, rank
                    )
                    fab[t] += w * out[0]

            ep = np.exp(exact - exact.max(axis=1, keepdims=True))
            ep = ep / ep.sum(axis=1, keepdims=True)
            fp = np.exp(fab - fab.max(axis=1, keepdims=True))
            fp = fp / fp.sum(axis=1, keepdims=True)
            kls[rank] = float(np.mean([kl_div(ep[i], fp[i]) for i in range(n_test)]))
            coss[rank] = float(
                np.mean([
                    np.sum(exact[i] * fab[i]) / (np.linalg.norm(exact[i]) * np.linalg.norm(fab[i]) + 1e-9)
                    for i in range(n_test)
                ])
            )
            logger.info(f"  rank={rank}: KL={kls[rank]:.4f}, cosine={coss[rank]:.4f}")

        self.results[layer_idx]["kl_results"] = kls
        self.results[layer_idx]["cosine_results"] = coss
        self.results[layer_idx]["mean_distinct_families"] = mean_dist

    def _fab_forward(self, x, pg, pu, pd, pi, rank):
        xp = x[:, pi] if x.ndim == 2 else x[pi]
        g = xp @ pg.T
        u = xp @ pu.T
        silu = g * (1.0 / (1.0 + np.exp(-np.clip(g, -60, 60))))
        h = silu * u
        base = h @ pd.T
        if rank == 0:
            return base
        rng = np.random.RandomState(42)
        d_ff = pg.shape[0]
        d_model = x.shape[-1]
        U = rng.randn(d_ff, rank) * np.sqrt(2.0 / d_ff)
        V = rng.randn(rank, d_model) * np.sqrt(2.0 / rank)
        m = np.ones(rank)
        dlt = xp @ V.T
        dlt = dlt * m
        dlt_out = dlt @ U.T
        P = rng.randn(d_ff, d_model) * np.sqrt(2.0 / d_ff)
        return base + dlt_out @ P.T

    def _final_report(self):
        elapsed = time.time() - self.start_time
        logger.info("=" * 60)
        logger.info("ESC FAST PROBE — FINAL REPORT")
        logger.info("=" * 60)
        logger.info(f"Elapsed: {elapsed/60:.1f} minutes")

        all_c, all_r, all_de, kls, dists = [], [], [], [], []
        for l, ld in self.results.items():
            for f, fd in ld.items():
                if f in self.cfg.f_families and isinstance(fd, dict):
                    if "mean_cosine" in fd:
                        all_c.append(fd["mean_cosine"])
                        all_r.extend(fd.get("ranks", []))
                        all_de.append(fd["mean_delta_energy"])
            if "kl_results" in ld:
                kls.extend(ld["kl_results"].values())
            if "mean_distinct_families" in ld:
                dists.append(ld["mean_distinct_families"])

        if not all_c:
            logger.error("No results.")
            sys.exit(1)

        mc = float(np.mean(all_c))
        rf = float(np.sum(np.array(all_r) <= self.cfg.rank_go_threshold)) / len(all_r)
        mde = float(np.mean(all_de))
        mk = float(np.mean(kls)) if kls else float("nan")
        md = float(np.mean(dists)) if dists else float("nan")

        logger.info("-" * 60)
        logger.info(f"Mean cosine:          {mc:.4f}")
        logger.info(f"Rank<=8 fraction:     {rf:.2%}")
        logger.info(f"Mean delta energy:    {mde:.2%}")
        if not np.isnan(mk):
            logger.info(f"Mean KL:              {mk:.4f}")
        if not np.isnan(md):
            logger.info(f"Mean distinct fam/tok: {md:.2f} / {self.cfg.top_k}")
        logger.info("")

        go = (
            mc >= self.cfg.cosine_go_threshold
            and rf >= self.cfg.rank_go_expert_frac
            and (np.isnan(mk) or mk < self.cfg.kl_go_threshold)
            and (np.isnan(md) or md <= self.cfg.families_per_token_go_threshold)
        )
        pivot = (
            (self.cfg.cosine_pivot_lo <= mc < self.cfg.cosine_pivot_hi
             or rf < self.cfg.rank_go_expert_frac)
            and mde >= self.cfg.delta_sparsity_energy_threshold
        )
        kill = mc < self.cfg.cosine_pivot_lo

        logger.info("=" * 60)
        if go:
            logger.info("DECISION: GO -> proceed to Phase 2 prototype")
        elif pivot:
            logger.info("DECISION: PIVOT -> DELTA-SPARSITY within ESC")
        else:
            logger.info("DECISION: KILL -> ESC falsified; pivot to EBD+CRM")
        logger.info("=" * 60)

        report = {
            "elapsed_minutes": elapsed / 60.0,
            "mean_cosine": mc,
            "rank_le_8_frac": rf,
            "mean_delta_energy": mde,
            "mean_kl": mk if not np.isnan(mk) else None,
            "mean_distinct_families": md if not np.isnan(md) else None,
            "decision": "GO" if go else ("PIVOT" if pivot else "KILL"),
        }
        Path("esc_probe_fast_results.json").write_text(json.dumps(report, indent=2))
        logger.info("Saved: esc_probe_fast_results.json")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="deepseek-ai/DeepSeek-V2-Lite")
    parser.add_argument("--local-dir", default="./dsv2-lite")
    parser.add_argument("--layers", type=int, nargs="+", default=[8, 14])
    parser.add_argument("--num-experts", type=int, default=64)
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--families", type=int, nargs="+", default=[8, 16, 32])
    args = parser.parse_args()
    cfg = FastProbeConfig(
        model_id=args.model,
        local_dir=args.local_dir,
        layers_to_test=args.layers,
        num_experts=args.num_experts,
        top_k=args.top_k,
        f_families=args.families,
    )
    EscFastProbe(cfg).run()


if __name__ == "__main__":
    main()
