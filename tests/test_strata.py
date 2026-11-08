"""Tests for the STRATA prototype.

Offline, deterministic, no API keys, no network.
"""

import numpy as np
import pytest

from strata.engine import StratifiedEngine, EngineConfig
from strata.models import TokenDifficulty, EngineStats
from strata.router import MicroRouter, RouterConfig
from strata.strata import Stratum, StratumConfig, AttentionBlock, ConfidenceHead
from strata.draft import SpeculativeDraft
from strata.kv import TieredKVCache
from strata.timing import RooflineModel, Hardware, ModelSpec, Workload


def test_engine_build_and_generate():
    cfg = EngineConfig(vocab_size=32, dim=16, n_heads=2, n_layers=4,
                       strata=("early", "mid", "late"), draft_k=2,
                       bandwidth_gb_s=50.0)
    eng = StratifiedEngine(cfg, seed=7)
    eng.load_weights(dummy=True)
    out = eng.generate(prompt_ids=[1, 2, 3], max_new_tokens=8, temperature=1.0)
    assert len(out) == 8
    assert all(0 <= t < 32 for t in out)
    assert eng.stats.tokens == 8


def test_router_output_range():
    router = MicroRouter(RouterConfig(dim=8, hidden=8), seed=0)
    hidden = np.random.RandomState(1).randn(8)
    d = router.classify(hidden)
    assert d in (TokenDifficulty.EASY, TokenDifficulty.MEDIUM, TokenDifficulty.HARD)
    probs = router.forward(hidden)
    assert probs.shape == (3,)
    assert abs(probs.sum() - 1.0) < 1e-5


def test_stratum_forward_shapes():
    stratum = Stratum(StratumConfig(stratum_id=0, n_layers=2, dim=8, n_heads=2), seed=3)
    x = np.random.RandomState(5).randn(4, 8)
    out, bytes_moved = stratum.forward(x, now=0.0)
    assert out.shape == x.shape
    assert bytes_moved >= 0.0


def test_confidence_head_range():
    head = ConfidenceHead(dim=8, seed=0)
    hidden = np.random.RandomState(1).randn(8)
    c = head(hidden)
    assert 0.0 <= c <= 1.0


def test_draft_hit_rate_bounds():
    stratum = Stratum(StratumConfig(stratum_id=0, n_layers=1, dim=8, n_heads=2), seed=1)
    draft = SpeculativeDraft(stratum, k=2)
    hidden = np.random.RandomState(2).randn(2, 8)
    proposals = draft.draft(hidden, steps=2)
    assert len(proposals) == 2
    accepted = draft.verify(proposals[0], proposals[0])
    assert accepted is True
    assert 0.0 <= draft.hit_rate <= 1.0


def test_kv_cache_compresses():
    kv = TieredKVCache(dim=8, window=2, seed=0)
    rng = np.random.RandomState(3)
    for i in range(10):
        k = rng.randn(8)
        v = rng.randn(8)
        kv.append(k, v, step=i)
    assert kv.n_full() <= kv.window
    assert kv.n_summaries() >= 1


def test_roofline_speedup_above_one():
    hw = Hardware(name="test", bandwidth_gb_s=50.0)
    model = ModelSpec(name="test", total_param_bytes=3.5e9,
                      stratum_fractions=(1 / 3, 1 / 3, 1 / 3))
    wl = Workload(class_shares=(0.60, 0.30, 0.10))
    r = RooflineModel(hw, model, wl).evaluate()
    assert r.speedup > 1.0
    assert r.tps_strata > r.tps_dense
    assert r.bytes_per_token_strata < r.bytes_per_token_dense


def test_roofline_report_runs():
    hw = Hardware(name="test", bandwidth_gb_s=50.0)
    model = ModelSpec(name="test", total_param_bytes=3.5e9)
    wl = Workload()
    report = RooflineModel(hw, model, wl).report()
    assert "t/s" in report
    assert "Speedup" in report


def test_stats_blended_tps():
    s = EngineStats()
    s.tokens = 100
    s.total_latency_ms = 1000.0
    assert abs(s.blended_tps - 100.0) < 1e-6
    s.total_bytes_moved = 500.0
    assert abs(s.avg_bytes_per_token - 5.0) < 1e-6
