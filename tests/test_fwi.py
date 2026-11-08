"""Tests for FWI (Weight Fabrication Inference).

Offline, deterministic, no API keys, no network.
"""

import numpy as np
import pytest

from strata.fabricator import WeightFabricator, FabricatorConfig
from strata.fwiengine import FWIEngine, FWIConfig


def test_fabricator_forward_shapes():
    cfg = FabricatorConfig(dim=256, rank=8, modulator_hidden=16, seed=0)
    fab = WeightFabricator(cfg, layer_seed=1)
    x = np.random.RandomState(2).randn(4, 256)
    context = np.random.RandomState(3).randn(256)
    out = fab.forward(x, context)
    assert out.shape == x.shape


def test_fabricator_storage_tiny():
    cfg = FabricatorConfig(dim=256, rank=8, modulator_hidden=16, seed=0)
    fab = WeightFabricator(cfg, layer_seed=1)
    stored = fab.n_stored_bytes()
    dense = fab.n_equivalent_dense_bytes()
    assert stored < dense
    assert fab.stored_vs_dense_ratio() < 1.0
    # At realistic dims, stored is meaningfully smaller than dense.
    assert stored < dense / 2


def test_fabricator_deterministic_base():
    cfg = FabricatorConfig(dim=256, rank=8, modulator_hidden=16, seed=42)
    fab1 = WeightFabricator(cfg, layer_seed=7)
    fab2 = WeightFabricator(cfg, layer_seed=7)
    x = np.random.RandomState(1).randn(2, 256)
    ctx = np.random.RandomState(2).randn(256)
    out1 = fab1.forward(x, ctx)
    out2 = fab2.forward(x, ctx)
    assert np.allclose(out1, out2)


def test_fwi_engine_build_and_generate():
    cfg = FWIConfig(vocab_size=128, dim=256, n_heads=4, n_layers=8,
                    strata=("early", "mid", "late"), rank=8,
                    modulator_hidden=16, bandwidth_gb_s=25.0)
    eng = FWIEngine(cfg, seed=7)
    eng.build()
    out = eng.generate(prompt_ids=[1, 2, 3], max_new_tokens=8,
                       temperature=1.0, top_k=0, repetition_penalty=1.2)
    assert len(out) == 8
    assert all(0 <= t < 128 for t in out)
    assert eng.stats.tokens == 8


def test_fwi_stored_bytes_tiny():
    cfg = FWIConfig(vocab_size=128, dim=256, n_heads=4, n_layers=8,
                    strata=("early", "mid", "late"), rank=8,
                    modulator_hidden=16, bandwidth_gb_s=25.0)
    eng = FWIEngine(cfg, seed=7)
    eng.build()
    stored = eng.stored_bytes()
    dense = eng.dense_equivalent_bytes()
    assert stored < dense
    assert stored / dense < 0.5  # at least 2x compression at realistic dims


def test_fwi_bandwidth_report():
    cfg = FWIConfig(vocab_size=128, dim=256, n_heads=4, n_layers=8,
                    strata=("early", "mid", "late"), rank=8,
                    modulator_hidden=16, bandwidth_gb_s=25.0)
    eng = FWIEngine(cfg, seed=7)
    eng.build()
    eng.generate(prompt_ids=[1, 2], max_new_tokens=4, temperature=1.0)
    report = eng.bandwidth_report()
    assert "MB" in report
    assert "t/s" in report
    assert "Compression" in report
