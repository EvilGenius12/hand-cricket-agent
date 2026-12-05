from __future__ import annotations

import math
from pathlib import Path

import torch

from hand_cricket_engine import Config
from src.evaluation.evaluator import evaluate_prequential
from src.models.gru_model import (
    GRUConfig,
    GRUPredictor,
    OpponentGRU,
    build_chronological_splits,
    load_gru_checkpoint,
    save_gru_checkpoint,
    train_gru,
)
from src.simulation.opponents import AlternatingOpponent, BiasedOpponent
from src.simulation.simulator import simulate_sequence


def test_opponent_gru_forward_shapes_and_probabilities() -> None:
    cfg = GRUConfig(num_classes=10, seq_len=8, embed_dim=8, hidden_dim=16, use_context=True)
    model = OpponentGRU(cfg)
    model.eval()

    opp_seq = torch.tensor([[0, 0, 1, 5, 10, 2, 3, 4], [1, 2, 3, 4, 5, 6, 7, 8]], dtype=torch.long)
    my_seq = torch.tensor([[0, 0, 2, 2, 3, 3, 4, 4], [5, 5, 6, 6, 7, 7, 8, 8]], dtype=torch.long)
    ctx_seq = torch.zeros((2, 8, 5), dtype=torch.float32)

    logits = model.forward_logits(opp_seq, my_seq, ctx_seq)
    assert logits.shape == (2, 10)

    probs = torch.softmax(logits, dim=-1)
    for row in probs.tolist():
        assert math.isclose(sum(row), 1.0, rel_tol=1e-6)
        assert all(0.0 <= p <= 1.0 for p in row)


def test_chronological_splits_prevent_cross_partition_leakage() -> None:
    opp = AlternatingOpponent(pair=(4, 9), follow_prob=1.0, seed=12)
    sim = simulate_sequence(opp, num_steps=100, seed=12)

    train_ds, val_ds, test_ds = build_chronological_splits(
        [sim],
        seq_len=6,
        train_ratio=0.70,
        val_ratio=0.15,
    )

    assert len(train_ds) == 70
    assert len(val_ds) == 15
    assert len(test_ds) == 15

    for ds in (train_ds, val_ds, test_ds):
        opp_seq, my_seq, _, _ = ds[0]
        assert opp_seq.tolist() == [0] * 6
        assert my_seq.tolist() == [0] * 6


def test_gru_learns_alternating_pattern_and_beats_uniform() -> None:
    opp = AlternatingOpponent(pair=(4, 9), follow_prob=0.95, seed=21)
    train_sims = [simulate_sequence(opp, num_steps=200, seed=s) for s in range(10, 15)]
    train_ds, val_ds, _ = build_chronological_splits(train_sims, seq_len=8, train_ratio=0.80, val_ratio=0.15)

    cfg = GRUConfig(
        num_classes=10,
        seq_len=8,
        embed_dim=12,
        hidden_dim=24,
        num_layers=1,
        dropout=0.0,
        lr=5e-3,
        batch_size=32,
        epochs=20,
        patience=6,
        seed=21,
    )
    model, history = train_gru(train_ds, val_ds, cfg)
    assert history.best_val_loss < math.log(10)

    eval_sim = simulate_sequence(opp, num_steps=120, seed=99)
    predictor = GRUPredictor(model, config=Config(legal_numbers=tuple(range(1, 11))), display_name="gru_test")
    res = evaluate_prequential(predictor, eval_sim)

    assert res.num_steps == 120
    assert res.mean_log_loss < 0.80
    assert res.mean_accuracy > 0.75


def test_gru_checkpoint_roundtrip(tmp_path: Path) -> None:
    cfg = GRUConfig(seq_len=6, embed_dim=8, hidden_dim=16, seed=7)
    model = OpponentGRU(cfg)
    model.eval()
    ckpt_path = tmp_path / "test_gru.pt"
    save_gru_checkpoint(str(ckpt_path), model)

    loaded_model, loaded_cfg = load_gru_checkpoint(str(ckpt_path))
    assert loaded_cfg == cfg

    opp_seq = torch.tensor([[0, 1, 2, 3, 4, 5]], dtype=torch.long)
    my_seq = torch.tensor([[0, 2, 3, 4, 5, 6]], dtype=torch.long)
    ctx_seq = torch.zeros((1, 6, 5), dtype=torch.float32)

    with torch.no_grad():
        out_orig = model.forward_logits(opp_seq, my_seq, ctx_seq)
        out_loaded = loaded_model.forward_logits(opp_seq, my_seq, ctx_seq)
    assert torch.allclose(out_orig, out_loaded, atol=1e-6)


def test_gru_predictor_prequential_no_future_leakage() -> None:
    cfg_engine = Config(legal_numbers=tuple(range(1, 11)))
    gru_cfg = GRUConfig(seq_len=6, embed_dim=8, hidden_dim=16, seed=33)
    model = OpponentGRU(gru_cfg)

    opp = BiasedOpponent(favoured_numbers=(3, 7), favoured_mass=0.80, seed=55)
    sim_short = simulate_sequence(opp, num_steps=20, seed=55)
    sim_long = simulate_sequence(opp, num_steps=80, seed=55)

    pred_a = GRUPredictor(model, config=cfg_engine, online_lr=1e-3)
    pred_b = GRUPredictor(model, config=cfg_engine, online_lr=1e-3)

    res_short = evaluate_prequential(pred_a, sim_short)
    res_long = evaluate_prequential(pred_b, sim_long)

    assert res_short.predicted_probs == res_long.predicted_probs[:20]
    assert res_short.step_log_losses == res_long.step_log_losses[:20]