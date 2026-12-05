# Adaptive Hand-Cricket Opponent Modelling Agent

A sequential decision-making and online opponent modelling system for Hand Cricket (moves `1..10`), evaluated under a strict **prequential (predict-before-update)** paradigm across eight synthetic opponent archetypes.

## Project Structure

```text
hand-cricket-agent/
├── hand_cricket_engine.py          # Core rules, innings/wicket state, and Config
├── interactive_hand_cricket.py     # CLI gameplay interface
├── src/
│   ├── models/
│   │   ├── statistical.py          # Uniform, Frequency, Recency, Markov-1/2, Statistical Ensemble
│   │   ├── gru_model.py            # PyTorch OpponentGRU, chronological windowing, GRUPredictor
│   │   ├── hmm_model.py            # (Phase 4) Hidden Markov Model regime predictor
│   │   └── ensemble.py             # (Phase 3) Calibrated adaptive meta-ensemble
│   ├── adaptation/
│   │   ├── calibration.py          # (Phase 3) Post-hoc temperature scaling
│   │   └── changepoint.py          # (Phase 4) Bayesian online changepoint detection
│   ├── evaluation/
│   │   ├── evaluator.py            # Strict prequential evaluation harness
│   │   └── metrics.py              # Log loss, Brier score, tie-aware top-1 accuracy, ECE
│   ├── simulation/
│   │   ├── opponents.py            # 8 synthetic opponent archetypes
│   │   └── simulator.py            # Seeded sequence & full-match simulators
│   └── game/
│       ├── strategy.py             # Expected-value batting/bowling move selection
│       └── gui.py                  # Interactive interface
├── experiments/
│   ├── predictor_comparison.py     # Phase 1: 6 statistical baselines across 8 opponents x 10 seeds
│   └── gru_experiments.py          # Phase 2: Hyperparameter search, GRU benchmark, held-out transfer
├── tests/
│   ├── test_calibration.py
│   ├── test_gru.py
│   ├── test_integration.py
│   ├── test_models.py
│   └── test_simulator.py
├── outputs/
│   ├── models/                     # Saved PyTorch checkpoints (best_gru.pt)
│   ├── results/                    # Benchmark CSVs
│   └── plots/                      # Learning curves, calibration & comparison plots
├── requirements.txt
└── README.md