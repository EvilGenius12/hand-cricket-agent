# Adaptive Hand-Cricket Opponent Modelling Agent

A sequential decision-making and online opponent modelling system for **Hand Cricket** (moves `1..10`), designed and evaluated under a strict **prequential (predict-before-update)** paradigm across eight synthetic opponent archetypes.

---

## 1. Problem Formulation & Evaluation Protocol

In each ball $t$ of Hand Cricket, the agent and opponent simultaneously choose an integer move $a_t, o_t \in \{1, \dots, 10\}$. The predictor outputs a calibrated probability distribution $\hat{p}_t \in \Delta^{9}$ over the opponent's next move using **only** past observations $0 \dots t-1$ and the pre-move game context $c_t$.

Every model is benchmarked under a **strict prequential protocol**:
1. **Predict:** Generate $\hat{p}_t = f(h_{<t}, c_t)$ prior to observing $o_t$.
2. **Score:** Record multiclass **Log Loss** ($-\ln \hat{p}_t(o_t)$), **Brier Score** ($\sum_{k=1}^{10} (\hat{p}_t(k) - \mathbb{I}[o_t = k])^2$), **Tie-Aware Expected Top-1 Accuracy**, and **Expected Calibration Error (ECE)**.
3. **Update:** Reveal $(o_t, a_t, c_t)$ to update online counts, rolling buffers, or online parameters.

---

## 2. Repository Structure

```text
hand-cricket-agent/
├── hand_cricket_engine.py          # Core rules, innings/wicket state, and Config
├── interactive_hand_cricket.py     # Interactive CLI gameplay loop
├── src/
│   ├── models/
│   │   ├── statistical.py          # Phase 1: Uniform, Frequency, Recency, Markov-1/2, Statistical Ensemble
│   │   ├── gru_model.py            # Phase 2: OpponentGRU, chronological windowing, GRUPredictor
│   │   ├── ensemble.py             # Phase 3 (Planned): Calibrated adaptive meta-ensemble
│   │   └── hmm_model.py            # Phase 4 (Planned): Hidden Markov Model regime predictor
│   ├── adaptation/
│   │   ├── calibration.py          # Phase 3 (Planned): Post-hoc temperature scaling
│   │   └── changepoint.py          # Phase 4 (Planned): Bayesian online changepoint detection
│   ├── evaluation/
│   │   ├── evaluator.py            # Strict prequential evaluation harness & rolling metrics
│   │   └── metrics.py              # Log loss, Brier score, tie-aware accuracy, top-label & classwise ECE
│   ├── simulation/
│   │   ├── opponents.py            # 8 synthetic opponent archetypes (Stationary, Sequential, Reactive, Non-Stationary)
│   │   └── simulator.py            # Seeded trajectory & two-innings match simulators
│   └── game/
│       ├── strategy.py             # Expected-value batting/bowling action selection
│       └── gui.py                  # Interactive interface utilities
├── experiments/
│   ├── predictor_comparison.py     # Phase 1: Statistical baseline benchmark (8 opponents x 10 seeds)
│   ├── gru_experiments.py          # Phase 2: Hyperparameter search, GRU benchmark, held-out transfer
│   ├── calibration_experiments.py  # Phase 3 (Planned)
│   ├── hmm_experiments.py          # Phase 4 (Planned)
│   └── final_ablation.py           # Phase 6 (Planned)
├── tests/
│   ├── test_calibration.py
│   ├── test_gru.py
│   ├── test_integration.py
│   ├── test_models.py
│   └── test_simulator.py
├── outputs/
│   ├── models/                     # Saved PyTorch checkpoints (best_gru.pt)
│   ├── results/                    # Phase 1 & Phase 2 benchmark CSVs
│   └── plots/                      # Learning curves, calibration & comparison figures
├── pyproject.toml
├── requirements.txt
└── README.md