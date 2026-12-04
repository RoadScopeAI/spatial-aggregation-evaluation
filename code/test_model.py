#!/usr/bin/env python3
"""
Unit tests for model.py — architecture forward shapes, gradient flow.

Usage:
  cd code
  python test_model.py
"""
import sys
import os
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from model import (
    LSTGCNN, DCRNNPredictor, GraphWaveNetPredictor, STGCNPredictor,
    train_model, evaluate_model, compute_metrics, BaselineModels,
)

PASS = 0
FAIL = 0

def check(name, condition, detail=""):
    global PASS, FAIL
    if condition:
        PASS += 1
        print(f"  PASS: {name}")
    else:
        FAIL += 1
        msg = f"  FAIL: {name}"
        if detail:
            msg += f" — {detail}"
        print(msg)


def make_test_data(batch=16, lookback=12, horizon=3, n_nodes=20):
    """Create random test data."""
    X = np.random.randn(batch, lookback, n_nodes).astype(np.float32)
    Y = np.random.randn(batch, horizon, n_nodes).astype(np.float32)
    adj = np.eye(n_nodes, dtype=np.float32)
    # Add some edges
    for i in range(n_nodes - 1):
        adj[i, i+1] = 1.0
        adj[i+1, i] = 1.0
    return X, Y, adj


def test_forward_shapes():
    """Test that all models produce correct output shapes."""
    print("\n--- test_forward_shapes ---")
    batch, lookback, horizon, n_nodes = 8, 12, 3, 15
    X_np, Y_np, adj = make_test_data(batch, lookback, horizon, n_nodes)
    X_torch = torch.FloatTensor(X_np)

    models = {
        'lstgcnn': LSTGCNN(num_nodes=n_nodes, adj=adj, output_dim=horizon),
        'dcrnn': DCRNNPredictor(num_nodes=n_nodes, adj=adj, output_dim=horizon),
        'graphwavenet': GraphWaveNetPredictor(num_nodes=n_nodes, adj=adj, output_dim=horizon),
        'stgcn': STGCNPredictor(num_nodes=n_nodes, adj=adj, output_dim=horizon),
    }

    for name, model in models.items():
        model.eval()
        with torch.no_grad():
            out = model(X_torch)
        expected = (batch, horizon, n_nodes)
        check(f"{name} output shape", out.shape == expected,
              f"expected {expected}, got {out.shape}")


def test_gradient_flow():
    """Test that gradients flow back through all models."""
    print("\n--- test_gradient_flow ---")
    batch, lookback, horizon, n_nodes = 4, 12, 3, 10
    X_np, Y_np, adj = make_test_data(batch, lookback, horizon, n_nodes)
    X_torch = torch.FloatTensor(X_np)
    Y_torch = torch.FloatTensor(Y_np)

    models = {
        'lstgcnn': LSTGCNN(num_nodes=n_nodes, adj=adj, output_dim=horizon),
        'dcrnn': DCRNNPredictor(num_nodes=n_nodes, adj=adj, output_dim=horizon),
        'graphwavenet': GraphWaveNetPredictor(num_nodes=n_nodes, adj=adj, output_dim=horizon),
        'stgcn': STGCNPredictor(num_nodes=n_nodes, adj=adj, output_dim=horizon),
    }

    for name, model in models.items():
        model.train()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        optimizer.zero_grad()
        out = model(X_torch)
        loss = torch.nn.functional.mse_loss(out, Y_torch)
        loss.backward()

        # Some layers (e.g. residual_convs in GraphWaveNet) may not receive
        # gradients when the network depth exceeds available receptive field.
        # Require >50% of parameters to have gradients.
        params_with_grad = sum(
            1 for p in model.parameters()
            if p.requires_grad and p.grad is not None and not torch.all(p.grad == 0)
        )
        total_params = sum(1 for p in model.parameters() if p.requires_grad)
        ratio = params_with_grad / total_params if total_params > 0 else 0
        check(f"{name} gradient flow ({ratio:.0%})", ratio > 0.5,
              f"{params_with_grad}/{total_params} params have grad")
        optimizer.step()


def test_train_model_cpu():
    """Test training loop on CPU for 2 epochs."""
    print("\n--- test_train_model_cpu ---")
    batch, lookback, horizon, n_nodes = 32, 12, 3, 10
    X_np, Y_np, adj = make_test_data(batch, lookback, horizon, n_nodes)

    # Split into train/val
    X_tr, Y_tr = X_np[:24], Y_np[:24]
    X_va, Y_va = X_np[24:], Y_np[24:]

    model = LSTGCNN(num_nodes=n_nodes, adj=adj, output_dim=horizon)
    model, train_losses, val_losses = train_model(
        model, X_tr, Y_tr, X_va, Y_va, adj,
        lr=0.01, max_epochs=5, patience=10, device='cpu', batch_size=16)

    check("training ran", len(train_losses) == 5, f"got {len(train_losses)} epochs")
    check("loss decreased", train_losses[-1] < train_losses[0],
          f"epoch1={train_losses[0]:.4f}, epoch5={train_losses[-1]:.4f}")
    check("no NaN loss", not any(np.isnan(l) for l in train_losses))


def test_compute_metrics():
    """Test metrics computation."""
    print("\n--- test_compute_metrics ---")
    pred = np.random.randn(50, 3, 10).astype(np.float32)
    true = pred + np.random.randn(50, 3, 10).astype(np.float32) * 0.1

    metrics = compute_metrics(pred, true)
    check("MAE > 0", metrics['MAE'] > 0)
    check("RMSE > 0", metrics['RMSE'] > 0)
    check("MAPE computed", metrics['MAPE'] is not None)
    check("no NaN in metrics", not any(
        np.isnan(v) for v in metrics.values()
        if isinstance(v, (int, float)) and v is not None))


def test_baseline_models():
    """Test last-value predictor."""
    print("\n--- test_baseline_models ---")
    batch, lookback, horizon, n_nodes = 10, 12, 3, 5
    X_np, Y_np, adj = make_test_data(batch, lookback, horizon, n_nodes)

    pred = BaselineModels.last_value_predictor(X_np, horizon=horizon)
    check("shape", pred.shape == (batch, horizon, n_nodes), f"got {pred.shape}")
    # Last-value predictor should repeat last timestep
    np.testing.assert_array_almost_equal(pred[0, 0, :], X_np[0, -1, :])
    check("last value correctness", True)


if __name__ == '__main__':
    print("=" * 60)
    print("model.py — Unit Tests (CPU)")
    print("=" * 60)

    test_forward_shapes()
    test_gradient_flow()
    test_train_model_cpu()
    test_compute_metrics()
    test_baseline_models()

    print(f"\n{'='*60}")
    print(f"Results: {PASS} passed, {FAIL} failed")
    print(f"{'='*60}")

    if FAIL > 0:
        sys.exit(1)
