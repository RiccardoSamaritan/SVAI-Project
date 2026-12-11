"""Train fS (standard) and fB (race weight fixed at zero) and report test metrics per group.

Run `uv run python -m svai_project.train`.
"""
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split

from svai_project.data import RACE_IDX, SEED, load_split
from svai_project.models import make_mlp, save, zero_race_weight

VAL_SIZE = 0.2  # fraction of the training set held out for early stopping
LR = 1e-3
BATCH_SIZE = 128
MAX_EPOCHS = 300
PATIENCE = 20


def train(X: np.ndarray, y: np.ndarray, blind: bool, seed: int = SEED) -> nn.Sequential:
    """Adam + BCE with early stopping on validation loss. blind=True trains fB."""
    torch.manual_seed(seed)
    X_tr, X_val, y_tr, y_val = train_test_split(
        X, y, test_size=VAL_SIZE, stratify=y, random_state=seed
    )
    # Normalization uses the training part only.
    model = make_mlp(X_tr.min(axis=0), X_tr.max(axis=0))
    if blind:
        zero_race_weight(model)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=LR)
    loss_fn = nn.BCEWithLogitsLoss()
    Xt, yt = torch.from_numpy(X_tr), torch.from_numpy(y_tr)
    Xv, yv = torch.from_numpy(X_val), torch.from_numpy(y_val)
    gen = torch.Generator().manual_seed(seed)

    best_loss, best_state, bad_epochs = float("inf"), None, 0
    for epoch in range(MAX_EPOCHS):
        model.train()
        for idx in torch.randperm(len(Xt), generator=gen).split(BATCH_SIZE):
            opt.zero_grad()
            loss_fn(model(Xt[idx]).squeeze(1), yt[idx]).backward()
            opt.step()
            if blind:
                zero_race_weight(model)

        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(Xv).squeeze(1), yv).item()
        if val_loss < best_loss - 1e-5:
            best_loss, bad_epochs = val_loss, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= PATIENCE:
                break

    model.load_state_dict(best_state)
    print(f"  stopped at epoch {epoch + 1}, best val loss {best_loss:.4f}")
    return model.eval()


def predict(model: nn.Sequential, X: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        return (model(torch.from_numpy(X)).squeeze(1) > 0).numpy().astype(np.float32)


def report(model: nn.Sequential, X: np.ndarray, y: np.ndarray) -> None:
    """Accuracy, then FPR and FNR for each race group (test set)."""
    pred = predict(model, X)
    print(f"  test accuracy {np.mean(pred == y):.3f}")
    for r, label in [(1, "African-American"), (0, "Caucasian")]:
        m = X[:, RACE_IDX] == r
        p, t = pred[m], y[m]
        fpr = np.mean(p[t == 0] == 1)
        fnr = np.mean(p[t == 1] == 0)
        print(f"  {label:<17} n={m.sum():>4}  FPR {fpr:.3f}  FNR {fnr:.3f}  positive rate {p.mean():.3f}")


def race_flip_gap(model: nn.Sequential, X: np.ndarray) -> float:
    """Max |f(x, race=1) - f(x, race=0)| over the given profiles."""
    X0, X1 = X.copy(), X.copy()
    X0[:, RACE_IDX], X1[:, RACE_IDX] = 0, 1
    with torch.no_grad():
        return (model(torch.from_numpy(X1)) - model(torch.from_numpy(X0))).abs().max().item()


def main() -> None:
    split = load_split()
    for name, blind in [("fS", False), ("fB", True)]:
        print(f"{name}:")
        model = train(split.X_train, split.y_train, blind=blind)
        report(model, split.X_test, split.y_test)
        print(f"  max logit gap under race flip (test set): {race_flip_gap(model, split.X_test):.2e}")
        print(f"  saved to {save(model, name)}")


if __name__ == "__main__":
    main()
