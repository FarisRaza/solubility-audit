"""Fixed model configurations. Only training data determine fit statistics."""
import pickle
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.dummy import DummyRegressor

MODELS = ("mean", "ridge", "rf_shallow", "rf_deep", "rf_hybrid", "mlp_small", "mlp_large", "gnn")
SEEDS = (11, 22, 33)
WIDTHS = {"mlp_small": (32, 16), "mlp_large": (128, 64)}
EPOCHS = 350


def fit_mlp(name, features, y, train, seed):
    """A matched full-batch optimization budget for two descriptor networks."""
    import torch
    from torch import nn
    torch.manual_seed(seed)
    scaler = StandardScaler().fit(features[train])
    x = torch.tensor(scaler.transform(features), dtype=torch.float32)
    mean, sd = float(y[train].mean()), float(y[train].std())
    if sd == 0:
        raise ValueError("Constant training target")
    targets = torch.tensor((y[train] - mean) / sd, dtype=torch.float32)
    a, b = WIDTHS[name]
    model = nn.Sequential(nn.Linear(10, a), nn.ReLU(), nn.Linear(a, b),
                          nn.ReLU(), nn.Linear(b, 1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.0001)
    inputs = x[train]
    for _ in range(EPOCHS):
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.mse_loss(model(inputs).flatten(), targets)
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        pred = model(x).flatten().double().numpy() * sd + mean
    count = sum(p.numel() for p in model.parameters())
    return pred, dict(n_parameters=count, epochs=EPOCHS, model_bytes=count * 4)


def fit_tabular(name, features, hybrid, y, train, seed):
    """Predictions for all rows, with training labels as the only fit targets."""
    if name in WIDTHS:
        return fit_mlp(name, features, y, train, seed)
    x = hybrid if name == "rf_hybrid" else features
    if name == "mean":
        model = DummyRegressor(strategy="mean")
    elif name == "ridge":
        model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    elif name in ("rf_shallow", "rf_deep", "rf_hybrid"):
        model = RandomForestRegressor(n_estimators=200, min_samples_leaf=2,
                                      max_features=0.33, random_state=seed, n_jobs=1,
                                      max_depth=4 if name == "rf_shallow" else None)
    else:
        raise ValueError(f"Unknown tabular model {name}")
    model.fit(x[train], y[train])
    info = {"model_bytes": len(pickle.dumps(model, protocol=5))}
    if isinstance(model, RandomForestRegressor):
        info.update(mean_depth=np.mean([t.get_depth() for t in model.estimators_]),
                    mean_leaves=np.mean([t.get_n_leaves() for t in model.estimators_]),
                    candidates=model.estimators_[0].max_features_)
    return model.predict(x), info
