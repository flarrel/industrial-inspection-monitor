"""Train and compare both models on held-out industrial records."""
import json
import os

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, fbeta_score, mean_absolute_error,
                             precision_score, recall_score, root_mean_squared_error)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data import CHANNELS, LOCAL, RUN, source_manifest, turbine_data, vision_data

SEED = 42
os.environ.setdefault("TORCH_HOME", str(LOCAL / "cache" / "torch"))


def image_features(images):
    """Summarize local gradient directions without using the label masks."""
    dy, dx = np.gradient(images.astype(np.float32) / 255, axis=(1, 2))
    magnitude = np.hypot(dx, dy)
    direction = ((np.arctan2(dy, dx) % np.pi) * (9 / np.pi)).astype(int).clip(0, 8)
    features = []
    for y in range(0, images.shape[1], 24):
        for x in range(0, images.shape[2], 28):
            section = np.s_[:, y:y+24, x:x+28]
            histogram = np.stack([(magnitude[section] * (direction[section] == k)).sum(axis=(1, 2))
                                  for k in range(9)], axis=1)
            features.append(histogram / (histogram.sum(axis=1, keepdims=True) + 1e-6))
    return np.concatenate(features, axis=1)


def threshold_for(labels, scores):
    candidates = np.linspace(0.05, 0.95, 19)
    return float(max(candidates, key=lambda cut: fbeta_score(labels, scores >= cut, beta=2,
                                                              zero_division=0)))


def classification_scores(labels, probabilities, flags):
    return {
        "average_precision": float(average_precision_score(labels, probabilities)),
        "precision": float(precision_score(labels, flags, zero_division=0)),
        "recall": float(recall_score(labels, flags, zero_division=0)),
        "missed": int(np.sum((labels == 1) & ~flags)),
        "false_alarms": int(np.sum((labels == 0) & flags)),
    }


def train_vision():
    import torch
    from torch import nn
    from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    images, labels, parts, names = vision_data()
    model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT)
    prefix = model.features[:-1].eval()
    mean = torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
    with torch.no_grad():
        representations = torch.cat([
            prefix(((batch[:, None].float() / 255) - mean) / std)
            for batch in torch.from_numpy(images).split(16)
        ])
    features = image_features(images)
    targets = torch.from_numpy(labels.astype(np.float32))
    outer = StratifiedGroupKFold(3, shuffle=True, random_state=SEED)
    rows, folds = [], []
    for fold, (development, test) in enumerate(outer.split(features, labels, parts), 1):
        inner = StratifiedGroupKFold(3, shuffle=True, random_state=SEED + fold)
        fit_ix, val_ix = next(inner.split(features[development], labels[development], parts[development]))
        fit, validation = development[fit_ix], development[val_ix]
        if any(set(parts[a]) & set(parts[b]) for a, b in ((fit, validation), (fit, test), (validation, test))):
            raise ValueError("A production part crossed the data split")
        baseline = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=500))
        baseline.fit(features[fit], labels[fit])
        baseline_cut = threshold_for(labels[validation], baseline.predict_proba(features[validation])[:, 1])
        baseline_test = baseline.predict_proba(features[test])[:, 1]

        candidate = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT)
        candidate.classifier[-1] = nn.Linear(candidate.classifier[-1].in_features, 1)
        head = nn.Sequential(candidate.features[-1], candidate.avgpool, nn.Flatten(1), candidate.classifier)
        optimizer = torch.optim.AdamW(head.parameters(), lr=0.001)
        counts = np.bincount(labels[fit])
        loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float(counts[0] / counts[1])))
        losses = []
        for _ in range(8):
            head.train()
            epoch_losses = []
            for batch in torch.from_numpy(fit)[torch.randperm(len(fit))].split(16):
                optimizer.zero_grad()
                error = loss(head(representations[batch]).flatten(), targets[batch])
                error.backward()
                optimizer.step()
                epoch_losses.append(error.item())
            losses.append(round(float(np.mean(epoch_losses)), 5))
        head.eval()
        with torch.no_grad():
            validation_scores = head(representations[validation]).sigmoid().flatten().numpy()
            probabilities = head(representations[test]).sigmoid().flatten().numpy()
        cut = threshold_for(labels[validation], validation_scores)
        flags = probabilities >= cut
        baseline_flags = baseline_test >= baseline_cut
        torch.save(head.state_dict(), RUN / f"vision-fold-{fold}.pt")
        folds.append({
            "fold": fold, "train_images": len(fit), "validation_images": len(validation),
            "test_images": len(test), "test_defects": int(labels[test].sum()), "loss_by_epoch": losses,
            "threshold": cut, "baseline_threshold": baseline_cut,
            "model": classification_scores(labels[test], probabilities, flags),
            "baseline": classification_scores(labels[test], baseline_test, baseline_flags),
        })
        for k, index in enumerate(test):
            rows.append({"image": names[index], "fold": fold, "defect": bool(labels[index]),
                         "score": float(probabilities[k]), "flag": bool(flags[k]),
                         "baseline_score": float(baseline_test[k]), "baseline_flag": bool(baseline_flags[k])})
        print(f"Vision fold {fold}: {folds[-1]['model']}", flush=True)
    return {"images": len(images), "parts": len(set(parts)), "defects": int(labels.sum()),
            "folds": folds, "predictions": rows}


def forecast_rows(values):
    # At prediction time the three observed rows end one row before the target.
    return np.concatenate((values[2:-1], values[1:-2], values[:-3]), axis=1), values[3:, CHANNELS.index("TEY")]


def regression_scores(actual, prediction):
    return {"mae_mwh": float(mean_absolute_error(actual, prediction)),
            "rmse_mwh": float(root_mean_squared_error(actual, prediction))}


def train_turbine():
    years = turbine_data()
    data = {year: forecast_rows(values) for year, values in years.items()}
    x_train = np.concatenate([data[year][0] for year in (2011, 2012, 2013)])
    y_train = np.concatenate([data[year][1] for year in (2011, 2012, 2013)])
    model = HistGradientBoostingRegressor(max_iter=120, max_leaf_nodes=15,
                                          early_stopping=False, random_state=SEED)
    model.fit(x_train, y_train)
    joblib.dump(model, RUN / "turbine.joblib")
    rows, by_year = [], {}
    for year in (2014, 2015):
        x, y = data[year]
        forecast = model.predict(x)
        previous = x[:, CHANNELS.index("TEY")]
        by_year[str(year)] = {"count": len(y), "model": regression_scores(y, forecast),
                             "baseline": regression_scores(y, previous)}
        rows.extend({"year": year, "row": i + 4, "actual": float(a), "forecast": float(f), "previous": float(p)}
                    for i, (a, f, p) in enumerate(zip(y, forecast, previous)))
    print(f"Turbine results: {by_year}", flush=True)
    return {"train_count": len(y_train), "by_year": by_year, "predictions": rows}


def main():
    RUN.mkdir(parents=True, exist_ok=True)
    results = {"sources": source_manifest(), "turbine": train_turbine(), "vision": train_vision()}
    temporary = RUN / "results.tmp"
    temporary.write_text(json.dumps(results, allow_nan=False), encoding="utf-8")
    temporary.replace(RUN / "results.json")


if __name__ == "__main__":
    main()
