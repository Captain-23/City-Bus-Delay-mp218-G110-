import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import mean_absolute_error

from mp218.scripts.clean import FEATURES, NUMERIC, TARGET, clean


def psi(expected: pd.Series, actual: pd.Series, bins: int = 10) -> float:
    # bin edges come from the training data, so both samples use the same bins
    expected = expected.dropna()
    actual = actual.dropna()
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e = pd.cut(expected, edges).value_counts(normalize=True, sort=False).to_numpy()
    a = pd.cut(actual, edges).value_counts(normalize=True, sort=False).to_numpy()
    e = np.clip(e, 1e-6, None)   # avoid log(0)
    a = np.clip(a, 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))


def mae_by_group(model, df: pd.DataFrame, group: str = "depot_zone") -> dict:
    out = {}
    for g, sub in df.groupby(group):
        out[g] = round(mean_absolute_error(sub[TARGET], model.predict(sub[FEATURES])), 4)
    return out


def main(params_path: str = "params.yaml") -> None:
    p = yaml.safe_load(open(params_path))
    train = clean(pd.read_csv(p["data"]["raw_train"]))
    later = clean(pd.read_csv(p["data"]["later"]))
    v1 = joblib.load(p["export"]["model_path"])   # v1 must still be the champion on main

    scores = {c: round(psi(train[c], later[c]), 4) for c in NUMERIC}
    mae = mae_by_group(v1, later)
    print("PSI:", scores)
    print("most drifted:", max(scores, key=scores.get))
    print("MAE by depot:", mae)
    print("worst served:", max(mae, key=mae.get))


if __name__ == "__main__":
    main()