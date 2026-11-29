from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

from mp218.scripts.clean import FEATURES
from mp218.scripts.clean_text import normalise_weather


def clean_holdout(df: pd.DataFrame) -> pd.DataFrame:
    # the same cleaning as training, but NO duplicate removal: every holdout row must be predicted
    df = df.copy()
    df["weather"] = normalise_weather(df["weather"])
    df.loc[df["temp_c"] == 999, "temp_c"] = np.nan
    assert df["weather"].notna().all(), "unmapped weather value in holdout"
    return df


def main(params_path: str = "params.yaml") -> None:
    p = yaml.safe_load(open(params_path))
    model = joblib.load(p["export"]["model_path"])   # the champion
    hold = clean_holdout(pd.read_csv(p["data"]["holdout"]))
    out = pd.DataFrame({
        "record_id": hold["record_id"],
        "prediction": model.predict(hold[FEATURES]),
    })
    Path("predictions").mkdir(exist_ok=True)
    out.to_csv("predictions/holdout_predictions.csv", index=False)
    print(len(out), "rows written")


if __name__ == "__main__":
    main()