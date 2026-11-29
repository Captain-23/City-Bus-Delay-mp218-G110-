import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from mlflow.tracking import MlflowClient
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error

from mp218.scripts.clean import FEATURES, TARGET, clean
from mp218.scripts.train import build_pipeline, file_sha256


def split_later(later: pd.DataFrame):
    # sort by date (stable, so ties keep their order), first 70% for training, last 30% for the check
    s = later.sort_values(["date", "record_id"], kind="stable")
    cut = int(len(s) * 0.7)
    return s.iloc[:cut], s.iloc[cut:]


def main(params_path: str = "params.yaml") -> None:
    p = yaml.safe_load(open(params_path))
    name = p["mlflow"]["model_name"]
    mlflow.set_tracking_uri(p["mlflow"]["tracking_uri"])
    mlflow.set_experiment(p["mlflow"]["experiment"])

    train = clean(pd.read_csv(p["data"]["raw_train"]))
    later = clean(pd.read_csv(p["data"]["later"]))
    first70, last30 = split_later(later)
    fit_df = pd.concat([train, first70])

    v1 = joblib.load(p["export"]["model_path"])          # current champion (v1)
    v2 = build_pipeline(clone(v1.named_steps["model"]))  # same model type and settings as v1
    v2.fit(fit_df[FEATURES], fit_df[TARGET])

    mae1 = mean_absolute_error(last30[TARGET], v1.predict(last30[FEATURES]))
    mae2 = mean_absolute_error(last30[TARGET], v2.predict(last30[FEATURES]))
    promote = mae2 <= 0.95 * mae1                        # at least 5% lower than v1

    with mlflow.start_run(run_name="v2_retrain") as run:
        mlflow.log_param("data_sha256", file_sha256(p["data"]["raw_train"]))
        mlflow.log_param("promoted", promote)
        mlflow.log_metric("mae_check_v1", mae1)
        mlflow.log_metric("mae_check_v2", mae2)
        mlflow.sklearn.log_model(v2, name="model", skops_trusted_types=["numpy.dtype"])
        run_id = run.info.run_id

    mv = mlflow.register_model(f"runs:/{run_id}/model", name)   # becomes version 2
    if promote:
        MlflowClient().set_registered_model_alias(name, "champion", mv.version)
        joblib.dump(v2, p["export"]["model_path"])
    print(f"v1 mae={mae1:.4f} v2 mae={mae2:.4f} promote={promote} version={mv.version}")


if __name__ == "__main__":
    main()