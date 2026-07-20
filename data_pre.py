from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None

PARQUET_PATH = Path("/public/home/ssjxzyh/k8s_exp/app_usage.parquet")
OUTPUT_ROOT = Path("/home/exp/data")
TRAIN_END_INDEX = 1440
TEST_END_INDEX = 2303
EXPECTED_TOTAL_STEPS = TEST_END_INDEX + 1
EXPECTED_STEP_SECONDS = 300
WINDOW_SIZE = 144
HORIZON = 1


def load_app_series(app_du: str, parquet_path: Path = PARQUET_PATH) -> pd.DataFrame:
    df = pd.read_parquet(parquet_path, columns=["app_du", "time_window", "total_cpu", "total_mem"])
    app_df = (
        df.loc[df["app_du"] == app_du, ["time_window", "total_cpu", "total_mem"]]
        .sort_values("time_window")
        .drop_duplicates(subset="time_window", keep="last")
        .reset_index(drop=True)
    )

    if app_df.empty:
        raise ValueError(f"app_du '{app_du}' not found in {parquet_path}")

    return app_df


def regularize_time_index(app_df: pd.DataFrame, total_steps: int = EXPECTED_TOTAL_STEPS) -> pd.DataFrame:
    start_time = int(app_df["time_window"].min())
    full_time_index = pd.RangeIndex(
        start=start_time,
        stop=start_time + total_steps * EXPECTED_STEP_SECONDS,
        step=EXPECTED_STEP_SECONDS,
    )

    regularized_df = (
        app_df.set_index("time_window")
        .reindex(full_time_index)
        .rename_axis("time_window")
        .reset_index()
    )

    regularized_df[["total_cpu", "total_mem"]] = regularized_df[["total_cpu", "total_mem"]].ffill().bfill()
    return regularized_df


def split_train_test(app_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if len(app_df) < EXPECTED_TOTAL_STEPS:
        raise ValueError(
            f"series only has {len(app_df)} rows after time regularization, but {EXPECTED_TOTAL_STEPS} rows are required"
        )

    train_df = app_df.iloc[: TRAIN_END_INDEX + 1].copy()
    test_df = app_df.iloc[TRAIN_END_INDEX + 1 : TEST_END_INDEX + 1].copy()

    if len(train_df) != TRAIN_END_INDEX + 1:
        raise ValueError(f"train set must contain {TRAIN_END_INDEX + 1} rows, got {len(train_df)}")

    if len(test_df) != TEST_END_INDEX - TRAIN_END_INDEX:
        raise ValueError(f"test set must contain {TEST_END_INDEX - TRAIN_END_INDEX} rows, got {len(test_df)}")

    return train_df, test_df


def scale_train_test(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, MinMaxScaler]:
    if feature_cols is None:
        feature_cols = ["total_cpu", "total_mem"]

    scaler = MinMaxScaler()
    train_scaled = train_df.copy()
    test_scaled = test_df.copy()

    train_scaled[feature_cols] = scaler.fit_transform(train_df[feature_cols])
    test_scaled[feature_cols] = scaler.transform(test_df[feature_cols])

    return train_scaled, test_scaled, scaler


def make_sliding_windows(
    data_df: pd.DataFrame,
    feature_cols: list[str] | None = None,
    target_col: str = "total_cpu",
    window_size: int = WINDOW_SIZE,
    horizon: int = HORIZON,
) -> tuple[np.ndarray, np.ndarray]:
    if feature_cols is None:
        feature_cols = ["total_cpu", "total_mem"]

    if window_size <= 0:
        raise ValueError("window_size must be positive")

    if horizon <= 0:
        raise ValueError("horizon must be positive")

    if len(data_df) < window_size + horizon:
        raise ValueError(
            f"data length {len(data_df)} is too short for window_size={window_size} and horizon={horizon}"
        )

    feature_values = data_df[feature_cols].to_numpy(dtype=np.float32)
    target_values = data_df[target_col].to_numpy(dtype=np.float32)

    x_list = []
    y_list = []

    for end_idx in range(window_size, len(data_df) - horizon + 1):
        start_idx = end_idx - window_size
        target_idx = end_idx + horizon - 1
        x_list.append(feature_values[start_idx:end_idx])
        y_list.append(target_values[target_idx])

    X = np.asarray(x_list, dtype=np.float32)
    y = np.asarray(y_list, dtype=np.float32)
    return X, y


def prepare_app_data(app_du: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, MinMaxScaler]:
    app_df = load_app_series(app_du)
    app_df = regularize_time_index(app_df)
    train_df, test_df = split_train_test(app_df)
    train_scaled, test_scaled, scaler = scale_train_test(train_df, test_df)
    return app_df, train_df, test_df, train_scaled, test_scaled, scaler


def prepare_xy(
    app_du: str,
    feature_cols: list[str] | None = None,
    target_col: str = "total_cpu",
    window_size: int = WINDOW_SIZE,
    horizon: int = HORIZON,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray, MinMaxScaler]:
    _, train_df, test_df, train_scaled, test_scaled, scaler = prepare_app_data(app_du)
    X_train, y_train = make_sliding_windows(train_scaled, feature_cols, target_col, window_size, horizon)
    X_test, y_test = make_sliding_windows(test_scaled, feature_cols, target_col, window_size, horizon)
    return train_df, test_df, X_train, y_train, X_test, y_test, scaler


def export_dataframe(df: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)


def save_series_plot(df: pd.DataFrame, title: str, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if plt is None:
        summary_lines = [
            f"title,{title}",
            f"rows,{len(df)}",
            f"time_start,{df['time_window'].min()}",
            f"time_end,{df['time_window'].max()}",
            f"cpu_min,{df['total_cpu'].min()}",
            f"cpu_max,{df['total_cpu'].max()}",
            f"mem_min,{df['total_mem'].min()}",
            f"mem_max,{df['total_mem'].max()}",
        ]
        output_path.with_suffix(".txt").write_text("\n".join(summary_lines), encoding="utf-8")
        return

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

    axes[0].plot(df["time_window"], df["total_cpu"], color="tab:blue", linewidth=1)
    axes[0].set_title(f"{title} - total_cpu")
    axes[0].set_ylabel("CPU")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(df["time_window"], df["total_mem"], color="tab:orange", linewidth=1)
    axes[1].set_title(f"{title} - total_mem")
    axes[1].set_xlabel("time_window")
    axes[1].set_ylabel("Memory")
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)




def export_app_bundle(app_du: str, output_root: Path = OUTPUT_ROOT) -> dict[str, Path]:
    original_df, train_df, test_df, train_scaled, test_scaled, _ = prepare_app_data(app_du)
    app_dir = output_root / app_du

    outputs = {
        "original_csv": app_dir / "original" / "original.csv",
        "train_csv": app_dir / "train" / "train.csv",
        "test_csv": app_dir / "test" / "test.csv",
        "train_scaled_csv": app_dir / "train" / "train_scaled.csv",
        "test_scaled_csv": app_dir / "test" / "test_scaled.csv",
        "original_plot": app_dir / "original" / "original.png",
        "train_plot": app_dir / "train" / "train.png",
        "test_plot": app_dir / "test" / "test.png",
        "train_scaled_plot": app_dir / "train" / "train_scaled.png",
        "test_scaled_plot": app_dir / "test" / "test_scaled.png",
    }

    export_dataframe(original_df, outputs["original_csv"])
    export_dataframe(train_df, outputs["train_csv"])
    export_dataframe(test_df, outputs["test_csv"])
    export_dataframe(train_scaled, outputs["train_scaled_csv"])
    export_dataframe(test_scaled, outputs["test_scaled_csv"])

    save_series_plot(original_df, f"{app_du} original", outputs["original_plot"])
    save_series_plot(train_df, f"{app_du} train", outputs["train_plot"])
    save_series_plot(test_df, f"{app_du} test", outputs["test_plot"])
    save_series_plot(train_scaled, f"{app_du} train scaled", outputs["train_scaled_plot"])
    save_series_plot(test_scaled, f"{app_du} test scaled", outputs["test_scaled_plot"])

    return outputs


def list_all_apps(parquet_path: Path = PARQUET_PATH) -> list[str]:
    df = pd.read_parquet(parquet_path, columns=["app_du"])
    apps = sorted(df["app_du"].dropna().astype(str).unique().tolist())
    return apps


def export_all_app_bundles(output_root: Path = OUTPUT_ROOT) -> tuple[list[str], list[tuple[str, str]]]:
    success_apps = []
    failed_apps = []

    for app_du in list_all_apps():
        try:
            export_app_bundle(app_du, output_root=output_root)
            success_apps.append(app_du)
        except Exception as exc:
            failed_apps.append((app_du, str(exc)))

    return success_apps, failed_apps


if __name__ == "__main__":
    success_apps, failed_apps = export_all_app_bundles()

    print(f"exported apps: {len(success_apps)}")
    if success_apps:
        print(f"first app: {success_apps[0]}")
        print(f"last app: {success_apps[-1]}")

    print(f"failed apps: {len(failed_apps)}")
    for app_du, error in failed_apps[:20]:
        print(f"{app_du}: {error}")