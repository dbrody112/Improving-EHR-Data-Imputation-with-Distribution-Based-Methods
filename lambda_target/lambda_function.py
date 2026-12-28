import io
import json
import pickle
import random
import re
from urllib.parse import urlparse

import boto3
import numpy as np
import pandas as pd

from sklearn.preprocessing import MinMaxScaler

from uci_helper import (
    generate_uniform_matrix,
    convert_to_mar_mnar,
    translate_to_dataset,
    generate_mixed_missingness
)

from testing_utils import evaluate_over_methods


s3 = boto3.client("s3")


def parse_s3_path(path):
    parsed = urlparse(path)

    if parsed.scheme != "s3" or not parsed.netloc:
        raise ValueError("Expected a valid S3 URI.")

    return parsed.netloc, parsed.path.strip("/")


def exact_missingness(
    missingness_copy,
    intercept_pct,
    missingness,
    ground_truth,
    split_1,
    split_2,
    z,
    seed=42,
    max_attempts=20,
    tolerance=0.10
):
    """
    Generate MAR/MNAR missingness using repeated feature selections.

    Each attempt:
      1. Selects new MAR/MNAR feature indices.
      2. Keeps those indices fixed during threshold search.
      3. Finds the threshold closest to requested missingness.

    Returns the best mask found across all attempts.
    """

    target_rate = float(missingness)

    rng = np.random.default_rng(seed)

    n_features = ground_truth.shape[1]

    mar_size = min(11, n_features)
    mnar_size = min(5, n_features)

    best_mask = None
    best_overlap = None
    best_rate = None
    best_error = np.inf

    best_mar_indices = None
    best_mnar_indices = None
    best_attempt = None

    for attempt in range(max_attempts):

        # New feature selection for this attempt
        mar_indices = rng.integers(
            0,
            n_features,
            size=mar_size
        )

        mnar_indices = rng.integers(
            0,
            n_features,
            size=mnar_size
        )

        # Keep feature indices fixed within this attempt
        for total_threshold in np.linspace(0, 1, 101):

            mar_threshold = total_threshold * split_1
            mnar_threshold = total_threshold * split_2

            mask, overlap = convert_to_mar_mnar(
                ground_truth,
                mar_threshold,
                mnar_threshold,
                z,
                mar_indices=mar_indices,
                mnar_indices=mnar_indices
            )

            realized_rate = float(np.mean(mask))
            error = abs(realized_rate - target_rate)

            if error < best_error:

                best_error = error
                best_mask = mask.copy()
                best_overlap = overlap
                best_rate = realized_rate

                best_mar_indices = mar_indices.copy()
                best_mnar_indices = mnar_indices.copy()
                best_attempt = attempt + 1

            if best_error <= 0.001:
                break

        print(
            f"Attempt {attempt + 1}/{max_attempts}: "
            f"Best missingness={best_rate:.4f}, "
            f"Error={best_error:.4f}",
            flush=True
        )

        # Stop once tolerance is satisfied
        if best_error <= tolerance:
            break

    if best_mask is None or best_error > tolerance:
        raise ValueError(
            f"Unable to achieve requested missingness after "
            f"{max_attempts} attempts. "
            f"Target={target_rate:.4f}, "
            f"Closest={best_rate:.4f}, "
            f"Error={best_error:.4f}"
        )

    print("\n--- Missingness Generation ---")
    print("Requested missingness:", target_rate)
    print("Realized missingness:", best_rate)
    print("MAR ratio:", split_1)
    print("MNAR ratio:", split_2)
    print("Overlap percentage:", best_overlap)
    print("Best attempt:", best_attempt)
    print("MAR feature indices:", best_mar_indices)
    print("MNAR feature indices:", best_mnar_indices)
    print("Absolute error:", best_error)

    return best_mask, best_overlap, best_rate


def lambda_handler(event, context):

    # 1. Read configuration
    base_dir = event["base_dir"]
    dataset_name = event["dataset"]
    target_column = event["target_column"]
    reference_results_uri = event["reference_results"]

    missingness_rate = float(event["missingness_rate"])
    mar_ratio = float(event["mar_ratio"])
    mnar_ratio = float(event["mnar_ratio"])

    trials = int(event.get("trials", 1))
    seed = int(event.get("seed", 42))

    if not 0 < missingness_rate < 1:
        raise ValueError("Invalid missingness rate.")

    if mar_ratio < 0 or mnar_ratio < 0:
        raise ValueError("Invalid MAR/MNAR ratios.")

    if not np.isclose(mar_ratio + mnar_ratio, 1.0):
        raise ValueError("MAR and MNAR ratios must sum to 1.")

    if trials != 1:
        raise ValueError(
            "Target Lambda currently supports one trial per invocation."
        )

    np.random.seed(seed)
    random.seed(seed)

    # 2. Load target dataset
    bucket, prefix = parse_s3_path(base_dir)

    dataset_key = "/".join([
        prefix, "datasets", dataset_name
    ])

    response = s3.get_object(
        Bucket=bucket,
        Key=dataset_key
    )

    data = pd.read_csv(
        io.BytesIO(response["Body"].read())
    )

    if target_column not in data.columns:
        raise ValueError("Target column not found.")

    columns_to_drop = [target_column]

    if "ID" in data.columns:
        columns_to_drop.append("ID")

    X = data.drop(columns=columns_to_drop)
    target = data[target_column].to_numpy()

    if X.isna().any().any():
        raise ValueError("Target dataset contains missing values.")

    if not all(
        pd.api.types.is_numeric_dtype(dtype)
        for dtype in X.dtypes
    ):
        raise ValueError("Target features must be numeric.")

    # 3. Normalize target features
    scaler = MinMaxScaler()

    ground_truth = pd.DataFrame(
        scaler.fit_transform(X),
        columns=X.columns
    )

    # 4. Load reference results
    ref_bucket, ref_key = parse_s3_path(reference_results_uri)

    reference_response = s3.get_object(
        Bucket=ref_bucket,
        Key=ref_key
    )

    reference_results = pickle.loads(
        reference_response["Body"].read()
    )

    prev_methods = reference_results["methods"]
    prev_features = reference_results["reference_features"]

    prev_errors = np.asarray(
        reference_results["columnwise_squared_errs"],
        dtype=float
    )

    expected_shape = (
        len(prev_methods),
        len(prev_features)
    )

    if prev_errors.shape != expected_shape:
        raise ValueError(
            f"Reference error shape {prev_errors.shape} "
            f"does not match {expected_shape}."
        )

    # 5. Generate target missingness
    z = generate_uniform_matrix(ground_truth)

    # Generate fixed-budget MAR/MNAR missingness
    missingness_mask, missingness_metadata = generate_mixed_missingness(
        dataset=ground_truth,
        missingness_rate=missingness_rate,
        mar_ratio=mar_ratio,
        mnar_ratio=mnar_ratio,
        seed=seed
    )

    # Apply the missingness mask
    incomplete = ground_truth.to_numpy(dtype=float).copy()
    incomplete[missingness_mask] = np.nan

    # Verify actual missingness
    actual_missingness = float(np.isnan(incomplete).mean())

    if not np.isclose(
        actual_missingness,
        missingness_metadata["realized_missingness"],
        atol=1e-8
    ):
        raise ValueError(
            "Selected mask and actual missingness disagree."
        )

    print("\n--- TARGET MISSINGNESS ---")
    print("Requested:", missingness_rate)
    print("Realized:", actual_missingness)
    print("MAR entries:", missingness_metadata["mar_missing_count"])
    print("MNAR entries:", missingness_metadata["mnar_missing_count"])

    missingness_type = f"EHR_{mar_ratio}_{mnar_ratio}"

    print("Target missingness:", actual_missingness)

    # 6. Evaluate methods
    (
        nrmses,
        fprs,
        tprs,
        aurocs,
        X_train,
        columnwise_squared_errs
    ) = evaluate_over_methods(
        methods=["combination", "GAIN", "median"],
        data=incomplete,
        trials=trials,
        missing_rate=missingness_rate,
        missingness_type=missingness_type,
        dataset_name=dataset_name.replace(".csv", ""),
        hint_rate_vals=None,
        alpha_vals=None,
        ground_truth=ground_truth.to_numpy(dtype=float),
        target=target,
        current_features=prev_features,
        prev_columnwize_squared_errors=prev_errors,
        prev_methods=prev_methods,
        save_plots=False
    )

    # 7. Preserve results
    results = {
        "dataset": dataset_name,
        "target_column": target_column,
        "feature_names": X.columns.tolist(),
        "reference_results_uri": reference_results_uri,
        "configuration": {
            "missingness_rate": missingness_rate,
            "mar_ratio": mar_ratio,
            "mnar_ratio": mnar_ratio,
            "seed": seed,
            "trials": trials
        },
        "missingness": missingness_metadata,
        "methods": ["combination", "GAIN", "median"],
        "nrmses": nrmses,
        "fprs": fprs,
        "tprs": tprs,
        "aurocs": aurocs,
        "X_train": X_train,
        "columnwise_squared_errs": columnwise_squared_errs
    }

    # 8. Save target results
    safe_name = re.sub(
        r"[^A-Za-z0-9_-]",
        "_",
        dataset_name.replace(".csv", "")
    )

    result_key = "/".join([
        prefix,
        "results",
        "target",
        safe_name,
        f"missingness_{missingness_rate}",
        missingness_type,
        f"seed_{seed}.pkl"
    ])

    buffer = io.BytesIO()
    pickle.dump(
        results,
        buffer,
        protocol=pickle.HIGHEST_PROTOCOL
    )

    s3.put_object(
        Bucket=bucket,
        Key=result_key,
        Body=buffer.getvalue()
    )

    result_uri = f"s3://{bucket}/{result_key}"

    return {
        "statusCode": 200,
        "body": json.dumps({
            "status": "completed",
            "dataset": dataset_name,
            "reference_results": reference_results_uri,
            "realized_missingness": actual_missingness,
            "result_uri": result_uri
        })
    }