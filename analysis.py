# -*- coding: utf-8 -*-
"""
Analysis of distribution-based imputation experiments.

Loads AWS Lambda results from S3 and generates:
1. Column-wise NRMSE heatmaps
2. Overall NRMSE comparisons
3. AUROC comparisons
4. Realized missingness comparisons

Supports both transfer directions.
"""

import io
import os
import pickle

import boto3
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
# ============================================================

BUCKET = "ehr-imputation-research-307752213153"
PREFIX = "imputation/results/target"

MISSINGNESS_RATE = 0.8
SEED = 42

MISSINGNESS_TYPES = [
    "EHR_0.2_0.8",
    "EHR_0.5_0.5",
    "EHR_0.8_0.2"
]

TRANSFER_DIRECTIONS = {
    "Credit Card → Messidor": "messidor",
    "Messidor → Credit Card": "credit_card"
}

OUTPUT_DIR = "analysis_results"

os.makedirs(OUTPUT_DIR, exist_ok=True)

s3 = boto3.client("s3", region_name="us-east-1")

sns.set_theme(style="whitegrid")


# ============================================================
# LOAD RESULTS
# ============================================================

def load_results(dataset, missingness_type):

    key = (
        f"{PREFIX}/{dataset}/"
        f"missingness_{MISSINGNESS_RATE}/"
        f"{missingness_type}/"
        f"seed_{SEED}.pkl"
    )

    response = s3.get_object(
        Bucket=BUCKET,
        Key=key
    )

    return pickle.loads(
        response["Body"].read()
    )

def calculate_selection_accuracy(combination, gain, median):

    combination = np.asarray(combination, dtype=float)
    gain = np.asarray(gain, dtype=float)
    median = np.asarray(median, dtype=float)

    finite = (
        np.isfinite(combination)
        & np.isfinite(gain)
        & np.isfinite(median)
    )

    tied = np.isclose(
        gain, median, rtol=0, atol=1e-12
    )

    selected_gain = np.isclose(
        combination, gain, rtol=0, atol=1e-12
    )

    selected_median = np.isclose(
        combination, median, rtol=0, atol=1e-12
    )

    unambiguous = selected_gain ^ selected_median
    valid = finite & ~tied & unambiguous

    gain_better = gain < median

    correct = (
        (selected_gain & gain_better)
        | (selected_median & ~gain_better)
    )

    evaluated = int(np.sum(valid))

    return {
        "accuracy": float(np.mean(correct[valid])) if evaluated else np.nan,
        "correct": int(np.sum(correct[valid])),
        "evaluated": evaluated,
        "ties": int(np.sum(finite & tied)),
        "invalid": int(np.sum(~finite)),
        "ambiguous": int(np.sum(finite & ~tied & ~unambiguous))
    }
# ============================================================
# EXTRACT RESULTS
# ============================================================

records = []
columnwise_results = {}

for direction, dataset in TRANSFER_DIRECTIONS.items():

    for missingness_type in MISSINGNESS_TYPES:

        print(
            f"Loading {direction}: {missingness_type}"
        )

        result = load_results(
            dataset,
            missingness_type
        )

        methods = result["methods"]

        # Overall NRMSE
        nrmse_lookup = {
            row[0]: float(row[1])
            for row in result["nrmses"]
        }

        # AUROC
        auroc_lookup = {
            row[0]: float(row[1])
            for row in result["aurocs"]
        }

        missingness_metadata = result["missingness"]

        realized_missingness = missingness_metadata[
            "realized_missingness"
        ]

        for method in methods:

            records.append({
                "Direction": direction,
                "Missingness Type": missingness_type,
                "Method": method,
                "NRMSE": nrmse_lookup[method],
                "AUROC": auroc_lookup[method],
                "Realized Missingness": realized_missingness
            })

        columnwise_results[
            (direction, missingness_type)
        ] = {
            "methods": methods,
            "errors": np.asarray(
                result["columnwise_squared_errs"],
                dtype=float
            ),
            "features": result["feature_names"]
        }


df = pd.DataFrame(records)

df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "experiment_summary.csv"
    ),
    index=False
)


# ============================================================
# 1. COLUMN-WISE NRMSE HEATMAPS
# ============================================================

for (direction, missingness_type), result in (
    columnwise_results.items()
):

    errors = result["errors"]
    methods = result["methods"]
    features = result["features"]

    heatmap_df = pd.DataFrame(
        errors,
        index=methods,
        columns=features
    )

    fig, ax = plt.subplots(
        figsize=(max(12, len(features) * 0.6), 4)
    )

    sns.heatmap(
        heatmap_df,
        cmap="bone",
        annot=True,
        fmt=".3f",
        linewidths=0.5,
        ax=ax
    )

    ax.set_title(
        f"{direction}\n{missingness_type}"
    )

    ax.set_xlabel("Feature")
    ax.set_ylabel("Imputation Method")

    plt.xticks(rotation=45, ha="right")

    plt.tight_layout()

    safe_direction = direction.replace(
        " → ", "_to_"
    ).replace(" ", "_")

    filename = (
        f"heatmap_{safe_direction}_"
        f"{missingness_type}.png"
    )

    fig.savefig(
        os.path.join(OUTPUT_DIR, filename),
        dpi=300
    )

    plt.close(fig)


# ============================================================
# 2. OVERALL NRMSE COMPARISON
# ============================================================

for direction in TRANSFER_DIRECTIONS:

    subset = df[
        df["Direction"] == direction
    ]

    fig, ax = plt.subplots(figsize=(10, 6))

    sns.barplot(
        data=subset,
        x="Missingness Type",
        y="NRMSE",
        hue="Method",
        errorbar=None,
        ax=ax
    )

    ax.set_title(
        f"Overall NRMSE: {direction}"
    )

    ax.set_ylabel("NRMSE (Lower is Better)")
    ax.set_xlabel("Missingness Configuration")

    plt.tight_layout()

    filename = (
        "nrmse_"
        + direction.replace(
            " → ", "_to_"
        ).replace(" ", "_")
        + ".png"
    )

    fig.savefig(
        os.path.join(OUTPUT_DIR, filename),
        dpi=300
    )

    plt.close(fig)


# ============================================================
# 3. AUROC COMPARISON
# ============================================================

for direction in TRANSFER_DIRECTIONS:

    subset = df[
        df["Direction"] == direction
    ]

    fig, ax = plt.subplots(figsize=(10, 6))

    sns.barplot(
        data=subset,
        x="Missingness Type",
        y="AUROC",
        hue="Method",
        errorbar=None,
        ax=ax
    )

    ax.set_title(
        f"AUROC: {direction}"
    )

    ax.set_ylabel("AUROC (Higher is Better)")
    ax.set_xlabel("Missingness Configuration")

    plt.tight_layout()

    filename = (
        "auroc_"
        + direction.replace(
            " → ", "_to_"
        ).replace(" ", "_")
        + ".png"
    )

    fig.savefig(
        os.path.join(OUTPUT_DIR, filename),
        dpi=300
    )

    plt.close(fig)


# ============================================================
# 4. REALIZED MISSINGNESS
# ============================================================

missingness_df = df.drop_duplicates(
    subset=["Direction", "Missingness Type"]
)

fig, ax = plt.subplots(figsize=(10, 6))

sns.barplot(
    data=missingness_df,
    x="Missingness Type",
    y="Realized Missingness",
    hue="Direction",
    errorbar=None,
    ax=ax
)

ax.axhline(
    MISSINGNESS_RATE,
    color="red",
    linestyle="--",
    label="Requested Missingness"
)

ax.set_title("Requested vs. Realized Missingness")
ax.set_ylabel("Missingness Rate")

plt.tight_layout()

fig.savefig(
    os.path.join(
        OUTPUT_DIR,
        "realized_missingness.png"
    ),
    dpi=300
)

plt.close(fig)

# ============================================================
# 5. COMBINATION SELECTION ACCURACY
# ============================================================

selection_records = []

for (direction, missingness_type), result in columnwise_results.items():

    methods = result["methods"]
    errors = result["errors"]

    method_errors = {
        method: errors[i]
        for i, method in enumerate(methods)
    }

    required = {"combination", "GAIN", "median"}

    if not required.issubset(method_errors):
        continue

    metrics = calculate_selection_accuracy(
        method_errors["combination"],
        method_errors["GAIN"],
        method_errors["median"]
    )

    selection_records.append({
        "Direction": direction,
        "Missingness Type": missingness_type,
        "Selection Accuracy": metrics["accuracy"],
        "Correct": metrics["correct"],
        "Evaluated": metrics["evaluated"],
        "Ties": metrics["ties"],
        "Invalid": metrics["invalid"],
        "Ambiguous": metrics["ambiguous"]
    })


selection_df = pd.DataFrame(selection_records)

selection_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "selection_accuracy_summary.csv"
    ),
    index=False
)

if not selection_df.empty:

    plot_df = selection_df.dropna(
        subset=["Selection Accuracy"]
    )

    if not plot_df.empty:

        fig, ax = plt.subplots(figsize=(11, 6))

        sns.barplot(
            data=plot_df,
            x="Missingness Type",
            y="Selection Accuracy",
            hue="Direction",
            errorbar=None,
            ax=ax
        )

        ax.set_ylim(0, 1)

        ax.set_title(
            "Combination Method: Correct Imputer Selection"
        )

        ax.set_xlabel("Missingness Configuration")
        ax.set_ylabel("Selection Accuracy")

        for container in ax.containers:

            labels = [
                f"{bar.get_height() * 100:.1f}%"
                for bar in container
            ]

            ax.bar_label(
                container,
                labels=labels,
                padding=3
            )

        plt.tight_layout()

        fig.savefig(
            os.path.join(
                OUTPUT_DIR,
                "combination_selection_accuracy.png"
            ),
            dpi=300
        )

        plt.close(fig)


# ============================================================
# 6. COMBINATION AUROC IMPROVEMENT
# ============================================================

auroc_records = []

for (direction, missingness_type), group in df.groupby(
    ["Direction", "Missingness Type"]
):

    aurocs = dict(
        zip(group["Method"], group["AUROC"])
    )

    required = {"combination", "GAIN", "median"}

    if not required.issubset(aurocs):
        continue

    combination_auc = aurocs["combination"]
    gain_auc = aurocs["GAIN"]
    median_auc = aurocs["median"]

    best_individual_auc = max(
        gain_auc,
        median_auc
    )

    delta_auc = (
        combination_auc - best_individual_auc
    )

    auroc_records.append({
        "Direction": direction,
        "Missingness Type": missingness_type,
        "Combination AUROC": combination_auc,
        "GAIN AUROC": gain_auc,
        "Median AUROC": median_auc,
        "Best Individual AUROC": best_individual_auc,
        "Delta AUROC": delta_auc
    })


auroc_df = pd.DataFrame(auroc_records)

auroc_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "auroc_improvement_summary.csv"
    ),
    index=False
)

if not auroc_df.empty:

    fig, ax = plt.subplots(figsize=(11, 6))

    sns.barplot(
        data=auroc_df,
        x="Missingness Type",
        y="Delta AUROC",
        hue="Direction",
        errorbar=None,
        ax=ax
    )

    ax.axhline(
        0,
        color="black",
        linestyle="--",
        linewidth=1
    )

    ax.set_title(
        "Combination AUROC Improvement Over Best Individual Imputer"
    )

    ax.set_xlabel("Missingness Configuration")
    ax.set_ylabel("ΔAUROC")

    plt.tight_layout()

    fig.savefig(
        os.path.join(
            OUTPUT_DIR,
            "combination_auroc_improvement.png"
        ),
        dpi=300
    )

    plt.close(fig)


print("\nSelection accuracy summary:")
print(selection_df.to_string(index=False))

print("\nAUROC improvement summary:")
print(auroc_df.to_string(index=False))

# ============================================================
# 7. ORACLE VS COMBINATION NRMSE
# ============================================================

oracle_records = []

for (direction, missingness_type), result in columnwise_results.items():

    methods = result["methods"]
    errors = result["errors"]

    method_errors = {
        method: np.asarray(errors[i], dtype=float)
        for i, method in enumerate(methods)
    }

    required = {"combination", "GAIN", "median"}

    if not required.issubset(method_errors):
        continue

    combination = method_errors["combination"]
    gain = method_errors["GAIN"]
    median = method_errors["median"]

    # Use only features with valid errors for all methods
    valid = (
        np.isfinite(combination)
        & np.isfinite(gain)
        & np.isfinite(median)
    )

    if not np.any(valid):
        continue

    oracle_errors = np.minimum(gain[valid], median[valid])

    combination_errors = combination[valid]
    gain_errors = gain[valid]
    median_errors = median[valid]

    combination_errors = combination[valid]

    oracle_nrmse = float(
        np.mean(oracle_errors)
    )

    combination_nrmse = float(
        np.mean(combination_errors)
    )
    gain_nrmse = float(np.mean(gain_errors))
    median_nrmse = float(np.mean(median_errors))

    regret = combination_nrmse - oracle_nrmse

    oracle_records.append({
        "Direction": direction,
        "Missingness Type": missingness_type,
        "Oracle NRMSE": oracle_nrmse,
        "Combination NRMSE": combination_nrmse,
        "GAIN NRMSE": gain_nrmse,
        "Median NRMSE": median_nrmse,
        "Regret": regret,
        "Features Evaluated": int(np.sum(valid))
})


oracle_df = pd.DataFrame(oracle_records)

oracle_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "oracle_vs_combination_nrmse.csv"
    ),
    index=False
)


# Convert to long format for visualization
plot_df = oracle_df.melt(
    id_vars=["Direction", "Missingness Type"],
    value_vars=[
    "Oracle NRMSE",
    "Combination NRMSE",
    "GAIN NRMSE",
    "Median NRMSE"
],
    var_name="Method",
    value_name="NRMSE"
)


# Separate plot for each transfer direction
for direction in oracle_df["Direction"].unique():

    subset = plot_df[
        plot_df["Direction"] == direction
    ]

    fig, ax = plt.subplots(figsize=(10, 6))

    sns.barplot(
        data=subset,
        x="Missingness Type",
        y="NRMSE",
        hue="Method",
        errorbar=None,
        ax=ax
    )

    ax.set_title(
        f"Oracle vs Combination NRMSE: {direction}"
    )

    ax.set_xlabel("Missingness Configuration")
    ax.set_ylabel("Average NRMSE (Lower is Better)")

    plt.tight_layout()

    safe_direction = (
        direction.replace(" → ", "_to_")
        .replace(" ", "_")
    )

    fig.savefig(
        os.path.join(
            OUTPUT_DIR,
            f"oracle_vs_combination_{safe_direction}.png"
        ),
        dpi=300
    )

    plt.close(fig)


print("\nOracle vs Combination NRMSE:")
print(oracle_df.to_string(index=False))



print("\nAnalysis complete.")
print("Results saved to:", OUTPUT_DIR)