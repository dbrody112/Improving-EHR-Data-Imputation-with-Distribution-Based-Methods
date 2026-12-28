# -*- coding: utf-8 -*-
"""
Created on Mon Feb 28 17:09:58 2022

@author: potat
"""

import pandas as pd
import numpy as np



def generate_uniform_matrix(dataset):
    cols = len(dataset.columns)
    rows = len(dataset)
    
    z = np.random.uniform(size = (rows,cols))
    
    return z

def convert_to_mcar(dataset,t, z):
    binary_z = (z <= t).astype('float')
    
    return binary_z
    

def convert_to_mar(dataset, t, z, feature_indices=None):

    binary_z = (z <= t).astype(int)

    size = min(11, len(dataset.columns))

    if feature_indices is None:
        feature_indices = np.random.randint(
            0,
            len(dataset.columns),
            size
        )

    feature_col = dataset.columns[0]

    median_val = np.median(
        dataset[feature_col].values
    )

    median_z = (
        dataset[feature_col].values <= median_val
    ).astype(int)

    for idx in feature_indices[1:size-1]:
        binary_z[:, idx] = (
            binary_z[:, idx] & median_z
        )

    return binary_z.astype(float)


def convert_to_mnar(dataset, t, z, feature_indices=None):

    binary_z = (z <= t).astype(int)

    size = min(5, len(dataset.columns))

    if feature_indices is None:
        feature_indices = np.random.randint(
            0,
            len(dataset.columns),
            size
        )

    for idx in feature_indices:

        median_val = np.median(
            dataset[dataset.columns[idx]].values
        )

        median_z = (
            dataset[dataset.columns[idx]].values <= median_val
        ).astype(int)

        binary_z[:, idx] = (
            binary_z[:, idx] & median_z
        )

    return binary_z.astype(float)


def convert_to_mar_mnar(
    dataset,
    t1,
    t2,
    z,
    mar_indices=None,
    mnar_indices=None
):

    mar_dataset = convert_to_mar(
        dataset,
        t1,
        z,
        feature_indices=mar_indices
    )

    mnar_dataset = convert_to_mnar(
        dataset,
        t2,
        z,
        feature_indices=mnar_indices
    )

    mar_mask = mar_dataset.astype(bool)
    mnar_mask = mnar_dataset.astype(bool)

    combined_mask = mar_mask | mnar_mask

    overlap_mask = mar_mask & mnar_mask

    overlap_percentage = float(
        np.mean(overlap_mask)
    )

    return (
        combined_mask.astype(float),
        overlap_percentage
    )
    
def translate_to_dataset(binary_z, dataset):
    """
    Apply a binary missingness mask to a dataset.

    1 = missing
    0 = observed
    """

    mask = np.asarray(binary_z, dtype=bool)

    data = np.asarray(
        dataset,
        dtype=float
    ).copy()

    if mask.shape != data.shape:
        raise ValueError(
            "Missingness mask and dataset shapes do not match."
        )

    data[mask] = np.nan

    return data
    


def convert_to_numerical(dataset, categorical_cols):
    for col in categorical_cols:
        dataset[col] = dataset[col].astype('category')
        dataset[col] = dataset[col].cat.codes
    return dataset

def generate_mcar_mar_mnar(dataset,t):
    z = generate_uniform_matrix(dataset)
    
    mcar_dataset = convert_to_mcar(dataset,t,z)
    mcar_dataset = translate_to_dataset(mcar_dataset,dataset)
    
    mar_dataset = convert_to_mcar(dataset,t,z)
    mar_dataset = translate_to_dataset(mar_dataset,dataset)
    
    mnar_dataset = convert_to_mcar(dataset,t,z)
    mnar_dataset = translate_to_dataset(mnar_dataset,dataset)
    
    
    return mcar_dataset, mnar_dataset, mar_dataset


def generate_mixed_missingness(
    dataset,
    missingness_rate,
    mar_ratio,
    mnar_ratio,
    seed=42,
    min_observed_per_column=100
):
    """
    Generate fixed-budget MAR/MNAR-inspired missingness.

    Guarantees:
      - Requested total missingness count, subject to rounding
      - Requested MAR/MNAR assignment counts
      - No overlap between MAR and MNAR assignments
      - Minimum observed values per feature
      - Reproducible sampling

    Uses vectorized weighted sampling without replacement.
    """

    rng = np.random.default_rng(seed)

    X = np.asarray(dataset, dtype=float)

    if X.ndim != 2:
        raise ValueError("Dataset must be two-dimensional.")

    n_rows, n_cols = X.shape
    n_total = X.size

    if not 0 <= missingness_rate <= 1:
        raise ValueError("Invalid missingness rate.")

    if mar_ratio < 0 or mnar_ratio < 0:
        raise ValueError("Ratios must be nonnegative.")

    if not np.isclose(mar_ratio + mnar_ratio, 1.0):
        raise ValueError("MAR/MNAR ratios must sum to 1.")

    if not np.all(np.isfinite(X)):
        raise ValueError("Dataset must contain finite values.")

    if not 0 <= min_observed_per_column <= n_rows:
        raise ValueError(
            "Invalid minimum observed values per column."
        )

    n_missing = int(round(n_total * missingness_rate))

    n_mar = int(round(n_missing * mar_ratio))
    n_mnar = n_missing - n_mar

    max_missing_per_column = (
        n_rows - min_observed_per_column
    )

    total_capacity = (
        max_missing_per_column * n_cols
    )

    if n_missing > total_capacity:
        raise ValueError(
            "Requested missingness exceeds available "
            "capacity under the per-column constraint."
        )

    # --------------------------------------------------
    # MAR preference scores
    # --------------------------------------------------

    reference_values = X[:, 0]
    reference_median = np.median(reference_values)

    mar_preference = (
        reference_values <= reference_median
    ).astype(float)

    mar_scores = np.repeat(
        mar_preference[:, None],
        n_cols,
        axis=1
    )

    mar_scores[:, 0] = 0.0

    # --------------------------------------------------
    # MNAR preference scores
    # --------------------------------------------------

    feature_medians = np.median(X, axis=0)

    mnar_scores = (
        X <= feature_medians
    ).astype(float)

    baseline = 0.05

    mar_weights = baseline + mar_scores
    mnar_weights = baseline + mnar_scores

    # --------------------------------------------------
    # Weighted sampling with column capacity
    # --------------------------------------------------

    mask = np.zeros(
        (n_rows, n_cols),
        dtype=bool
    )

    missing_counts = np.zeros(
        n_cols,
        dtype=int
    )

    def sample_weighted(weights, count):

        if count == 0:
            return

        # Weighted random priority for each entry
        random_values = rng.uniform(
            low=np.finfo(float).tiny,
            high=1.0,
            size=weights.shape
        )

        priorities = (
            -np.log(random_values) / weights
        )

        # Exclude already missing entries
        priorities[mask] = np.inf

        # Process each column independently
        remaining_capacity = (
            max_missing_per_column - missing_counts
        )

        # Allocate the requested number of entries
        # across columns according to their total weights
        column_weights = np.sum(
            np.where(~mask, weights, 0.0),
            axis=0
        )

        column_weights[
            remaining_capacity <= 0
        ] = 0.0

        if column_weights.sum() <= 0:
            raise ValueError(
                "No capacity remains for missingness."
            )

        # Initial proportional allocation
        expected = (
            count * column_weights / column_weights.sum()
        )

        allocation = np.floor(expected).astype(int)

        allocation = np.minimum(
            allocation,
            remaining_capacity
        )

        # Distribute remaining entries
        remaining = count - allocation.sum()

        while remaining > 0:

            available = (
                remaining_capacity - allocation
            )

            eligible_cols = np.where(
                available > 0
            )[0]

            if len(eligible_cols) == 0:
                raise ValueError(
                    "Insufficient remaining capacity."
                )

            # Prefer columns with larger residual weights
            residual_weights = (
                expected[eligible_cols]
                - allocation[eligible_cols]
            )

            residual_weights = np.maximum(
                residual_weights,
                0.0
            )

            if residual_weights.sum() == 0:
                residual_weights = np.ones_like(
                    residual_weights
                )

            selected_col = rng.choice(
                eligible_cols,
                p=residual_weights / residual_weights.sum()
            )

            allocation[selected_col] += 1
            remaining -= 1

        # Select entries within each column
        for col in range(n_cols):

            n_select = allocation[col]

            if n_select == 0:
                continue

            eligible_rows = np.where(
                ~mask[:, col]
            )[0]

            col_priorities = priorities[
                eligible_rows,
                col
            ]

            selected_positions = np.argpartition(
                col_priorities,
                n_select - 1
            )[:n_select]

            selected_rows = eligible_rows[
                selected_positions
            ]

            mask[selected_rows, col] = True

            missing_counts[col] += n_select

    # MAR assignments
    sample_weighted(
        mar_weights,
        n_mar
    )

    # MNAR assignments
    sample_weighted(
        mnar_weights,
        n_mnar
    )

    # --------------------------------------------------
    # Validate results
    # --------------------------------------------------

    observed_counts = np.sum(
        ~mask,
        axis=0
    )

    if np.any(
        observed_counts < min_observed_per_column
    ):
        raise RuntimeError(
            "Minimum observed-value constraint violated."
        )

    if int(mask.sum()) != n_missing:
        raise RuntimeError(
            "Generated missingness count does not match "
            "the requested budget."
        )

    metadata = {
        "requested_missingness": float(missingness_rate),
        "realized_missingness": float(np.mean(mask)),
        "mar_ratio": float(mar_ratio),
        "mnar_ratio": float(mnar_ratio),
        "mar_missing_count": int(n_mar),
        "mnar_missing_count": int(n_mnar),
        "min_observed_per_column": int(
            min_observed_per_column
        ),
        "observed_per_column": observed_counts.tolist(),
        "seed": int(seed)
    }

    return mask, metadata



#4:7
#9:
print(float("EHR_0.2_0.8"[9:]))

    
    
    
    