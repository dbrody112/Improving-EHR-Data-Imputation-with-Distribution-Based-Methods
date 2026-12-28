import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import boto3
from botocore.config import Config


# ============================================================
# AWS CONFIGURATION
# ============================================================

REGION = "us-east-1"

BASE_DIR = (
    "s3://ehr-imputation-research-307752213153/imputation/"
)

REFERENCE_LAMBDA = "reference-imputation"
TARGET_LAMBDA = "target-imputation"

REFERENCE_DATASET = "messidor.csv"
REFERENCE_TARGET = "Class"

TARGET_DATASET = "credit_card.csv"
TARGET_COLUMN = "default.payment.next.month"


# ============================================================
# EXPERIMENT CONFIGURATION
# ============================================================

MISSINGNESS_RATE = 0.8

MISSINGNESS_RATIOS = [
    (0.2, 0.8),
    (0.5, 0.5),
    (0.8, 0.2)
]

TRIALS = 1
SEED = 42

MAX_WORKERS = 3


# ============================================================
# AWS CLIENT
# ============================================================

lambda_client = boto3.client(
    "lambda",
    region_name=REGION,
    config=Config(
        connect_timeout=10,
        read_timeout=900,
        retries={
            "mode": "standard",
            "total_max_attempts": 2
        },
        max_pool_connections=MAX_WORKERS + 2
    )
)


# ============================================================
# LAMBDA INVOCATION
# ============================================================

def invoke_lambda(function_name, payload):

    response = lambda_client.invoke(
        FunctionName=function_name,
        InvocationType="RequestResponse",
        Payload=json.dumps(payload).encode("utf-8")
    )

    raw_response = response["Payload"].read()

    result = json.loads(raw_response)

    if response.get("FunctionError"):
        raise RuntimeError(
            f"{function_name} failed:\n"
            f"{json.dumps(result, indent=2)}"
        )

    if result.get("statusCode") != 200:
        raise RuntimeError(
            f"{function_name} returned an error:\n"
            f"{json.dumps(result, indent=2)}"
        )

    body = result.get("body", {})

    if isinstance(body, str):
        body = json.loads(body)

    if body.get("status") != "completed":
        raise RuntimeError(
            f"{function_name} did not complete successfully: "
            f"{body}"
        )

    if not body.get("result_uri"):
        raise RuntimeError(
            f"{function_name} did not return a result URI."
        )

    return body


# ============================================================
# RUN ONE EXPERIMENT CONFIGURATION
# ============================================================

def run_experiment(mar_ratio, mnar_ratio):

    experiment_name = (
        f"EHR_{mar_ratio}_{mnar_ratio}"
    )

    start_time = time.time()

    print(
        f"\n[{experiment_name}] Starting experiment",
        flush=True
    )

    # --------------------------------------------------------
    # STEP 1: REFERENCE EXPERIMENT
    # --------------------------------------------------------

    reference_payload = {
        "base_dir": BASE_DIR,
        "dataset": REFERENCE_DATASET,
        "target_column": REFERENCE_TARGET,
        "missingness_rate": MISSINGNESS_RATE,
        "mar_ratio": mar_ratio,
        "mnar_ratio": mnar_ratio,
        "trials": TRIALS,
        "seed": SEED
    }

    print(
        f"[{experiment_name}] Running reference Lambda",
        flush=True
    )

    reference_result = invoke_lambda(
        REFERENCE_LAMBDA,
        reference_payload
    )

    reference_uri = reference_result["result_uri"]

    print(
        f"[{experiment_name}] Reference completed: "
        f"{reference_uri}",
        flush=True
    )

    # --------------------------------------------------------
    # STEP 2: TARGET EXPERIMENT
    # --------------------------------------------------------

    target_payload = {
        "base_dir": BASE_DIR,
        "dataset": TARGET_DATASET,
        "target_column": TARGET_COLUMN,
        "reference_results": reference_uri,
        "missingness_rate": MISSINGNESS_RATE,
        "mar_ratio": mar_ratio,
        "mnar_ratio": mnar_ratio,
        "trials": TRIALS,
        "seed": SEED
    }

    print(
        f"[{experiment_name}] Running target Lambda",
        flush=True
    )

    target_result = invoke_lambda(
        TARGET_LAMBDA,
        target_payload
    )

    target_uri = target_result["result_uri"]

    elapsed = time.time() - start_time

    print(
        f"[{experiment_name}] Completed in "
        f"{elapsed:.2f} seconds",
        flush=True
    )

    return {
        "experiment": experiment_name,
        "missingness_rate": MISSINGNESS_RATE,
        "mar_ratio": mar_ratio,
        "mnar_ratio": mnar_ratio,
        "reference_result": reference_uri,
        "target_result": target_uri,
        "reference_realized_missingness":
            reference_result.get("realized_missingness"),
        "target_realized_missingness":
            target_result.get("realized_missingness"),
        "elapsed_seconds": elapsed,
        "status": "completed"
    }


# ============================================================
# PARALLEL EXECUTION
# ============================================================

def main():

    start_time = time.time()

    results = []
    failures = []

    print("\n======================================")
    print("PARALLEL IMPUTATION EXPERIMENTS")
    print("======================================")

    print("Reference:", REFERENCE_DATASET)
    print("Target:", TARGET_DATASET)
    print("Missingness rate:", MISSINGNESS_RATE)
    print("Configurations:", len(MISSINGNESS_RATIOS))
    print("Maximum parallel workers:", MAX_WORKERS)

    with ThreadPoolExecutor(
        max_workers=MAX_WORKERS
    ) as executor:

        futures = {
            executor.submit(
                run_experiment,
                mar_ratio,
                mnar_ratio
            ): (mar_ratio, mnar_ratio)
            for mar_ratio, mnar_ratio
            in MISSINGNESS_RATIOS
        }

        for future in as_completed(futures):

            mar_ratio, mnar_ratio = futures[future]

            experiment_name = (
                f"EHR_{mar_ratio}_{mnar_ratio}"
            )

            try:
                result = future.result()
                results.append(result)

            except Exception as error:

                print(
                    f"\n[{experiment_name}] FAILED: {error}",
                    flush=True
                )

                failures.append({
                    "experiment": experiment_name,
                    "error": str(error)
                })

    total_elapsed = time.time() - start_time

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    print("\n======================================")
    print("EXPERIMENT SUMMARY")
    print("======================================")

    print("Successful:", len(results))
    print("Failed:", len(failures))
    print(
        "Total execution time:",
        f"{total_elapsed:.2f} seconds"
    )

    for result in results:

        print(
            f"\n{result['experiment']}"
        )

        print(
            "Reference:",
            result["reference_result"]
        )

        print(
            "Target:",
            result["target_result"]
        )

        print(
            "Reference missingness:",
            result["reference_realized_missingness"]
        )

        print(
            "Target missingness:",
            result["target_realized_missingness"]
        )

    if failures:
        print("\nFailed experiments:")

        for failure in failures:
            print(
                failure["experiment"],
                failure["error"]
            )

    # Save orchestration summary locally
    summary = {
        "configuration": {
            "reference_dataset": REFERENCE_DATASET,
            "target_dataset": TARGET_DATASET,
            "missingness_rate": MISSINGNESS_RATE,
            "seed": SEED,
            "trials": TRIALS
        },
        "successful_experiments": results,
        "failed_experiments": failures,
        "total_elapsed_seconds": total_elapsed
    }

    with open(
        "messidor_to_credit_card_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=2
        )

    print(
        "\nSummary saved to parallel_experiment_summary.json"
    )

    if failures:
        raise RuntimeError(
            f"{len(failures)} experiment(s) failed. "
            "See the summary for details."
        )


if __name__ == "__main__":
    main()