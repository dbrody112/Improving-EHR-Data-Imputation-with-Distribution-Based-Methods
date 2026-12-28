# Improving-EHR-Data-Imputation-with-Distribution-Based-Methods

A feature-level imputation selection framework that uses **distribution similarity** to choose between **Generative Adversarial Imputation Networks (GAIN)** and **median imputation**. The project investigates whether performance information from a reference dataset can guide imputation on a different target dataset, and how those choices affect downstream classification.

## Motivation

Missing observations are common in electronic health records (EHRs) and can affect downstream machine-learning models. Simple methods such as median imputation are inexpensive, while neural approaches such as GAIN can capture more complex relationships. Neither method is necessarily preferable for every feature or dataset.

This project explores whether the distribution of a target feature can help identify which imputer is more appropriate, using performance measured on similar reference features.

## Method

1. **Generate missingness.** Normalize the complete benchmark dataset and introduce a controlled missingness budget with MAR-inspired and MNAR-inspired weighted sampling. The overall missingness rate is approximately 80%, with three assignment ratios: 20/80, 50/50, and 80/20. The two assignment sets do not overlap, and the generator enforces a minimum observed count per column.
2. **Evaluate reference imputers.** Run GAIN and median imputation on the reference dataset, recording feature-level normalized root mean squared error (NRMSE).
3. **Match distributions.** Compare each target feature's observed distribution with reference feature distributions using the **Anderson–Darling k-sample statistic**.
4. **Select an imputer.** For each target feature, select the method with the lower reference error for its closest-matching reference feature. The resulting **Combination** dataset uses either GAIN or median values for each feature.
5. **Evaluate downstream utility.** Compare Combination, GAIN, and median using feature-level NRMSE and classification AUROC.

GAIN hyperparameters are searched with Hyperopt; the GAIN implementation also uses validation-NRMSE checkpoint selection to recover a valid model if training becomes numerically unstable.

> **Methodology note:** The fixed-budget generator uses MAR- and MNAR-*inspired* sampling preferences. It is not a formal guarantee of strict MAR or MNAR mechanisms. This exploratory evaluation uses UCI benchmark datasets, not clinical EHR data.

## Experimental setup

| Setting | Value |
| --- | --- |
| Datasets | UCI Credit Card Default and Messidor Features |
| Transfer directions | Credit Card → Messidor; Messidor → Credit Card |
| Missingness budget | 80% of feature entries, subject to rounding |
| MAR/MNAR-inspired assignment ratios | 20/80, 50/50, 80/20 |
| Candidate imputers | GAIN, median |
| Selection criterion | Reference feature NRMSE after Anderson–Darling matching |
| Downstream evaluation | Logistic regression AUROC |
| Runs represented in the reported results | One trial per configuration |

The reference and target roles are reversed to examine both transfer directions, producing six target evaluations.

## Results

**Combination achieved the highest AUROC in 2 of 6 configurations and never had the lowest AUROC among the three methods in any of the six.** This suggests competitive downstream predictive performance across both transfer directions, even though Combination did not consistently minimize reconstruction error.

![AUROC: Credit Card to Messidor](analysis_results/auroc_Credit_Card_to_Messidor.png)

![AUROC: Messidor to Credit Card](analysis_results/auroc_Messidor_to_Credit_Card.png)

*Place the two generated AUROC figures at the paths above to display them in GitHub.*

The candidate imputers showed limited feature-level complementarity in these experiments. More complementary candidate methods could offer additional opportunities for selection gains, but this remains a hypothesis for future evaluation. These single-trial results are descriptive, not evidence of statistical significance.

### Additional analyses

The analysis pipeline also supports:

- Feature-level selection accuracy, excluding ties and undefined errors.
- An **oracle NRMSE** benchmark that always chooses the lower-error method for each feature.
- Oracle-versus-Combination regret and comparisons with GAIN and median.
- AUROC difference between Combination and the better individual imputer.
- Column-wise NRMSE heatmaps and realized missingness summaries.

The oracle is a retrospective benchmark that uses ground-truth errors; it is not a deployable selection strategy. An NRMSE oracle does not necessarily maximize AUROC.

## Repository components

| Component | Purpose |
| --- | --- |
| `gain.py` | GAIN training and checkpoint selection |
| `utils.py` | GAIN normalization and supporting utilities |
| `testing_utils.py` | Hyperparameter search, evaluation, and feature matching |
| `uci_helper.py` | Missingness generation |
| `lambda_reference/` | Reference evaluation Lambda container and handler |
| `lambda_target/` | Target evaluation Lambda container and handler |
| `run_parallel_experiments.py` | Orchestrates independent missingness configurations across Lambda functions |
| `analysis.py` | Loads saved experiment results and produces figures and summary tables |

## Running the experiments

The distributed workflow uses **AWS Lambda**, **Amazon ECR**, and **Amazon S3**. Each Lambda accepts a base S3 directory, dataset name, target column, missingness rate, MAR/MNAR assignment ratios, and seed. The target Lambda additionally accepts the corresponding reference-results S3 URI.

1. Configure AWS credentials with permissions for Lambda invocation and the relevant S3 prefixes.
2. Upload the benchmark CSV files under the chosen `base_dir/datasets/` prefix.
3. Build and deploy the reference and target Lambda container images (see their respective `Dockerfile` files).
4. Update the dataset names, target columns, S3 base directory, and configuration values in `run_parallel_experiments.py`.
5. Run the orchestration and analysis scripts:

```bash
python run_parallel_experiments.py
python analysis.py
```

Reference results are saved under `results/reference/` and target results under `results/target/` within the configured S3 base directory. The `.pkl` outputs retain metrics, column-wise errors, configuration details, and realized missingness. The orchestration summary is written locally unless explicitly uploaded.

**Operational notes:** Lambda invocations have execution time limits, and long synchronous invocations can lose their client connection. Check S3 for completed results before retrying. Repeated runs with the same dataset, configuration, and seed may overwrite the same object key. Only unpickle files from trusted sources.

## Limitations and future work

- The results cover two benchmark datasets and one trial per configuration; broader datasets and repeated seeds are needed to assess generalizability.
- The missingness mechanisms are inspired by MAR/MNAR behavior rather than strict formal simulations.
- Distribution matching may be less informative when reference features are not comparable to target features.
- A more diverse, complementary set of imputers may increase the benefit available from feature-level selection.

## References

- Yoon, J., Jordon, J., & van der Schaar, M. (2018). *GAIN: Missing Data Imputation using Generative Adversarial Nets*. ICML. https://proceedings.mlr.press/v80/yoon18a.html
- UCI Machine Learning Repository: https://archive.ics.uci.edu/


