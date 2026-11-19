# Fraud detection with AutoML in Python

The workshop starts with the [dashboard walkthrough](https://rh-aiservices-bu.github.io/fraud-detection/fraud-detection-workshop/training-with-automl-ui.html). Use the Python notebooks to submit the same managed pipeline with a separate evaluation CSV.

## Before opening the notebooks

Follow the [Python chapter](https://rh-aiservices-bu.github.io/fraud-detection/fraud-detection-workshop/training-with-automl.html) to reuse the workshop project, S3 setup, and pipeline server. For a new AutoML workbench, attach **Pipeline Artifacts**. The standard workbench supplies its namespace, the Pipelines API configuration and ServiceAccount credentials, and the attached Connection's S3 settings. Start at notebook 00 and install its dependencies in the first cell.

| Notebook | What to do |
| --- | --- |
| [00 — Prepare data](00_prepare_data.ipynb) | Review `DATA_FILES` and the destination, then stage training and external evaluation CSVs. |
| [01 — Experiment](01_experiment.ipynb) | Review `EXPERIMENT_OPTIONS`, submit a managed run, and monitor it. |
| [02 — Results](02_results.ipynb) | Verify external evaluation data, compare scores, and inspect the selected predictor and generated notebooks. |
| [03 — Predictor](03_predictor.ipynb) | Deploy the selected predictor and score Sally's sample transactions. |

Change CSV paths and `MERGE_VALIDATION` in notebook 00, and the preset, metric, and number of models in notebook 01. The default data combines `train.csv` and `validate.csv` for training. The pipeline ranks candidates on the separate `test.csv`.

## Configuration when needed

- **Custom S3 Connection.** Attach it to the workbench and set `S3_CONNECTION_NAME` to its Kubernetes Secret name in `automl/.env`. In the dashboard, check the information icon in the project's **Connections** tab. The standard setup already uses `my-storage` and `pipeline-artifacts` as both Secret and bucket names.
- **Pipelines configuration missing.** Check that the pipeline server is ready, then restart the workbench. If the API address is still missing, set `KFP_ENDPOINT` to the pipeline server's API URL. For HTTP 401 or 403, check that the workbench identity can submit and read runs. If using an explicit `RHOAI_TOKEN`, refresh it with the token from your current `oc login` (`oc whoami -t`) and rerun the monitoring cell.
- **Local execution.** Copy [`.env.example`](.env.example) to `automl/.env`, set the project namespace, Pipelines API URL, and S3 connection details, and run `oc login` with access to that project. For the workshop's S4 storage, use the project's external `s4-api` Route as the local S3 endpoint. If your S3 service needs a region other than `us-east-1`, set `AWS_DEFAULT_REGION`. Run the notebooks from the repository root or `automl/`. Use Python 3.11 or later.
- **Separate artifact storage.** Attach **Pipeline Artifacts** when both data and pipeline outputs can use that bucket. Otherwise, for a different S3 service or credentials, set only the necessary `ARTIFACTS_AWS_S3_ENDPOINT`, `ARTIFACTS_AWS_ACCESS_KEY_ID`, `ARTIFACTS_AWS_SECRET_ACCESS_KEY`, or `ARTIFACTS_AWS_DEFAULT_REGION` overrides. Use a Connection for the artifact bucket when deploying from the dashboard. Programmatic deployment requires the Connection recorded during staging to point to the artifact bucket and endpoint.
- **Custom certificates.** Set `REQUESTS_CA_BUNDLE` when the pipeline or inference endpoint needs a private CA. Configure S3 CA trust in the workbench if its object storage also needs a private CA.

File values are read when creating clients. Workbench environment values take precedence. After changing a Connection in the dashboard, restart the workbench to load its settings. Keep `automl/.env` private.

## Resume an experiment or change its inputs

Each notebook reads saved state from `automl/outputs/`. Notebook 01 reuses `run.json` on subsequent executions, including after a monitoring timeout or failed run. Set `START_NEW_RUN = True` for one submission to apply changed inputs or settings, then reset it to `False`. Rerun notebook 00's upload step when the dataset or upload destination changes. To correct only the Connection Secret recorded in the current data manifest, update its `connection` value to the Secret that can read the saved S3 paths and submit a new run.

Notebook 02 verifies the exact evaluation CSV recorded for the run and discovers the artifact bucket and prefix from run metadata. If the server omits the pipeline root, you can correct `artifact_bucket` and `artifact_prefix` in `run.json` using the run's output URIs. Its generated experiment and predictor notebooks have their own dependency instructions. Use the generated predictor when you need local `predict_proba`.

## Serve and verify the predictor

After dashboard deployment, enter the base inference endpoint and deployed resource name in notebook 03. The scoring cell uses the current workbench identity or local OpenShift login. If that identity needs a separate inference credential, set `PREDICT_TOKEN` in the private `.env` file. A successful request returns one predicted class label per transaction.

Optional Python deployment needs permission to read the installed runtime template and Connection Secret, and to read and create serving resources, ServiceAccounts, Roles, and RoleBindings. Review the generated manifests before creating resources. Rerunning creation can reuse matching resources and complete a partial deployment. If the runtime template is missing, check its installed name and namespace and set `RUNTIME_TEMPLATE_NAME` and `RUNTIME_TEMPLATE_NAMESPACE` as needed.

For failed inference, check authentication and model access (HTTP 401/403), the endpoint and deployed resource name (HTTP 404), or the response and the `kserve-container` logs (HTTP 500). A FastAI error mentioning `cannot access local variable 'res'` can mask an import error while loading the predictor. Check the runtime traceback for a missing training dependency such as Ray. The serving image needs a compatible dependency or predictor export.

Notebook 03 saves the observed workflow and scoring results in `outputs/ticket-comment.md`. When finished, stop or delete your deployment, cancel unused runs, and remove your own uploaded data and artifacts. If you deployed from Python, also clean up the model's runtime and its storage ServiceAccount, Role, and RoleBinding.

## Run offline checks

Run the offline suite from the repository root after installing `automl/requirements.txt`.

```sh
python -m unittest discover -s automl/tests -v
```
