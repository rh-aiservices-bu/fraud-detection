# Maintain the AutoML dashboard screenshots

The [dashboard walkthrough](../../../pages/training-with-automl-ui.adoc) uses these PNGs directly. Capture the step on the installed release, highlight the relevant control with a thin red box, and redact credentials and tokens. To replace an image, keep its filename. When adding or renaming an image, update the AsciiDoc reference and the checklist.

| ID | Filename | Capture |
| --- | --- | --- |
| UI-01 | `00_1_create_project.png` | Show the Create project form or the newly created project, including its display name and namespace where visible. This step precedes Connection and pipeline-server configuration. |
| UI-02 | `00_2_storage_connections.png` | Show the Connections list or non-secret configuration summary, including which bucket each Connection uses. Hide access keys and tokens. |
| UI-02A | `00_3_pipeline_server.png` | Show the project Pipelines tab and highlight Configure pipeline server. The current image shows the entry action; add the configuration form and ready state as follow-up captures below. |
| UI-02B | `00_4_managed_pipeline_definition.png` | Show the installed autogluon-tabular-training-pipeline definition and the installed version shown in its details dialog. This is an inspection step; close the dialog afterward. This does not imply that every managed parameter is exposed by the AutoML wizard. |
| UI-03 | `00_5_training_data_upload.png` | Show the training CSV and its object size in the object-storage console; highlight train.csv. The current image also contains a previous test.csv, which is not selected for this UI route. |
| UI-04 | `01_1_create_automl_experiment.png` | Show the AutoML page, selected project, and action used to create a tabular experiment. Capture the actual button label on this release. |
| UI-05 | `01_2_training_source.png` | Show the selected training Connection/object and fraud target. Include the schema preview if available, with all seven input features. |
| UI-06 | `01_3_search_settings.png` | Show the search settings actually exposed by AutoML, using the labels Run preset, Optimization Metric, and Top models to consider. Record defaults for settings that are not editable; do not invent extra controls. |
| UI-08 | `01_4_experiment_review.png` | Show the native AutoML form with the training input, label, Run preset, Optimization Metric, and Top models to consider. This route uses internal evaluation and has no separate test selection. |
| UI-09 | `01_5_run_progress.png` | Show the submitted run status and task graph. Highlight Run details and the current status. Capture task details/log access where available; do not show tokens or private request headers. |
| UI-10 | `01_6_run_configuration.png` | Show the existing run details and recorded training dataset/configuration. Highlight the run ID and submitted input parameters. This is a read-only check of the submitted run, not another run submission form. |
| UI-11 | `02_1_leaderboard.png` | Show the run ID, candidate names, and the actual ranking metric/score. Highlight the successful run status, model name, and configured metric. Use actual results; do not add a made-up successful score. |
| UI-12 | `02_2_predictor_details.png` | Show the selected model and metrics produced automatically from the training input. Do not imply that a separate evaluation/test dataset was supplied. |
| UI-13 | `02_3_predictor_artifacts.png` | Show the selected model details and the View menu with Save as notebook. Keep the model name and run context visible. Record the complete predictor location from the run artifacts separately if it is not shown in this view. |
| UI-14A | `03_1_create_model_registry.png` | Show the newly created Model Registry and its available status. Hide database passwords and other credentials. |
| UI-14B | `03_2_registry_project_access.png` | Show the registry permissions with the deployment project added. Keep the registry name and project namespace visible; hide credentials. |
| UI-14C | `03_3_register_model.png` | Show the selected model row in the AutoML training results with its three-dot menu and Register model action. If also capturing the registration dialog, show the chosen Model Registry and model/version names. Hide credentials. |
| UI-14 | `03_4_deploy_model.png` | Show AI hub → Models → Registry and the registered model actions menu with Deploy v1 highlighted. The current image shows this navigation action; the deployment form is a separate follow-up capture below. |
| UI-15 | `03_5_model_ready.png` | Show the Ready model, model resource name, and base inference endpoint. Include where access is configured, but never expose a bearer token. |
| UI-16A | `03_6_inference_endpoint.png` | Show the Ready deployment with Internal and external endpoint highlighted. Add the opened endpoint dialog with the external URL copy control as a follow-up capture below. |
| UI-16B | `03_7_model_resource_name.png` | Show the deployed model resource name in the deployment details, sample inference URL, or InferenceService metadata.name view available in your UI. Highlight the exact value used after /v1/models/; hide any credentials. |
| UI-16C | `03_8_inference_token.png` | Show the deployed model access/token controls used to obtain an authorized inference token. Keep the model context visible, but hide the entire token value and any Authorization header. |
| UI-17 | `03_9_prediction_results.png` | Show the terminal output from the curl request: the actual HTTP status and returned predictions for both transactions. Highlight the predictions array and HTTP status while keeping their order visible. Hide tokens and Authorization values; capture a failure honestly if the request failed. |

## Follow-up captures

Add these captures beside the corresponding procedure steps when they are available.

| Interaction | Required capture | Place after |
| --- | --- | --- |
| Create input/artifact Connection | S3-compatible Connection form with endpoint, region, and bucket visible; credentials fully hidden; highlight Create | UI-02 |
| Configure pipeline output storage | Pipeline-server form with artifact Connection and bucket visible; highlight the save/configure action, then capture the ready state | UI-02A |
| Inspect the managed definition | Open definition/version details and highlight the close control | UI-02B |
| Register the selected model | Registration dialog with selected registry, model name, version, and final register action | UI-14C |
| Deploy the registered version | Deployment form showing target project, Predictive model, hardware profile, autogluon-1, artifact location, and Require token authentication; highlight Deploy model | UI-14 |
| Copy the external endpoint | Open endpoint dialog with external URL and copy control highlighted | UI-16A |

Use a descriptive suffix for additional filenames, such as `03_4_deploy_model_form.png`,. Update this checklist when adding a capture.
