# Aeolus Renewables — Wind Turbine Failure Detection

## What to submit

The course guide specifies **HTML for the full-code submission**, with every rubric
section covered. It does not explicitly authorize a whole-project folder upload.
Use this complete report as the submission file:

`submission/Aeolus_Wind_Turbine_Failure_Detection.html`

It includes all code, saved outputs, tables, and 39 embedded plot images, with a
clickable contents list. It can be read without the dataset or local model files.
The companion `submission/Aeolus_Wind_Turbine_Failure_Detection.ipynb` is the combined
editable source, not a replacement for the required HTML format. Follow any more
specific file-count or upload instructions shown by the course submission portal.

## Sections in the combined report

1. Business problem and objective
2. Exploratory data analysis
3. Data preprocessing
4. Baseline models and comparison
5. Hyperparameter tuning
6. Final model selection
7. Feature importance
8. Final test performance
9. Business insights and recommendations

The submission assembles the existing saved executions. Packaging refreshed EDA
and preprocessing outputs but did not retrain, retune, or rescore the final model.
Code dependencies on separate working notebooks and archived GB model files were
removed from the combined source. Historical baseline comparisons are explicitly
identified; six-decimal snapshots are embedded as fallbacks, while live metrics
are preferred in a fresh full run.

## Working notebooks

- `notebooks/01_eda.ipynb`: problem definition, overview, univariate/bivariate plots,
  and correlations.
- `notebooks/02_preprocessing.ipynb`: explained time features, chronological 80/10/10
  row split, and training-only median imputation.
- `notebooks/03_modeling.ipynb`: five baseline models and their performance tables.
- `notebooks/04_hyperparameter_tuning.ipynb`: ANN tuning, epoch selection, Gradient
  Boosting search, and candidate comparison charts.
- `notebooks/05_final_model_selection.ipynb`: final comparison/selection, feature
  importance, and saved final test metrics and confusion matrix.
- `notebooks/06_final_notes_and_recommendations.ipynb`: final test observations,
  limitations, three business insights, and three actionable recommendations.

These six working notebooks have section navigation and previous/next links. The combined
submission provides the complete grading narrative in one file. Before-cleanup
copies are preserved in `reports/archive/before_submission_cleanup`; the original
all-in-one modeling notebook is also backed up in `reports/archive/before_six_notebook_split`.

## Environment and data

Select `.venv\Scripts\python.exe` as the VS Code interpreter and notebook kernel.
Use `requirements.txt` for supported packages or `requirements-lock.txt` for the
recorded environment. The original CSV is unchanged in the project root.

For a fresh computational run of the combined notebook, retain the original CSV
in the project root and open the notebook from `submission/` or the root. Running
all cells fits models and reproduces the historical evaluation; it is not needed
to read or submit the already populated HTML. The saved final model should remain
frozen after the completed test evaluation.

## Final result and scope

The selected model is ANN epoch 5. Final test accuracy is **90.91%**, recall
**82.35%**, precision **41.13%**, and F1 **0.5486**. The model and test report hashes
were preserved during packaging. Three actionable business insights and three
recommendations connect EDA and test evidence to maintenance prioritization.

The course dictionary confirms healthy=0 and failing=1. Assignment/sensor timing
and independent event IDs remain undocumented. The course row split can share
episodes/timestamps, and test-period data was previously explored in EDA. Results
are retrospective row-level estimates, not demonstrated live-fleet or financial
outcomes.

## Other project files

`models/` contains frozen checkpoints, scaler, ordered inputs, imputation values,
and selection metadata. `reports/` contains result JSON/CSV files and figures.
`data/processed/` and older archived audit/helper files belong to the earlier
workflow; the current course-format notebooks do not use those processed CSVs.
Do not upload `.venv`, raw data, or the whole workspace unless the course portal
specifically requests additional supporting files.
