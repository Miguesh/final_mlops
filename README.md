# Salary prediction · MLOps course project

A collaborative project by Miguel Angel Sierra Hayer and Santiago Restrepo. It explores how to prepare data science salary records, compare regression models, and expose a trained estimator through a small FastAPI service.

| Stage | Where to look |
| --- | --- |
| Exploratory analysis and preprocessing | [CRISP-DM notebook](CRISP_DM_ds_salaries.ipynb) (Spanish) |
| Model comparison and experiment tracking | [Random forest, XGBoost, and SVR experiments](modelo1.py), with Optuna and MLflow |
| API interface | [FastAPI entry point](main.py), with a sample request in the schema for `POST /predict` |

The target is reported annual salary in USD. The service expects preprocessed feature rows, so raw records need to go through the notebook's preprocessing first. The historical dependency ranges are unpinned and there is no verified clean-install procedure for the serialized model.

## Credits and data provenance

The repository contains contributions from both authors. The source and reuse terms for the included salary data and derived artifacts still need to be confirmed. The repository currently has no project-wide open-source license.
