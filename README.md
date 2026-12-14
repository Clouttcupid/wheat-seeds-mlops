# 🌾 Wheat Seed Variety Classifier: End-to-End MLOps Project

An end-to-end deep learning project that identifies the variety of a wheat kernel (**Kama, Rosa or Canadian**) from 7 physical measurements. It covers the full machine learning lifecycle: data collection, visualization, preparation, a **TensorFlow/Keras** neural network, **MLflow** experiment tracking, evaluation, and **deployment on Streamlit Community Cloud**, where anyone can make predictions on new data.

**Live app:** https://YOUR-APP-NAME.streamlit.app  ← *replace after deploying*

**Author:** Shanae Kassardjian, Durham College, Honours BSc Artificial Intelligence (MLOps Final Project)

---

## Results

| Metric | Score |
|---|---|
| 5-fold cross-validated accuracy (selected model) | **93.3% ± 4.6%** |
| Held-out test accuracy (32 kernels) | 81.2% |
| Validation accuracy | 90.3% |

The test set is only 32 kernels, so one kernel moves accuracy by about 3 points, and this split happens to be a hard one (a logistic regression baseline also scores 78% on it). That is why the selected model is also scored with 5-fold cross-validation, which is the more reliable estimate. Most errors involve **Kama**, which sits between Rosa and Canadian in size and shape (see the EDA plots).

---

## Pipeline

```
Data collection  →  EDA & visualization  →  Data preparation  →  Model building
 (UCI Seeds CSV)     (distributions, PCA,     (stratified split,     (Keras dense NN)
                      correlations)            Normalization layer)
        ↓
Training + MLflow tracking  →  Evaluation  →  Model selection  →  Deployment
 (6 experiments: params,        (test set +    (best validation     (Streamlit app on
  per-epoch metrics, plots,      5-fold CV,     accuracy, tagged      Streamlit Cloud,
  model artifacts)               confusion      in MLflow)            single + CSV
                                 matrix)                              predictions)
```

### Model

`7 raw measurements → Normalization → Dense(64, ReLU) → Dropout(0.3) → Dense(32, ReLU) → Dropout(0.3) → Dense(3, softmax)`

* The **Normalization layer is part of the saved model**. It learns each feature's mean and standard deviation from the training data, so the deployed app sends raw measurements and there is no separate scaler that could get out of sync.
* Adam optimizer, sparse categorical cross-entropy, early stopping on validation loss (patience 25, best weights restored).
* Fixed random seeds, so every run is reproducible.

### Experiments tracked in MLflow

| Run | Hidden layers | Dropout | Learning rate |
|---|---|---|---|
| mlp_16_do0.0_lr0.001 | 16 | 0.0 | 0.001 |
| mlp_32-16_do0.0_lr0.001 | 32, 16 | 0.0 | 0.001 |
| mlp_32-16_do0.2_lr0.001 | 32, 16 | 0.2 | 0.001 |
| **mlp_64-32_do0.3_lr0.001** ✅ | 64, 32 | 0.3 | 0.001 |
| mlp_32-16_do0.2_lr0.01 | 32, 16 | 0.2 | 0.01 |
| mlp_64-32-16_do0.2_lr0.0005 | 64, 32, 16 | 0.2 | 0.0005 |

Each run logs its parameters, per-epoch train/validation loss and accuracy, final validation and test metrics, a learning-curve plot, a confusion matrix, and the trained `.keras` model. The winner is picked on **validation** accuracy (the test set is never used for choosing), tagged `selected_for_deployment=true`, and given 5-fold cross-validation metrics.

---

## Repository structure

```
wheat-seeds-mlops/
├── app.py                         # Streamlit web app (deployed)
├── requirements.txt               # all dependencies
├── data/
│   └── wheat_seeds.csv            # UCI Seeds dataset (210 rows, 7 features + label)
├── notebooks/
│   └── wheat_seeds_end_to_end.ipynb   # full walkthrough: EDA → training → MLflow → evaluation → inference
├── src/
│   ├── pipeline.py                # shared code: load, split, build, train, cross-validate, save
│   └── train.py                   # runs all experiments with MLflow and saves the best model
├── model/
│   ├── wheat_seeds_model.keras    # deployed model
│   └── model_info.json            # features, class names, chosen params, metrics
└── reports/
    ├── experiment_results.csv     # summary of all MLflow runs
    └── figures/                   # EDA, learning curves, confusion matrix, experiment comparison
```

---

## Run it yourself

Requires Python 3.10 to 3.13 (3.12 recommended).

```bash
git clone https://github.com/Clouttcupid/wheat-seeds-mlops.git
cd wheat-seeds-mlops
python -m venv .venv
# Windows: .venv\Scripts\activate     macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

**1. Train and track experiments (about 1 to 2 minutes on a laptop CPU)**

```bash
python src/train.py
```

**2. Open the MLflow dashboard**

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Then go to http://127.0.0.1:5000 and open the `wheat-seeds-classifier` experiment. To compare runs, tick them and click **Compare**.

**3. Run the web app locally**

```bash
streamlit run app.py
```

**4. Or walk through everything in the notebook:** `notebooks/wheat_seeds_end_to_end.ipynb`

---

## Deployment (Streamlit Community Cloud)

1. Push this repository to GitHub (public).
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Click **Create app** → **Deploy a public app from GitHub**.
4. Repository: `Clouttcupid/wheat-seeds-mlops`, branch: `main`, main file path: `app.py`.
5. Open **Advanced settings** and choose **Python 3.12**.
6. Click **Deploy**. The first build takes a few minutes because TensorFlow is large. Every later push to `main` redeploys automatically.

## Using the app

* **Predict one kernel:** move the sliders, or pick a typical Kama, Rosa or Canadian kernel as a starting point. You get the predicted variety, a probability for each class, and a map showing where your kernel sits among the 210 training kernels. A warning appears if a value is outside the range seen in training.
* **Predict from CSV:** download the example CSV, edit or replace the rows, upload it, and download the predictions.
* **About the model:** architecture, the MLflow run that was deployed, and the project's visualizations.

---

## Dataset

Charytanowicz, M., Niewczas, J., Kulczycki, P., Kowalski, P., & Lukasik, S. (2010). *Seeds* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5H30K. This is the same data as the Kaggle [Wheat-Seeds dataset](https://www.kaggle.com/datasets/jmcaro/wheat-seedsuci).

210 kernels (70 each of Kama, Rosa and Canadian), measured with soft X-ray imaging: area, perimeter, compactness, kernel length, kernel width, asymmetry coefficient and groove length.
