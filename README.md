# Student Performance Predictor

Regression project that predicts a student's Performance Index from study habits and previous scores, with a Tkinter desktop app and a Streamlit web app.

**[Try it live](https://student-performance-predictor-spd.streamlit.app)**

![App screenshot](screenshots/screenshot.png)

## Dataset

`data/Student_Performance.csv`: 10,000 rows, 5 features, 1 target. 127 duplicate rows are dropped, leaving 9,873.

Source: [Student Performance (Multiple Linear Regression), Kaggle](https://www.kaggle.com/datasets/nikhil7280/student-performance-multiple-linear-regression). The dataset is synthetic.

Features: Hours Studied, Previous Scores, Extracurricular Activities, Sleep Hours, Sample Question Papers Practiced.

## Method

- 80/20 train/test split (`random_state=42`)
- 5-fold cross-validation on the training set
- Scaling inside scikit-learn pipelines, so it is fitted on training data only

## Results

| Model | CV R² | Test R² | MAE | RMSE |
|---|---|---|---|---|
| Predict the mean (baseline) | - | -0.001 | 16.25 | 19.30 |
| Linear Regression | 0.9887 | 0.9884 | 1.647 | 2.075 |
| Polynomial (deg 2) | 0.9887 | 0.9884 | 1.647 | 2.075 |
| RidgeCV (poly 2) | 0.9887 | 0.9884 | 1.647 | 2.075 |
| LassoCV (poly 2) | 0.9887 | 0.9884 | 1.646 | 2.075 |
| KNN (K=15) | 0.9761 | 0.9777 | 2.316 | 2.882 |

**Chosen model: Linear Regression.** The more complex models add no meaningful improvement.

## Key findings

- Previous Scores alone reaches a test R² of 0.84.
- Previous Scores plus Hours Studied reaches 0.985.

## Project structure

| File | Purpose |
|---|---|
| `preprocessing.py` | Load, clean and split the data |
| `model.py` | Final model definition |
| `compare.py` | Model comparison |
| `visualization.py` | Plots |
| `simulation.py` | Tkinter app |
| `app.py` | Streamlit web app |

## Run it

Requires Python 3.12+.

```bash
pip install -r requirements.txt
python compare.py         # model comparison table
python visualization.py   # plots
python simulation.py      # desktop app
streamlit run app.py      # web app
```

## Limitations

![Out-of-range warning](screenshots/warning.png)

The app warns when inputs fall outside the training data range.

The very high scores reflect how clean and linear this dataset is. The model should not be used to judge real students.
