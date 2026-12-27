from preprocessing import x_train, x_test, y_train, y_test
from model import build_model

import numpy as np
import pandas as pd

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression, RidgeCV, LassoCV
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import cross_val_score, GridSearchCV, KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score



cv = KFold(n_splits=5, shuffle=True, random_state=42)


# find best K
knn_pipe = make_pipeline(StandardScaler(), KNeighborsRegressor())
knn_grid = GridSearchCV(
    knn_pipe,
    param_grid={"kneighborsregressor__n_neighbors": [3, 5, 7, 11, 15, 21]},
    cv=cv,
    scoring="r2"
)
knn_grid.fit(x_train, y_train)
best_k = knn_grid.best_params_["kneighborsregressor__n_neighbors"]

models = {
    "Linear Regression": build_model(),
    "Polynomial (deg=2)": make_pipeline(PolynomialFeatures(degree=2), StandardScaler(), LinearRegression()),
    "RidgeCV (Poly deg=2)": make_pipeline(PolynomialFeatures(degree=2), StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 20), cv=cv)),
    "LassoCV (Poly deg=2)": make_pipeline(PolynomialFeatures(degree=2), StandardScaler(), LassoCV(alphas=np.logspace(-4, 0, 20), cv=cv, max_iter=10000)),
    f"KNN Regressor (K={best_k})": knn_grid.best_estimator_
}

results = []

for name, model in models.items():
    # متوسط R2 بالتحقق المتقاطع على بيانات التدريب
    cv_r2 = cross_val_score(model, x_train, y_train, cv=cv, scoring="r2").mean()

    # التدريب على بيانات التدريب والتوقع على بيانات الاختبار
    model.fit(x_train, y_train)
    y_predict = model.predict(x_test)

    mae = mean_absolute_error(y_test, y_predict)
    rmse = np.sqrt(mean_squared_error(y_test, y_predict))
    test_r2 = r2_score(y_test, y_predict)

    results.append({
        "Model": name,
        "CV R² (Train)": round(cv_r2, 4),
        "Test R²": round(test_r2, 4),
        "MAE": round(mae, 4),
        "RMSE": round(rmse, 4)
    })

comparison_df = pd.DataFrame(results).sort_values(by="CV R² (Train)", ascending=False)

if __name__ == "__main__":
    print("\nModel Performance Comparison Table:")
    print(comparison_df.to_string(index=False))