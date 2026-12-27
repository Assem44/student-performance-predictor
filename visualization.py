from preprocessing import x_test, x_train, y_train, y_test, x
from compare import comparison_df
from model import build_model

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


sns.set_theme(style="whitegrid")

# model for plots
model = build_model()
model.fit(x_train, y_train)
y_predict = model.predict(x_test)

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# model comparison plot
sns.barplot(
    data=comparison_df,
    x="CV R² (Train)",
    y="Model",
    ax=axes[0],
    palette="viridis"
)
axes[0].set_xlim(0.8, 1.0)
axes[0].set_title("Model Comparison (CV R²)")
axes[0].set_xlabel("CV R² Score")
axes[0].set_ylabel("")

for c in axes[0].containers:
    axes[0].bar_label(c, fmt="%.4f")

# actual vs predicted plot
axes[1].scatter(y_test, y_predict, alpha=0.5, color="steelblue")
axes[1].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--", lw=2)
axes[1].set_title("Actual vs Predicted (Linear Regression)")
axes[1].set_xlabel("Actual Performance Index")
axes[1].set_ylabel("Predicted Performance Index")

# feature importance plot
importance = pd.Series(model[-1].coef_, index=x.columns).sort_values()
importance.plot(kind="barh", ax=axes[2], color="seagreen")
axes[2].set_title("Feature Importance (Standardized Weights)")
axes[2].set_xlabel("Coefficient Weight")



plt.tight_layout()
plt.show()
