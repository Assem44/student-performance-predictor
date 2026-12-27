from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression


def build_model():
    return make_pipeline(StandardScaler(), LinearRegression())