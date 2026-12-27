import pandas as pd
from sklearn.model_selection import train_test_split
from pathlib import Path

def mprint(*obj):
    if __name__ == "__main__":

        print(*obj)

data_path = Path(__file__).resolve().parent / "data" / "Student_Performance.csv" 

df = pd.read_csv(data_path)

mprint("first 5 rows:\n")
mprint(df.head())

mprint("#" *70)

mprint("nul values:\n")
mprint(df.isnull().sum())

mprint("#" *70)

mprint("repeated rows:", df.duplicated().sum())


mprint("#" *70)

mprint("describe data:\n")
mprint(df.describe().T)


df = df.drop_duplicates()
df["Extracurricular Activities"] = df["Extracurricular Activities"].map({"Yes": 1, "No": 0})


x = df.drop("Performance Index", axis=1)
y = df["Performance Index"]


x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)


mprint(f"training data shape: {x_train.shape}")
mprint(f"testing data shape: {x_test.shape}")
