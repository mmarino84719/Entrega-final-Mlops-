import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import yaml

# Cargar configuración
with open("config.yaml", "r") as f:
    cfg = yaml.safe_load(f)

data_path = cfg["data_path"]
target = cfg["target"]

# Cargar datos
df = pd.read_csv(data_path)
df = df[["Pclass","Sex","Age","SibSp","Parch","Fare","Embarked","Survived"]]
df["Age"].fillna(df["Age"].median(), inplace=True)
df["Embarked"].fillna(df["Embarked"].mode()[0], inplace=True)

# Dividir datos
X = df.drop(target, axis=1)
y = df[target]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=cfg["test_size"], random_state=cfg["random_state"])

# Pipeline de preprocesamiento
numeric_features = ["Age", "SibSp", "Parch", "Fare"]
categorical_features = ["Sex", "Embarked"]

numeric_transformer = Pipeline(steps=[("scaler", StandardScaler())])
categorical_transformer = Pipeline(steps=[("onehot", OneHotEncoder(handle_unknown="ignore"))])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features),
    ])

# Modelo
clf = RandomForestClassifier(**cfg["model"]["params"])

pipe = Pipeline(steps=[("preprocessor", preprocessor), ("model", clf)])

# Tracking con MLflow
mlflow.set_experiment(cfg["mlflow"]["experiment_name"])
with mlflow.start_run():
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)
    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds)
    
    mlflow.log_param("model_type", cfg["model"]["type"])
    mlflow.log_metric("accuracy", acc)
    mlflow.log_metric("f1_score", f1)
    
    mlflow.sklearn.log_model(pipe, "model")
    print(f"✅ Modelo registrado. Accuracy: {acc:.3f} - F1: {f1:.3f}")
