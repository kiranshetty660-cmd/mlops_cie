import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.datasets import load_diabetes
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor

from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
mlflow.set_tracking_uri("sqlite:///mlflow.db")

mlflow.set_experiment("Multiple_Regression_Experiment")
data = load_diabetes()

X = pd.DataFrame(
    data.data,
    columns=data.feature_names
)

y = data.target

print(X.head())

print("Dataset shape:", X.shape)
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
models = {
    "Linear_Regression": LinearRegression(),

    "Decision_Tree": DecisionTreeRegressor(
        random_state=42
    ),

    "Random_Forest": RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )
}
results = []

for name, model in models.items():

    with mlflow.start_run(run_name=name):

        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)

        mae = mean_absolute_error(y_test, y_pred)

        mse = mean_squared_error(y_test, y_pred)

        rmse = np.sqrt(mse)

        r2 = r2_score(y_test, y_pred)

        mlflow.log_param("model_name", name)

        mlflow.log_params(model.get_params())

        mlflow.log_metrics({
            "MAE": mae,
            "MSE": mse,
            "RMSE": rmse,
            "R2": r2
        })

        mlflow.sklearn.log_model(
            model,
            name="model",
            skops_trusted_types=["sklearn.tree._tree.Tree"]
        )

        results.append({
            "Model": name,
            "MAE": mae,
            "MSE": mse,
            "RMSE": rmse,
            "R2": r2,
            "Run_ID": mlflow.active_run().info.run_id
        })

        print(name, "trained successfully!")
        results_df = pd.DataFrame(results)

print("\nMODEL COMPARISON:")

print(
    results_df.sort_values("RMSE").to_string(index=False)
)
best_result = results_df.loc[
    results_df["RMSE"].idxmin()
]

best_model_name = best_result["Model"]

best_run_id = best_result["Run_ID"]

model_uri = f"runs:/{best_run_id}/model"

print("BEST MODEL:", best_model_name)
registered_model = mlflow.register_model(
    model_uri=model_uri,
    name="Best_Regression_Model"
)

print("Model registered successfully!")

print("Model name:", registered_model.name)

print("Model version:", registered_model.version)