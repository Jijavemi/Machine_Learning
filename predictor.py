# Computer Prices 2025 - https://www.kaggle.com/competitions/computer-prices-2025/overview
# Predict the price of a laptop/desktop from its specs.

import pandas as pd
from sklearn.base import TransformerMixin, BaseEstimator, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MaxAbsScaler, OneHotEncoder


class SelectColumns( BaseEstimator, TransformerMixin ):
    def __init__( self, columns ):
        self.columns = columns

    def fit( self, xs, ys, **params ):
        return self

    # selection
    def transform( self, xs ):
        return xs[ self.columns ]


def main():
    csv_path = "Data Files/computer_prices_all.csv"
    data = pd.read_csv(csv_path)

    # skip the row ID and the exact computer and CPU model names
    text_columns = [
        "device_type", "brand", "os", "form_factor", "cpu_brand", "gpu_brand",
        "gpu_model", "storage_type", "display_type", "resolution", "wifi",
    ]
    number_columns = [
        "release_year", "cpu_tier", "cpu_cores", "cpu_threads", "cpu_base_ghz", "cpu_boost_ghz",
        "gpu_tier", "vram_gb", "ram_gb", "storage_gb", "storage_drive_count", "display_size_in",
        "refresh_hz", "battery_wh", "charger_watts", "psu_watts", "bluetooth", "weight_kg",
        "warranty_months",
    ]
    columns = text_columns + number_columns

    data.fillna(value=0, inplace=True)
    target = "price"

    # seed 42 repeats the same 70/30 split so both models can use the same computers
    # remove random_state=42 below for a fresh shuffle each time
    train_data, test_data = train_test_split(data, train_size=0.7, random_state=41)

    train_xs = train_data.drop(columns=[target])
    train_ys = train_data[target]
    test_xs = test_data.drop(columns=[target])
    test_ys = test_data[target]

    # turn the text columns into numbers and keep the numeric columns
    dummies = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    encoder = ColumnTransformer(
        [('dummies', dummies, text_columns)],
        remainder="passthrough",
    )

    steps = [
        ( 'select', SelectColumns( columns ) ),
        ( 'encode', encoder ),
        ( 'scale', MaxAbsScaler() ),
        ( 'predict', HistGradientBoostingRegressor( random_state=42 ) ),
    ]
    pipe = Pipeline( steps )

    # try six combinations using three folds each
    grid = {
        'predict__learning_rate': [0.05, 0.1, 0.15],
        'predict__max_iter': [200, 300, 400],
        'predict__max_leaf_nodes': [15, 31],
        'predict__min_samples_leaf': [10, 20, 40],
    }
    search = RandomizedSearchCV(
        pipe, grid, n_iter=6, cv=3, scoring='neg_root_mean_squared_error',
        random_state=42, verbose=1,
    )
    search.fit(train_xs, train_ys)
    best_params = search.best_params_
    print(best_params)

    # use the same 30 inputs and training rows for linear regression
    linear_model = clone(pipe)
    linear_model.set_params(
        predict=LinearRegression(),
        encode__dummies__drop="first",
        encode__dummies__sparse_output=True,
        encode__sparse_threshold=1.0,
    )
    linear_model.fit(train_xs, train_ys)

    # average the two price guesses for each test computer
    tree_prices = search.predict(test_xs)
    linear_prices = linear_model.predict(test_xs)
    predicted_ys = (tree_prices + linear_prices) / 2
    score = r2_score(test_ys, predicted_ys)
    rmse = root_mean_squared_error(test_ys, predicted_ys)
    price_std = test_ys.std()
    print("Linear regression R²:", r2_score(test_ys, linear_prices))
    print("Boosted trees R²:", r2_score(test_ys, tree_prices))
    print("Combined R²:", score)
    print("Combined RMSE:", rmse)
    print("rmse if we only guessed the mean:", price_std)

    # compare actual and predicted prices for eight test computers
    sample = test_xs.sample(8, random_state=1)
    sample_prices = test_ys.loc[sample.index]
    test_predictions = pd.Series(predicted_ys, index=test_xs.index)
    sample_predictions = test_predictions.loc[sample.index]
    results = pd.DataFrame({
        "brand": sample["brand"],
        "type": sample["device_type"],
        "ram_gb": sample["ram_gb"],
        "actual": sample_prices,
        "predicted": sample_predictions.round(2),
    })

    # train on all the known prices before making the submission
    xs = data.drop(columns=[target])
    ys = data[target]
    pipe.set_params(**best_params)
    pipe.fit(xs, ys)
    linear_model.fit(xs, ys)

    test_path = "Data Files/computer_prices_test.csv"
    kaggle_xs = pd.read_csv(test_path)
    kaggle_xs.fillna(value=0, inplace=True)
    tree_prices = pipe.predict(kaggle_xs)
    linear_prices = linear_model.predict(kaggle_xs)
    kaggle_prices = (tree_prices + linear_prices) / 2
    submission = pd.DataFrame({"ID": kaggle_xs["ID"], "price": kaggle_prices})
    submission.to_csv("submission.csv", index=False)
    return results, submission


if __name__ == "__main__":
    results, submission = main()
    print(results.to_string(index=False))
