import pandas as pd
import sklearn
from scipy.sparse import hstack
from sklearn.base import TransformerMixin, BaseEstimator
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MaxAbsScaler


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

    columns = [
        "ID", "device_type", "brand", "model", "release_year", "os", "form_factor", "cpu_brand",
        "cpu_model", "cpu_tier", "cpu_cores", "cpu_threads", "cpu_base_ghz", "cpu_boost_ghz", "gpu_brand",
        "gpu_model", "gpu_tier", "vram_gb", "ram_gb", "storage_type", "storage_gb", "storage_drive_count",
        "display_type", "display_size_in", "resolution", "refresh_hz", "battery_wh", "charger_watts",
        "psu_watts", "wifi", "bluetooth", "weight_kg", "warranty_months", "price",
    ]
    column_select = SelectColumns( columns )
    data = column_select.transform( data )

    data.fillna(value=0, inplace=True)

    target = "price"
    xs = data.drop(columns=[target])

    # turn the categories into numbers
    text_columns = xs.select_dtypes(exclude="number")
    dummies = pd.get_dummies(text_columns, drop_first=True, sparse=True, dtype=int)

    # store only nonzero values so all the model names fit in memory
    numbers = xs.select_dtypes(include="number")
    encoded_xs = hstack([numbers.to_numpy(), dummies.sparse.to_coo()], format="csr")

    # split the data into 70% training and 30% testing
    train_data, test_data = train_test_split(data, train_size=0.7)

    train_xs = train_data.drop(columns=[target])
    train_ys = train_data[[target]]
    test_xs = test_data.drop(columns=[target])
    test_ys = test_data[[target]]

    print(train_xs)
    print(train_ys)
    print(test_xs)
    print(test_ys)

    # turn the categories into numbers
    # use the encoded rows for the same computers printed above
    train_xs = encoded_xs[train_data.index]
    test_xs = encoded_xs[test_data.index]

    steps = [
        ( 'scale', MaxAbsScaler() ),
        ( 'predict', LinearRegression( n_jobs = -1 ) ),
    ]
    pipe = Pipeline( steps )

    pipe.fit( train_xs, train_ys )

    predicted_ys = pipe.predict( test_xs )
    score = r2_score( test_ys, predicted_ys )
    print( score )


if __name__ == "__main__":
    main()
