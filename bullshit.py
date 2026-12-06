# Computer Prices 2025
# Predict the price of a laptop/desktop from its specs.

import pandas as pd
from sklearn.base import TransformerMixin, BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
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

csv_path = "Data Files/computer_prices_all.csv"
data = pd.read_csv( csv_path )
data.fillna( value=0, inplace=True )

# ID is just a row number, model and cpu_model have thousands of different values
# so they are left out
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

target = "price"
xs = data.drop( columns=[ target ] )
ys = data[ target ]

# split the data into 80% training and 20% testing
train_xs, test_xs, train_ys, test_ys = train_test_split( xs, ys, train_size=0.8, random_state=42 )

# turn the categories into numbers, leave the number columns alone
encoder = ColumnTransformer(
    [ ( 'dummies', OneHotEncoder( handle_unknown="ignore", sparse_output=False ), text_columns ) ],
    remainder="passthrough",
)

steps = [
    ( 'select', SelectColumns( columns ) ),
    ( 'encode', encoder ),
    ( 'scale', MaxAbsScaler() ),
    ( 'predict', HistGradientBoostingRegressor( random_state=42 ) ),
]
pipe = Pipeline( steps )

# optimization: try some random settings (takes a few minutes)
settings = {
    'predict__learning_rate': [ 0.05, 0.1, 0.15 ],
    'predict__max_iter': [ 200, 300, 400 ],
    'predict__max_leaf_nodes': [ 15, 31 ],
    'predict__min_samples_leaf': [ 10, 20, 40 ],
}
search = RandomizedSearchCV( pipe, param_distributions=settings, n_iter=6, cv=3,
                             scoring='neg_root_mean_squared_error', random_state=42, verbose=1 )
search.fit( train_xs, train_ys )
print( search.best_params_ )

# score on the testing data
predicted_ys = search.predict( test_xs )
print( "r2:", r2_score( test_ys, predicted_ys ) )
print( "rmse:", root_mean_squared_error( test_ys, predicted_ys ) )
print( "rmse if we only guessed the mean:", test_ys.std() )

# show it on some real computers from the testing data
sample = test_xs.sample( 8, random_state=1 )
results = pd.DataFrame( {
    "brand": sample[ "brand" ],
    "type": sample[ "device_type" ],
    "ram_gb": sample[ "ram_gb" ],
    "actual": test_ys[ sample.index ],
    "predicted": search.predict( sample ).round( 2 ),
} )
results

# kaggle submission: train on ALL the labeled data with the best settings
pipe.set_params( **search.best_params_ )
pipe.fit( xs, ys )
kaggle_xs = pd.read_csv( "Data Files/computer_prices_test.csv" )
kaggle_xs.fillna( value=0, inplace=True )
submission = pd.DataFrame( { "ID": kaggle_xs[ "ID" ], "price": pipe.predict( kaggle_xs ) } )
submission.to_csv( "submission.csv", index=False )
submission.head()