import pandas as pd
import numpy as np
import kagglehub
import xgboost as xgb
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_percentage_error

## Config
WINDOW_SIZE = 14

# determine train/test/validation split. Get dates
TRAIN_PERC: float = 0.70
VALIDATION_PERC: float = 0.15
TEST_PERC: float = 0.15



## Pulled sMAPE implementation from geeksforgeeks.

# Define the function to return the SMAPE value
def __symmetric_mean_absolute_percentage_error(actual, predicted) -> float:

    # Convert actual and predicted to numpy
    # array data type if not already
    if not all([isinstance(actual, np.ndarray), 
                isinstance(predicted, np.ndarray)]):
        actual, predicted = np.array(actual),
        np.array(predicted)

    return round(
        np.mean(
            np.abs(predicted - actual) / 
            ((np.abs(predicted) + np.abs(actual))/2)
        )*100, 2
    )

# Define the function to return the SMAPE value
def symmetric_mean_absolute_percentage_error(actual, predicted) -> float:
    actual = np.asarray(actual, dtype=np.float64)
    predicted = np.asarray(predicted, dtype=np.float64)

    denom = (np.abs(actual) + np.abs(predicted)) / 2.0

    # mask invalid denominators
    valid = denom > 0

    if not np.any(valid):
        return np.nan  # or raise

    smae = np.abs(predicted[valid] - actual[valid]) / denom[valid]

    return round(np.mean(smae) * 100, 2)


def smape_from_log_returns(y_true_logret,y_pred_logret,last_price) -> float:
    y_true_logret = np.asarray(y_true_logret)
    y_pred_logret = np.asarray(y_pred_logret)
    last_price = np.asarray(last_price)

    # reconstruct prices
    actual_price = last_price * np.exp(y_true_logret)
    predicted_price = last_price * np.exp(y_pred_logret)

    return symmetric_mean_absolute_percentage_error(
        actual_price,
        predicted_price
    )

def generate_dataset(window_size=WINDOW_SIZE, train_perc=TRAIN_PERC, test_perc=TEST_PERC, validation_perc=VALIDATION_PERC) -> list[tuple[2]]:
    # Download latest version
    path = kagglehub.dataset_download("rohanrao/nifty50-stock-market-data")
    file = path + "\\NIFTY50_all.csv"

    # import to pandas
    df = pd.read_csv(file)
    #missing = df.isna().sum() # for debugging nan count

    data = df.loc[df["Series"].eq("EQ")].copy()  # make duplicate dataset
    data["Date"] = pd.to_datetime(data["Date"])  # convert to Date field to date
    data = data.sort_values(["Symbol", "Date"])  # sort

    # select columns to use as lag features for sliding window
    lag_features = ["Close", "Volume"]

    # create symbol sorted sublists
    by_symbol = data.groupby("Symbol", sort=False)
    feature_columns = []

    # Close-to-close log return for each feature
    for feature in lag_features:
        previous_value = by_symbol[feature].shift(1)
        value_log_return = np.log(data[feature] / previous_value)
        returns_by_symbol = value_log_return.groupby(data["Symbol"], sort=False)
        
        for lag in range(window_size):
            name = f"{feature}_log_return_lag{lag}"
            data[name] = returns_by_symbol.shift(lag)
            feature_columns.append(name)

    # define labels
    median_volume = f"median_log_volume_{window_size}"
    volatility = f"return_volatility_{window_size}"

    # Rolling median of volume
    rolling_volume = by_symbol["Volume"].rolling(window_size).median()
    data[median_volume] = np.log(rolling_volume.reset_index(level=0, drop=True))

    # Rolling volatility of returns
    rolling_returns = returns_by_symbol.rolling(window_size).std(ddof=1)
    data[volatility] = rolling_returns.reset_index(level=[0, 1], drop=True)

    # add to new features
    feature_columns.extend([median_volume, volatility])

    # pull prediction target. ie: close next day. Corrects for same-symbol edge case.
    data["target"] = np.log(by_symbol["Close"].shift(-1) / data["Close"])
    data["target_date"] = by_symbol["Date"].shift(-1) # this is for internal utility, not a target or feature.

    # drop incomplete windows
    samples = data.dropna(subset=[*feature_columns, "target"]) # drop items without a target

    # drop all items with incomplete lag windows. Assumes if lag(window_size-1) exists, all lag features exist for the example.
    for feature in lag_features:
        samples = data.dropna(subset=[*feature_columns, f"{feature}_log_return_lag{window_size-1}"])

    # Sanity check that check percentages sum to 1.
    if (train_perc + test_perc + validation_perc) != 1:
        raise ValueError("Data allocation must sum to 1.")

    # setup categories
    dates = pd.Index(samples["target_date"].unique()).sort_values() # probably just grabbing all from first entry.
    validation_start = dates[int(train_perc * len(dates))]  # allocates validation set 
    test_start = dates[int((train_perc+validation_perc) * len(dates))]  # allocates test set

    # correct any edge cases and ensures no data leakage.
    target_date = samples["target_date"]
    train = samples.loc[target_date < validation_start]
    validation = samples.loc[
        (target_date >= validation_start) & (target_date < test_start)
    ]
    test = samples.loc[target_date >= test_start]

    # assign features (or the lack thereof)
    X_dropped_features = ["Date", "Last", "Symbol", "target_date", "Series", "target", "Turnover", "Trades", "Volume", "Prev Close", "Deliverable Volume"]
    y_feature = "target"

    # create content in test splits
    X_train = train.drop(X_dropped_features, axis=1)
    y_train = train[y_feature]

    X_test = test.drop(X_dropped_features, axis=1)
    y_test = test[y_feature]

    X_validation = validation.drop(X_dropped_features, axis=1)
    y_validation = validation[y_feature]
    return [(X_train, y_train), (X_test,y_test), (X_validation, y_validation)]

# generate the gradient boosting model
def generate_gb_model(data: list[tuple]) -> xgb.XGBRegressor:
    # unpack data
    X_train = data[0][0]
    y_train = data[0][1]
    X_test = data[1][0]
    y_test = data[1][1]
    X_validation = data[2][0]
    y_validation = data[2][1]
    
    """ Returns the gradient boosting model """
    ## Setup and train model
    model = xgb.XGBRegressor(
        objective="reg:squarederror",
        max_depth=2,
        learning_rate=0.02,
        n_estimators=200,
        min_child_weight=8,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=5,
        reg_lambda=5
    )
    model.fit(X_train, y_train)
    return model

## TODO: clean this
# get metrics on gradient boosting model
def generate_gb_metrics(data, model: xgb.XGBRegressor):
    # unpack data
    X_train = data[0][0]
    y_train = data[0][1]
    X_test = data[1][0]
    y_test = data[1][1]
    X_validation = data[2][0]
    y_validation = data[2][1]

    y_pred = model.predict(X_train)
    train_mse = mean_squared_error(y_train, y_pred)
    train_r2 = r2_score(y_train, y_pred)
    train_smape = smape_from_log_returns(y_train, y_pred, X_train["Close"])
    #print("train MSE:", train_mse)
    #print("train R²:", train_r2)
    #print("train SMAPE:", train_smape,"%")
    #print("=======")

    # calculate test set performance
    y_pred = model.predict(X_test)
    test_mse = mean_squared_error(y_test, y_pred)
    test_r2 = r2_score(y_test, y_pred)
    test_smape = smape_from_log_returns(y_test, y_pred, X_test["Close"])
    #print("test MSE:", test_mse)
    #print("test R²:", test_r2)
    #print("test SMAPE:", test_smape,"%")
    #print("=======")

    # calculate validation set performance
    y_pred = model.predict(X_validation)
    val_mse = mean_squared_error(y_validation, y_pred)
    val_r2 = r2_score(y_validation, y_pred)
    val_smape = smape_from_log_returns(y_validation, y_pred, X_validation["Close"])
    #print("validation MSE:", val_mse)
    #print("validation R²:", val_r2)
    #print("validation SMAPE:", val_smape,"%")
    #print("=======")
    return test_smape

## TODO: clean this
# get metrics on zero return model. Only needs data, the model isn't trained.
def generate_zeroret_metrics(data):
    # unpack data
    X_train = data[0][0]
    y_train = data[0][1]
    X_test = data[1][0]
    y_test = data[1][1]
    X_validation = data[2][0]
    y_validation = data[2][1]

    # test set
    test_zero_return = np.zeros(len(y_test))
    test_mse = mean_squared_error(y_test, test_zero_return)
    test_r2 = r2_score(y_test, test_zero_return)
    test_smape = smape_from_log_returns(y_test, test_zero_return, X_test["Close"])
    #print("zero-return test MSE:", test_mse)
    #print("zero-return test R²:", test_r2)
    #print("zero-return test SMAPE:", test_smape,"%")
    #print("=======")

    # validation set
    val_zero_return = np.zeros(len(y_validation))
    val_mse = mean_squared_error(y_validation, val_zero_return)
    val_r2 = r2_score(y_validation, val_zero_return)
    val_smape = smape_from_log_returns(y_validation, val_zero_return, X_validation["Close"])
    #print("zero-return validation MSE:", val_mse)
    #print("zero-return validation R²:", val_r2)
    #print("zero-return validation SMAPE:", val_smape,"%")
    return test_smape
    