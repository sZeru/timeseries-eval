import gc
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
import torch
from chronos import Chronos2Pipeline, Chronos3Pipeline
from transformers import set_seed
from sklearn.metrics import mean_squared_error, r2_score
from pathlib import Path

SEED = 1628870


def timeseries_model(data_path = None, actions_path = None):
    if data_path is None:
        import kagglehub

        dataset_dir = kagglehub.dataset_download("rohanrao/nifty50-stock-market-data")
        data_path = Path(dataset_dir) / "NIFTY50_all.csv"
    data = pd.read_csv(data_path) #load and sort the data
    data = data[data["Series"] == "EQ"].copy()
    data["Date"] = pd.to_datetime(data["Date"])
    data = data.sort_values(["Symbol", "Date"])

    stocks = data.groupby("Symbol", sort = False)
    data["target_date"] = stocks["Date"].shift(-1)
    eligible = pd.Series(True, index = data.index) #check if data is eligible to use

    for column in ["Close", "Volume"]: #check for valid price and volume returns
        previous = stocks[column].shift(1)
        returns = np.log(data[column] / previous)
        valid_returns = returns.notna().groupby(data["Symbol"])

        eligible &= valid_returns.transform(
            lambda x: x.rolling(14).sum() == 14
        )

    median_volume = stocks["Volume"].transform(lambda x: x.rolling(14).median())
    eligible &= median_volume.notna()

    legacy_volatility = returns.groupby(data["Symbol"], sort = False)
    legacy_volatility = legacy_volatility.rolling(14).std()
    legacy_volatility = legacy_volatility.reset_index(drop = True)

    eligible &= legacy_volatility.reindex(data.index).notna()

    
    dates = data.loc[eligible, "target_date"].unique() #choose split for train, validation and test
    dates = pd.Index(dates).sort_values()

    val_start = dates[int(len(dates) * 0.70)]
    test_start = dates[int(len(dates) * 0.85)]

    data["multiplier"] = 1.0

    if actions_path is not None:
        actions = pd.read_csv(actions_path, parse_dates=["Date"])
        actions = actions.set_index(["Symbol", "Date"])["share_multiplier"]

        stock_dates = pd.MultiIndex.from_frame(data[["Symbol", "Date"]])
        data["multiplier"] = actions.reindex(
            stock_dates, fill_value=1
        ).to_numpy(dtype=float)


    log_prices = np.log(data["Close"].where(data["Close"] > 0)) #calculate log returns
    price_returns = log_prices.groupby(data["Symbol"]).diff()
    data["return"] = price_returns + np.log(data["multiplier"])

    stocks = data.groupby("Symbol", sort = False)

    data["target"] = stocks["return"].shift(-1) #next day targets
    next_price = stocks["Close"].shift(-1)
    next_multiplier = stocks["multiplier"].shift(-1)

    data["actual"] = next_price * next_multiplier

    windows = np.full((len(data), 1, 64), np.nan, dtype = np.float32)
    lora_inputs = []

    for i, stock in stocks:
        returns = stock["return"].to_numpy(dtype = np.float32, copy = True)
        returns[~np.isfinite(returns)] = np.nan

        padded = np.pad(returns, (63, 0), constant_values = np.nan)
        stock_windows = sliding_window_view(padded, 64)
        positions = data.index.get_indexer(stock.index)
        windows[positions, 0] = stock_windows
        
        past = returns[(stock["Date"] < val_start).to_numpy()] #prepare lora for training only
        valid_past = np.isfinite(past)
        edges = np.flatnonzero(np.diff(valid_past, prepend = False, append = False))

        for start, end in edges.reshape(-1, 2):
            if end - start > 14:
                lora_inputs.append({"target": past[start:end]})

    valid = eligible & data["target"].notna() & data["target_date"].notna() #set up in chronological order
    dates = data["target_date"]

    train = data[valid & (dates < val_start)]
    validation = data[valid & (dates >= val_start) & (dates < test_start)]
    test = data[valid & (dates >= test_start)]

    splits = {
        "train": train,
        "validation": validation,
        "test": test
    }

    device = "cuda" if torch.cuda.is_available() else "cpu" #GPU acceleration if available

    models = [
        ("Chronos-2", Chronos2Pipeline, "amazon/chronos-2", False),
        ("Chronos-2 LoRA", Chronos2Pipeline, "amazon/chronos-2", True),
        ("Chronos-3", Chronos3Pipeline, "amazon/chronos-3-small", False)
    ]

    results = []
    set_seed(SEED)

    for name, pipeline, model_id, fine_tune in models: #run models
        model = pipeline.from_pretrained(model_id, device_map = device)

        if fine_tune: #lora fine tune
            set_seed(SEED)

            model = model.fit(
                inputs = lora_inputs,
                prediction_length = 1,
                finetune_mode = "lora",
                context_length = 64,
                min_past = 14,
                learning_rate = 1e-5,
                num_steps = 200,
                batch_size = 32,
                seed = SEED,
                logging_steps = 50
            )

            model.model.eval()

        for split, rows in splits.items(): #make predictions for each split
            print(name, split, len(rows), flush = True)

            positions = data.index.get_indexer(rows.index)
            context = windows[positions]
            predictions = []

            for i in range(0, len(context), 128):
                batch = context[i:i+128]

                quantiles, i = model.predict_quantiles(
                    batch,
                    prediction_length = 1,
                    quantile_levels = [0.1, 0.5, 0.9],
                    batch_size = 128,
                    cross_learning = False
                )

                median = torch.stack(quantiles)[:, 0, 0, 1]
                predictions.extend(median.detach().cpu().numpy())
           
            predicted = np.asarray(predictions) #use predicted returns for stock prices
            price = rows["Close"].to_numpy() * np.exp(predicted)
            actual = rows["actual"].to_numpy()
            target = rows["target"].to_numpy()

            mae = np.mean(np.abs(target - predicted)) #get evaluation metrics
            mse = mean_squared_error(target, predicted)
            r2 = r2_score(target, predicted)

            error = 2 * np.abs(actual - price)
            denominator = np.abs(actual) + np.abs(price)
            smape = 100 * np.mean(error / denominator)

            results.append({
                "Model": name,
                "Dataset": split,
                "MAE": mae,
                "MSE": mse,
                "R2": r2,
                "SMAPE": smape
            })

        del model #clear memory
        gc.collect()
        torch.cuda.empty_cache()

    return pd.DataFrame(results)


if __name__ == "__main__":
    print(timeseries_model().round(6).to_string(index = False))



