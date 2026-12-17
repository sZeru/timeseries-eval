import gc
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
import torch
from chronos import Chronos2Pipeline, Chronos3Pipeline
from transformers import set_seed
from sklearn.metrics import mean_squared_error, r2_score


def timeseries_model(data_path="data/raw/stock_data.csv", actions_path="share_actions.csv"):
    data = pd.read_csv(data_path) # Load and sort stock data
    data = data[data["Series"] == "EQ"].copy()
    data["Date"] = pd.to_datetime(data["Date"])
    data = data.sort_values(["Symbol", "Date"])

    stocks = data.groupby("Symbol", sort = False)
    data["target_date"] = stocks["Date"].shift(-1)

    # Select rows with enough historical data
    eligible = pd.Series(True, index = data.index)

    for column in ["Close", "Volume"]:
        returns = np.log(data[column] / stocks[column].shift(1))
        eligible &= returns.notna().groupby(data["Symbol"]).transform(lambda x: x.rolling(14).sum() == 14)

    eligible &= stocks["Volume"].transform(lambda x: x.rolling(14).median()).notna()

    # Keep the original volatility selection for reproducibility
    legacy_volatility = returns.groupby(data["Symbol"], sort = False).rolling(14).std().reset_index(drop = True)
    eligible &= legacy_volatility.reindex(data.index).notna()

    # Determine the 70/15/15 split dates
    dates = pd.Index(data.loc[eligible, "target_date"].unique()).sort_values()
    val_start = dates[int(len(dates) * 0.70)]
    test_start = dates[int(len(dates) * 0.85)]

    # Load stock split and bonus share information
    actions = pd.read_csv(actions_path, parse_dates=["Date"])
    actions = actions.set_index(["Symbol", "Date"])["share_multiplier"]
    data["multiplier"] = actions.reindex(pd.MultiIndex.from_frame(data[["Symbol", "Date"]]),fill_valuen = 1).to_numpy()

    # Calculate adjusted log returns
    data["return"] = (np.log(data["Close"].where(data["Close"] > 0)).groupby(data["Symbol"]).diff() + np.log(data["multiplier"]))
    stocks = data.groupby("Symbol", sort = False)

    # Calculate next-day targets
    data["target"] = stocks["return"].shift(-1)
    data["actual"] = stocks["Close"].shift(-1) * stocks["multiplier"].shift(-1)

    # Create historical windows of 64 returns
    windows = np.full((len(data), 1, 64), np.nan, dtype = np.float32)
    lora_inputs = []

    for i, stock in stocks:
        returns = stock["return"].to_numpy(dtype = np.float32, copy = True)
        returns[~np.isfinite(returns)] = np.nan
        padded = np.pad(returns, (63, 0), constant_values = np.nan)
        windows[data.index.get_indexer(stock.index), 0] = (sliding_window_view(padded, 64))

        # Prepare LoRA sequences using training data only
        past = returns[(stock["Date"] < val_start).to_numpy()]
        edges = np.flatnonzero(np.diff(np.isfinite(past), prepend = False, appendn = False))

        for start, end in edges.reshape(-1, 2):
            if end - start > 14:
                lora_inputs.append({"target": past[start:end]})

    # Split the dataset chronologically
    valid = eligible & data["target"].notna() & data["target_date"].notna()
    dates = data["target_date"]
    splits = {
        "train": data[valid & (dates < val_start)],
        "validation": data[valid & (dates >= val_start) & (dates < test_start)],
        "test": data[valid & (dates >= test_start)]
    }

    # Use GPU if available
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Define the three forecasting models
    models = [
        ("Chronos-2", Chronos2Pipeline, "amazon/chronos-2", False),
        ("Chronos-2 LoRA", Chronos2Pipeline, "amazon/chronos-2", True),
        ("Chronos-3", Chronos3Pipeline, "amazon/chronos-3-large", False)
    ]

    results = []
    set_seed(42)

    # Run each model
    for name, pipeline, model_id, fine_tune in models: 
        model = pipeline.from_pretrained(model_id, device_map = device)

        # Fine-tune Chronos-2 using LoRA
        if fine_tune:
            set_seed(42)
            model = model.fit(
                inputs = lora_inputs,
                prediction_length = 1,
                finetune_mode = "lora",
                context_length = 64,
                min_past = 14,
                learning_rate = 1e-5,
                num_steps = 200,
                batch_size = 32,
                seed = 42,
                logging_steps = 50
            )

            model.model.eval()

        # Generate predictions for each dataset
        for split, rows in splits.items():
            print(name, split, len(rows), flush = True)
            context = windows[data.index.get_indexer(rows.index)]
            predictions = []

            # Generate predictions in batches
            for i in range(0, len(context), 128):
                quantiles, i = model.predict_quantiles(
                    context[i:i+128],
                    prediction_length=1,
                    quantile_levels=[0.1, 0.5, 0.9],
                    batch_size=128,
                    cross_learning=False
                )

                predictions.extend(
                    torch.stack(quantiles)[:, 0, 0, 1]
                    .detach().cpu().numpy()
                )

            # Convert predicted returns into stock prices
            predicted = np.asarray(predictions)
            price = rows["Close"].to_numpy() * np.exp(predicted)
            actual = rows["actual"].to_numpy()
            target = rows["target"].to_numpy()

            # Calculate evaluation metrics
            results.append({
                "Model": name,
                "Dataset": split,
                "MAE": np.mean(np.abs(target - predicted)),
                "MSE": mean_squared_error(target, predicted),
                "R2": r2_score(target, predicted),
                "SMAPE": 100 * np.mean(
                    2 * np.abs(actual - price) /
                    (np.abs(actual) + np.abs(price))
                )
            })

        # Clear memory before loading the next model
        del model
        gc.collect()
        torch.cuda.empty_cache()

    # Return all model results
    return pd.DataFrame(results)


if __name__ == "__main__":
    print(timeseries_model().round(6).to_string(index=False))