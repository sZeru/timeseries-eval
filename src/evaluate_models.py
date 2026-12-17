import matplotlib.pyplot as plt
import pandas as pd
from gradient_boost import generate_dataset,generate_gb_metrics,generate_gb_model,generate_zeroret_metrics
from timeseries_model import timeseries_model

data = generate_dataset()
model = generate_gb_model(data)

# timeseries is seperate because it calculates it in file.
model_metrics = {
    "Zero return": generate_zeroret_metrics(data),
    "Gradient boosting": generate_gb_metrics(data, model),
}

rows = []
for name, metrics in model_metrics.items():
    for split, split_metrics in metrics.items():
        row = {"Dataset": split}
        for metric, value in split_metrics.items():
            row[metric.upper()] = value
        row["Model"] = name
        rows.append(row)

results = pd.concat([pd.DataFrame(rows), timeseries_model()], ignore_index=True)    # put them together for chart
models = ["Zero return", "Gradient boosting", "Chronos-2", "Chronos-2 LoRA", "Chronos-3"]
splits = ["train", "validation", "test"]
scores = results.pivot(index="Dataset", columns="Model", values="SMAPE").loc[splits, models]
print(scores.T.round(2))

## Setup matplotlib
# decorating
labels = ["Zero\nreturn", "Gradient\nboosting", "Chronos-2\nzero-shot", "Chronos-2\nLoRA", "Chronos-3\nzero-shot"]
colors = ["slate_gray", "royal_blue", "teal_green", "goldenrod", "purple"]
fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True, layout="constrained")
for ax, split, title in zip(axes, splits, ["Training", "Validation", "Test"]):
    bars = ax.bar(labels, scores.loc[split], color=colors)
    ax.bar_label(bars, fmt="%.2f%%", padding=3)
    ax.set_title(title)

# setting axis
axes[0].set_ylabel("Closing-price sMAPE (%)")
axes[0].set_ylim(0, scores.max().max() * 1.2)
fig.suptitle("Next-session closing-price error · Lower is better")

# saving to file
fig.savefig("closing_price_smape.png")