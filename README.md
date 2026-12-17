# timeseries-eval
Evaluation of timeseries models on the NiftyFifty stock market kaggle dataset. Specifically aims to compare timeseries foundation models (Chronos) against other common methodologies.

The evaluation includes a zero-return baseline, gradient boosting, chronos-2, chronos-2 LoRA, and chronos 3.

## How to Run
Run the following command:
python src/start.py

And the program will automatically download the nifty 50 stock market dataset and run the pipeline. Upon completion, it will printout some metrics and save a matplotlib file in the src directory called:
closing_price_smape.png

Then the program will exit.


## Other notes
SMAPE implementation taken directly from geeksforgeeks.com:
https://www.geeksforgeeks.org/python/how-to-calculate-smape-in-python/