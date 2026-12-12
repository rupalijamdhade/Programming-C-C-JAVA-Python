# PUCSD - Reliance Stock Forecasting using LSTM

**Project:** AI-Based Financial Time Series Forecasting
**Stock:** Reliance (sample data)
**Algorithm:** LSTM (Long Short-Term Memory)
**Author:** Rupali Sharad Jamdhade

---

## Overview

This project predicts the next-day closing price of the Reliance stock from the previous 10 days of closing prices, using a two-layer LSTM neural network built with TensorFlow/Keras. The script is written in a step-by-step, teaching-friendly style: every stage prints its intermediate values and manual calculations so the working of the model can be followed.

## What the script does

1. Loads the dataset and prints its shape and data types
2. Converts and sorts the `Date` column
3. Extracts the `Close` price
4. Min-Max scaling, with a manual calculation shown next to `MinMaxScaler`
5. Creates sliding-window sequences (10 days in, 1 day out)
6. Reshapes data to the 3D format LSTM needs: `[samples, time steps, features]`
7. Explains the LSTM gate formulas and runs a small manual gate calculation
8. Splits data 80% train / 20% test (in time order, no shuffling)
9. Builds and trains the model
10. Predicts on the test set and inverse-scales to rupee values
11. Calculates MAE, MSE and RMSE (with manual examples)
12. Plots Actual vs Predicted and Training vs Validation loss
13. Predicts the next-day close price
14. Saves the model and the prediction CSV

## Model architecture

| Layer | Details |
|-------|---------|
| LSTM | 50 units, `return_sequences=True`, input shape (10, 1) |
| Dropout | 0.2 |
| LSTM | 50 units, `return_sequences=False` |
| Dropout | 0.2 |
| Dense | 25 units, ReLU |
| Dense | 1 unit (next-day scaled close price) |

- Optimizer: Adam
- Loss: Mean Squared Error
- Training: up to 60 epochs, batch size 16, 20% validation split, `EarlyStopping` (patience 10, restores best weights)

## LSTM gate formulas

```
Forget Gate       f_t  = sigmoid(W_f * [h_(t-1), x_t] + b_f)
Input Gate        i_t  = sigmoid(W_i * [h_(t-1), x_t] + b_i)
Candidate Memory  C~t  = tanh(W_c * [h_(t-1), x_t] + b_c)
Cell State        C_t  = f_t * C_(t-1) + i_t * C~t
Output Gate       o_t  = sigmoid(W_o * [h_(t-1), x_t] + b_o)
Hidden State      h_t  = o_t * tanh(C_t)
```

## Requirements

- Python 3.9+
- numpy
- pandas
- matplotlib
- scikit-learn
- tensorflow

Install everything with:

```bash
pip install numpy pandas matplotlib scikit-learn tensorflow
```

## Dataset

Place a CSV file named **`pucsd_reliance_stock_sample.csv`** in the same folder as the script. It must contain at least these columns:

| Column | Description |
|--------|-------------|
| `Date` | Trading date (any format `pandas.to_datetime` can parse) |
| `Close` | Closing price |

Other columns (Open, High, Low, Volume) are allowed but are not used.

## How to run

```bash
python Reliance_LSTM_Time_Series.py
```

## Output files

| File | Description |
|------|-------------|
| `pucsd_actual_vs_predicted_detailed.png` | Actual vs predicted close price on the test data |
| `pucsd_training_loss_detailed.png` | Training and validation loss per epoch |
| `pucsd_reliance_lstm_detailed_model.h5` | Saved trained Keras model |
| `pucsd_reliance_prediction_output.csv` | Actual price, predicted price and difference for each test record |

## Evaluation metrics

- **MAE** - mean of absolute differences between actual and predicted prices
- **MSE** - mean of squared differences
- **RMSE** - square root of MSE, in the same unit (rupees) as the price

## Notes

- Only the `Close` price is used, to keep the project beginner friendly. Open, High, Low, Volume and technical indicators can be added as extra features.
- The Min-Max scaler is fitted on the full dataset before the train/test split, which is fine for a demo but leaks a little test information into training. For real forecasting, fit the scaler on the training portion only.
- This is an educational project. Predictions are not financial advice.

## Author

Rupali Sharad Jamdhade
