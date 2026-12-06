# AI-powered Energy Management System

Predicting household power consumption and detecting unusual usage with machine learning.

This project analyses nearly four years of minute-level electricity readings from a real household. It predicts daily power use with a Random Forest regressor and flags abnormal days with Isolation Forest, an unsupervised anomaly detector.

![Anomaly detection on daily power consumption](images/anomaly_detection.png)

## Highlights

- Processed **2,075,259 minute-level readings** (Dec 2006 – Nov 2010) into a clean daily time series
- Trained a **Random Forest Regressor** to predict daily global active power
- Detected abnormal consumption days with **Isolation Forest**
- Explored relationships between voltage, current and sub-metered appliances with correlation and pair plots

## Dataset

[Individual Household Electric Power Consumption](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption), UCI Machine Learning Repository.

| Column | Meaning |
|---|---|
| `Global_active_power` | Household active power, in kilowatts (prediction target) |
| `Global_reactive_power` | Household reactive power, in kilowatts |
| `Voltage` | Average voltage, in volts |
| `Global_intensity` | Average current, in amperes |
| `Sub_metering_1` | Kitchen (dishwasher, oven, microwave), in watt-hours |
| `Sub_metering_2` | Laundry room (washing machine, dryer, fridge, light), in watt-hours |
| `Sub_metering_3` | Electric water heater and air conditioner, in watt-hours |

The raw file is about 127 MB, which is too large for GitHub, so it isn't included in this repo. See [Run it yourself](#run-it-yourself) for how to download it.

## How it works

1. **Load and parse.** Read the semicolon-separated file, treat `?` as missing, and combine `Date` and `Time` into a datetime index.
2. **Resample.** Average the minute-level readings into daily values.
3. **Clean.** Forward-fill missing days and remove outlier days with a z-score above 3.
4. **Explore.** Plot a correlation heatmap and pair plots of all variables.
5. **Predict.** Train a `RandomForestRegressor` (100 trees) on an 80/20 train-test split to predict `Global_active_power` from the other measurements.
6. **Detect anomalies.** Fit an `IsolationForest` (1% contamination) on daily active power and highlight the flagged days.

## Results

| Metric | Value |
|---|---|
| Mean squared error | 0.000163 |
| R² score | 0.9988 |

![Actual vs predicted power consumption](images/actual_vs_predicted.png)

![Correlation matrix](images/correlation_heatmap.png)

Isolation Forest flags sharp winter peaks in early 2007, early 2008 and winter 2008–09, plus an unusually low-usage stretch in August 2008, which likely matches the household being away.

## Limitations and next steps

- **The near-perfect R² is inflated.** `Global_intensity` (current) is almost directly proportional to active power, since power ≈ voltage × current. With current as an input, the model can essentially calculate the answer instead of learning to predict it. A more honest setup drops `Global_intensity` and `Global_reactive_power` and forecasts tomorrow's usage from past days.
- **Use a time-based split.** A random split lets the model train on days after the ones it's tested on. Training on earlier dates and testing on later ones reflects real forecasting.
- **Compare against a baseline**, such as "same as last week", to show how much the model actually adds.
- **Build a dashboard** that shows live predictions and anomaly alerts.

## Run it yourself

```bash
git clone https://github.com/sanjh1234/ai-energy-management-system.git
cd ai-energy-management-system
pip install -r requirements.txt
```

Download the dataset from the [UCI page](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption), unzip it, and place `household_power_consumption.txt` in the project folder. Then open the notebook:

```bash
jupyter notebook energy_management.ipynb
```

## Tech stack

Python · Pandas · NumPy · scikit-learn · Matplotlib · Seaborn · Jupyter Notebook

## Author

**Sanjh Raj** · [Portfolio](https://sanjhverse-portfolio.netlify.app/) · [LinkedIn](https://www.linkedin.com/in/sanjh-raj) · [GitHub](https://github.com/sanjh1234)
