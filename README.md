# What drives the price of a used car?

I looked at historical used-car listings to understand which details help explain
asking prices. The aim is to give a dealership a better starting point for
comparing cars, not to replace an inspection or predict profit.

**[Read the full analysis and executed notebook](notebooks/used_car_prices.ipynb).**

This is the Module 11 practical application. It is separate from my retail sales
forecasting capstone.

## What I found

- **Year and mileage were the strongest inputs.** In the Ridge model, one newer
  model year was associated with about 7.2% higher predicted price. Another
  10,000 miles was associated with about 3.9% lower predicted price, holding the
  other recorded details fixed.
- **Fuel, manufacturer, and model also helped explain prices.** Comparing cars
  only by mileage leaves out useful information.
- **Title and condition deserve attention.** For example, the Ridge model
  associated a salvage title with about 26.2% lower predicted price than a clean
  title, with other recorded details held fixed. This is a model association, not
  a fixed discount to apply to every car.
- **The model was less reliable for expensive cars.** Average absolute error was
  about $2,059 for listings priced $1,000-$10,000, compared with about $16,108 for
  listings priced $40,000-$100,000.

![Features used most by the selected model](images/price_drivers.png)

## How well did the models perform?

I compared a median-price baseline with log-linear, Ridge, and Lasso regression.
All three regressions were fitted to log price, with predictions converted back
to dollars before evaluation.

| Model | Cross-validation MAE | Test MAE | Test RMSE | Test R-squared |
|---|---:|---:|---:|---:|
| Median-price baseline | $9,459 | $9,608 | $14,075 | -0.096 |
| Log-linear regression | $4,085 | $4,112 | $6,997 | 0.729 |
| Ridge, alpha = 10 | $4,079 | $4,111 | $6,997 | 0.729 |
| Lasso, alpha = 0.0001 | $4,076 | $4,115 | $7,004 | 0.729 |

**Lasso was selected using cross-validation**, before the test results were
examined. Its average absolute error on 42,331 held-out listings was about
**$4,115**, a **57.2% reduction** from the median-price baseline.

The three regression models were very close. Lasso's CV advantage over Ridge was
only about $3, and Ridge was slightly better on the test set. I would not treat
that as evidence that one regression is clearly better than the others.

MAE is the average size of an error in dollars, not a guaranteed range for each
prediction. RMSE gives larger misses more weight. The higher RMSE here shows that
some errors were substantial. The approximate 95% group-bootstrap interval for
Lasso's average test MAE was $4,013 to $4,205; this is not a prediction interval
for an individual car.

![Test predictions and errors by price range](images/model_evaluation.png)

## What I would recommend to the dealership

1. **Start with similar year and mileage**, then compare manufacturer, model,
   fuel, and vehicle type before deciding whether an asking price looks unusual.
2. **Verify condition and title details.** These can explain meaningful
   differences, but the labels are self-reported and often missing.
3. **Use the model as a second opinion.** Review large disagreements manually,
   especially for higher-priced cars.
4. **Check actual sales before changing inventory priorities.** A higher asking
   price does not show that a car sells faster or earns a better margin.

## Data and approach

The notebook follows CRISP-DM: business understanding, data understanding, data
preparation, modeling, evaluation, and recommendations.

The course dataset contains **426,880 listings and 18 columns**. After scope
filters and deduplication, **211,319 listings** remained:

- Asking prices from $1,000 to $100,000.
- Model years from 1990 through 2022.
- Recorded mileage from 0 to 300,000 miles, or missing mileage for imputation.
- Known manufacturer, model, and year.

These are scope choices. They do not mean every excluded listing is an error.
The year limit reflects the historical file, not today's vehicle ages.

I removed identical listing contents and kept the most complete record for each
syntactically valid VIN. I then grouped likely repeated vehicles by manufacturer,
model, year, and mileage for the train/test split and cross-validation. Known
VINs and these vehicle groups do not cross the development/test boundary.
Some duplicates may still escape these checks, while distinct cars with matching
details can be grouped together conservatively.

There are **168,988 development listings** and **42,331 test listings**. I used a
fixed 60,000-row development sample for three-fold grouped cross-validation and
grid searches over Ridge and Lasso penalties. Selected models were refitted on
all development listings. Imputation, scaling, and category encoding were fitted
inside each training fold. Rare categories were pooled to limit the number of
free-text model labels.

The notebook includes missing-data checks, descriptive plots, the full cleaning
audit, grid-search results, coefficient comparisons, permutation importance, and
error breakdowns by price range. Coefficients and feature importance describe
associations, not causal effects or statistical significance.

## Run locally

Use Python 3.12. From this repository's root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Download the [original course starter archive](https://mo-pcco.s3.us-east-1.amazonaws.com/BH-PCMLAI-R2/module11/practical_application_II_starter.zip).
Create a `data` directory and place the archive's `data/vehicles.csv` there.
The final path should be `data/vehicles.csv`. The raw data is excluded from Git.
If you keep it elsewhere, set `VEHICLES_CSV` to its absolute path.

Run the notebook from start to finish:

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  jupyter execute notebooks/used_car_prices.ipynb --inplace --timeout=900
```

This refreshes the notebook outputs and figures, and writes a local results
summary under the ignored `data` directory. Fits run sequentially to limit
memory use. The random seed is 42.

The input file used here has SHA-256:

```text
80ec856e95aa9341729d6951ffe4a47afc75960a73ebbed1c43f5ad7225c1012
```

## Limits and next steps

These are historical asking prices, not completed sales. The file has no listing
timestamps for a forward-looking test, and it lacks reliable trim, accident
history, service history, costs, and days to sale. Cleaning also changes the
original listing mix.

Before using this with current inventory, I would check it against recent local
sales, add those missing details, and review errors by vehicle type and location.
I would keep cars outside the stated scope under manual review. There is no
automated pricing deployment in this project.

## Files and sources

- `notebooks/used_car_prices.ipynb`: complete analysis with saved outputs.
- `images/`: figures generated by the notebook.
- `requirements.txt`: pinned analysis and notebook dependencies.
- [Course dataset and starter materials](https://mo-pcco.s3.us-east-1.amazonaws.com/BH-PCMLAI-R2/module11/practical_application_II_starter.zip).
- [Course CRISP-DM reading](https://mo-pcco.s3.us-east-1.amazonaws.com/BH-PCMLAI-R2/module11/readings_starter.zip):
  Wirth and Hipp, *CRISP-DM: Towards a Standard Process Model for Data Mining*.
