# Next-Hour Chicago Beach Air Temperature Forecast

## Executive Summary

The model had the lower test MAE. Over the July to December 2024 test period, which was evaluated once, its MAE was 0.438 °C, 0.068 °C lower than the persistence baseline's 0.506 °C, across 8,279 forecasts. It also had the lower MAE at both stations and in each of the six test months. The model is a scikit-learn `Ridge(alpha=10.0)` regressor inside a pipeline that one-hot encodes the station and median-imputes the 18 numeric predictors. It was chosen on January to June 2024 validation data and refit on 2022 through June 2024. The data is the frozen City of Chicago release of hourly readings from Foster Weather Station and Oak Street Weather Station, local 2022-01-01 through 2024-12-31 (50,895 rows). One forecast is one station's air temperature one elapsed hour after a UTC cutoff hour, made from readings available at that cutoff.

## Data and Cleaning

**Release audit.** All seven checks in `q1_release_audit.csv` passed. The file name, SHA-256, byte size (4,731,351), row count (50,895), column count (15), column names and order, and source time zone (`America/Chicago`) all match `release_manifest.json`, so this analysis uses the same frozen release as every other submission.

**Coverage.** The release window has 26,304 elapsed UTC hours per station (1,096 local days × 24). `q1_station_coverage.csv` shows 25,407 valid hours for Foster (96.59%, 897 missing) and 25,482 for Oak Street (96.88%, 822 missing).

**Timestamps.** The source timestamps are Chicago wall-clock times with no offset written on them. I localized them to `America/Chicago` with `ambiguous="NaT"` and `nonexistent="NaT"` and converted them to UTC, so one row step always means one elapsed hour, including on the 23-hour and 25-hour daylight-saving days. Six rows were rejected (`rows_rejected` = 6): one per station at 01:00 on 2022-11-06, 2023-11-05 and 2024-11-03. On those fall-back nights 01:00 happens twice, and the source text does not say which of the two hours a reading belongs to. Guessing would put a reading at the wrong instant or create a duplicate station-hour that breaks the one-row-per-hour panel. No station was outside the release, and no spring-forward time was nonexistent.

**Sensor rules.** Every other row was kept, and only rule-breaking values were set to missing (`q2_cleaning_audit.csv`):
- `wind_speed_mps` and `maximum_wind_speed_mps`: 1 value each, the 999.9 reading at Oak Street on 2024-01-12 07:00. That is a "no reading" code, not a real wind.
- `interval_rain_mm`: 1 value, a physically impossible -0.9 mm at Oak Street on 2022-02-11 03:00.
- `solar_radiation_w_m2`: 5,044 small negative night-time readings (as low as -7 W/m²) set to 0. This sensor offset is the only correction that replaces a value with another number.
- All other columns: 0 values changed.

I made these values missing instead of filling or clipping them. A filled number would be invented weather, an interpolated one would borrow from the future, and a clipped 999.9 would turn into a fake 75 m/s gale. The one row with bad wind still has a valid temperature, humidity and pressure, so dropping the row would have thrown away good data. The missing predictors are filled later by the pipeline's median imputer, which is fit on training rows only.

**Structural missingness.** `q2_missingness.csv` shows that Foster reports no wet-bulb temperature, rain intensity, total rain or precipitation type at all (100% missing). Oak Street reports all 13 sensors. None of those four columns is a model predictor.

**Complete panel.** The Q3 panel crosses both stations with all 26,304 UTC hours (52,608 rows) and left-joins the cleaned readings, and `source_observed` marks the 50,889 hours with a source row. Gaps were not filled. `q3_panel_summary.csv` counts 442 gap runs at Foster and 375 at Oak Street, and each station's longest gap is 104 hours. Keeping every hour as a row is what makes `shift(24)` mean exactly 24 hours earlier, even right after one of these gaps. Section 3.2 checks this: each station has exactly 26,304 rows, no station-hour key repeats, consecutive hours are always exactly 1 hour apart, all 50,889 cleaned rows landed on the grid, and every hour without a source row has all 13 sensor fields missing.

**Missing readings versus missing hours.** The panel keeps two kinds of missing data apart. An *absent hour* has no station record at all (`source_observed` False): 897 at Foster and 822 at Oak Street, 1,719 in all. A *missing reading* is a recorded hour where one sensor has no valid value (`source_observed` True, with a gap in that one column). The two behave very differently here. Every one of the 50,889 recorded hours has an air temperature, humidity, pressure and solar reading. The only missing readings inside recorded hours are the one bad interval-rain value, the one 999.9 wind reading, and Foster's four sensors that never report. So the 2,538 forecast rows that cannot be scored all come from absent hours, not from bad readings, and cleaning kept every usable value.

![Release exploration](output/q1_visualizations.png)

Both plots use only observations before local 2024-01-01 (34,101 readings), so the first look stays inside the training period. The audit and coverage above still use the full release. The first panel shows the distribution of hourly air temperature at each station. It has two peaks, near 3 °C (winter and shoulder seasons) and near 21 °C (summer). The other two panels show each station's daily mean temperature for 2022 and 2023, with the seasonal cycle and visible breaks where readings are missing.

## Patterns

All results here come from the training period only: eligible rows whose target time is before local 2024-01-01 (33,498 rows).

**Monthly pattern.** `q5_monthly_station_summary.csv` shows a seasonal swing of about 29 °C. Foster's mean target temperature was -5.80 °C in January 2022 and 23.20 °C in July 2022. Oak Street was warmer than Foster in all 24 training months, by 0.89 to 1.61 °C (1.17 °C on average): -4.40 °C in January 2022, 24.17 °C in July 2022, and 23.43 °C against Foster's 22.36 °C in July 2023. Winter months also varied much more within the month (standard deviation 5.42 °C in Foster's January 2022 against 2.92 °C in its July 2022).

**Local-hour pattern.** Both stations are coolest at 06:00 local time and warmest at 15:00 local time. Over the training period the daily range was 3.35 °C at Foster (8.83 to 12.18 °C) and 2.74 °C at Oak Street (10.44 to 13.18 °C). Oak Street has the smaller daily swing.

**Correlations.** In `q5_correlations.csv`, the current temperature's correlations with the other current predictors are weak: 0.27 with solar radiation, -0.22 with barometric pressure, and -0.18 with wind speed. These describe how the predictors moved together during training. They do not show that any of them improves a next-hour forecast. For example, the 0.27 correlation with solar radiation mostly reflects that sunny hours tend to be daytime and summer hours, which are warmer. It cannot say whether solar radiation adds anything once the current temperature and the hour and day terms are known. It is also a straight-line, two-year summary of a strongly seasonal relationship, so it can hide very different relationships in different months. Validation permutation importance points the same way: shuffling solar radiation raised MAE by only 0.0047 °C.

![Training patterns](output/q5_patterns.png)

## Forecast Design

- **Target.** For each station and UTC cutoff hour, the target is the panel air temperature exactly one row, and therefore one elapsed hour, later (`shift(-1)` within station). A row is `model_eligible` only when both the cutoff and target temperatures were observed: 50,070 of 52,608 rows. Ineligible rows stay in `q4_features.csv` but are not modeled, because a forecast with no actual answer cannot be scored.
- **Past-only predictors.** The 19 fixed predictors are the station, seven sensor readings at the cutoff hour, wind direction as a sine and cosine, temperature lags of 1, 24 and 168 hours, the mean of the cutoff hour and the 23 hours before it, and the 1-hour change. The target hour's and day of year's sine and cosine are known calendar facts at forecast time. `q4_feature_manifest.csv` records every feature's offsets, and no feature reads later than the cutoff (`latest_offset_hours` ≤ 0). Section 4.4 of the Q4 notebook checks this on real rows. At Foster's first gap (2022-01-10 16:00 UTC), the cutoff before the gap has a missing target and is ineligible, and the cutoff after the gap has a missing 1-hour lag. At cutoff 2023-07-15 17:00 UTC, the 24-hour lag (28.39 °C) and the target (28.00 °C) equal the panel values 24 hours earlier and 1 hour later. A timestamp-based lookup also confirms that every lag and target in both stations matches.
- **Baseline.** Persistence predicts that the next hour equals the current `air_temperature_c_t`. Hour-to-hour temperature changes are small, so this is a strong baseline any model has to beat to be worth using.
- **Pipeline.** A `ColumnTransformer` applies `OneHotEncoder(handle_unknown="ignore")` to `station_name` and `SimpleImputer(strategy="median")` to the 18 numeric predictors, followed by the regressor, all in one `Pipeline`. Calling `.fit()` on training rows fits the encoder and the imputer's medians on those rows only, so no validation or test information reaches preprocessing.
- **Chronological split by target time.** Rows were assigned by their target time, measured against local-midnight boundaries: train before 2024-01-01 (33,498 rows), validation from 2024-01-01 up to 2024-07-01 (8,293), and test from 2024-07-01 up to 2025-01-01 (8,279). Splitting on time instead of at random keeps future weather out of training. Splitting on the target time keeps the forecast hour itself from falling in a different period than the row it belongs to.
- **Model choice.** I fit five candidates on the training rows: Ridge (alpha 0.1, 1 and 10), HistGradientBoosting and a random forest. Section 7.2 displays each one's validation MAE beside persistence's. Ridge had the lowest validation MAE (0.564 °C, the three penalties tying to four decimals), so I kept `Ridge(alpha=10.0)`. Its parameters are frozen in `q7_model_spec.csv`. On validation, permutation importance puts almost all of the signal in the current temperature (MAE rises by 10.46 °C when it is shuffled), followed by the 1-hour change (0.046 °C), the day-of-year cosine (0.041 °C) and the hour cosine (0.034 °C).

## Model Results

| Evaluation set | Model | MAE | RMSE | R2 | n |
|---|---|---:|---:|---:|---:|
| Validation | persistence_baseline | 0.617 | 1.037 | 0.9889 | 8293 |
| Validation | student_model | 0.564 | 0.980 | 0.9901 | 8293 |
| Test | persistence_baseline | 0.506 | 0.780 | 0.9933 | 8279 |
| Test | student_model | 0.438 | 0.701 | 0.9946 | 8279 |

**Validation.** On January to June 2024, the Ridge pipeline's MAE was 0.564 °C against persistence's 0.617 °C, 8.5% lower. Its RMSE was 0.980 °C against 1.037 °C, and its R2 was 0.9901 against 0.9889. In the first panel of the figure, both forecasts' errors peak during the morning warm-up (about 09:00 to 13:00 local), and the model's largest gains over persistence are at 10:00 and 11:00 (about 0.1 °C of MAE each).

**Test.** On July to December 2024, the model's MAE was 0.438 °C against 0.506 °C, 0.068 °C or 13.5% lower. Its RMSE was 0.701 °C against 0.780 °C, and its R2 was 0.9946 against 0.9933. The model beat persistence on all three metrics in both periods. Both forecasts had lower errors on test than on validation, so the test period itself was easier to forecast. That reflects the season, not a better model.

**By station.** The finding holds at both stations (`q8_station_metrics.csv`). Persistence was worse at Foster (MAE 0.520 °C) than at Oak Street (0.493 °C). This fits Foster's larger daily temperature swing in training, since persistence does worst while temperatures are climbing or falling. The model's errors were almost equal at the two stations (0.437 °C at Foster, 0.439 °C at Oak Street), so it improved on persistence by 16.0% at Foster against 10.8% at Oak Street. The daily-cycle and 1-hour-change features help most where the temperature changes the most.

**By month.** The figure's third view shows that the finding also holds in every test month. The model's MAE was lower than persistence's in each Chicago calendar month from July through December 2024. The gap was largest in October (0.513 °C against 0.633 °C, 0.120 °C lower) and smallest in September (0.418 °C against 0.451 °C, 0.033 °C lower). The largest single misses were in hot weather: `q8_test_predictions.csv` has 13 over-predictions of more than 5 °C, all with predictions of 27.7 °C or higher, which are sudden cooling events that neither the current temperature nor the trend anticipated.

These test numbers were computed once, after the Q7 choice was frozen, and nothing was changed after seeing them.

![Final model results](output/q8_final_visualizations.png)

## Limitations

- **Two lakefront stations.** The release has only Foster and Oak Street, both on Lake Michigan's shore. The results may not hold inland or at other beach sensors, and a station not seen in training would get no station adjustment, since the encoder ignores unknown categories.
- **Unequal sensors and gaps.** Foster has no wet-bulb, rain-intensity, total-rain or precipitation-type readings at all, so those could not be used as predictors. About 3.3% of station-hours have no reading, with gaps of up to 104 hours. Hours right after a gap rely on median-imputed lags, which are typical training values rather than that day's weather.
- **Evaluation covers only observed hours.** 2,538 forecast rows were ineligible because the cutoff or target temperature was missing. The reported metrics therefore describe hours when both sensors worked and say nothing about forecasts made right after an outage.
- **One period each, different seasons.** Validation (January to June) and test (July to December) are single six-month periods in different seasons. The test MAE comes from one late-2024 stretch with no repeated or rolling evaluation, so it has no uncertainty range, and the gap between validation and test performance is partly seasonal.
- **What this narrows.** Taken together, the supported conclusion is narrow. On hours when both sensors reported, at these two lakefront stations, over July to December 2024, a Ridge model beat persistence by about 0.07 °C of MAE. It does not show the model would win at other sites, after outages, in other years, or over longer horizons.
- **Model and horizon.** A linear model with these predictors cannot anticipate abrupt cooling such as lake breezes or storm fronts (the largest residuals), and the design covers a one-hour horizon only. Using it in practice would need real-time feeds from both sensors and a policy for sentinel values like 999.9 and for outages.