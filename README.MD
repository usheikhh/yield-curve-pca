# Yield Curve PCA & Forecasting

**Course:** Time Series Econometrics  
**Topic:** Principal Component Analysis of the US Treasury Yield Curve  
**Data:** US Treasury Constant Maturity Rates (FRED), 2000–present  
**Maturities:** 1Y, 2Y, 3Y, 5Y, 7Y, 10Y, 20Y, 30Y

---

## What This Notebook Is About

The US Treasury yield curve — the relationship between bond maturities and their yields — moves every trading day across 8 maturities simultaneously. Rather than modeling 8 correlated time series independently, this notebook uses **Principal Component Analysis (PCA)** to reduce the yield curve to 3 uncorrelated factors that capture the vast majority of its variation.

These 3 factors have well-known economic interpretations:

| Factor | Name | What it represents |
|---|---|---|
| PC1 | **Level** | Parallel shifts — all yields moving up or down together |
| PC2 | **Slope** | Steepening/flattening — short rates vs long rates diverging |
| PC3 | **Curvature** | Hump — middle maturities moving opposite to the ends |

Once the yield curve is expressed in terms of these 3 factors, **ARIMA models** are used to forecast each factor one step ahead, and the forecasted factors are rotated back into yield space to produce a full yield curve forecast.

The notebook also covers the **Nelson-Siegel / Diebold-Li** parametric model as an alternative to PCA for yield curve decomposition.

---

## Pipeline

```
Raw FRED Data (daily yields, 8 maturities)
        │
        ▼
First Differences (Δy_t = y_t - y_{t-1})
        │  removes non-stationarity / secular trends
        ▼
Standardization ((X - mean) / std)
        │  ensures equal weighting across maturities
        ▼
PCA — eigen-decomposition of covariance matrix Σ = VΛVᵀ
        │  extracts Level, Slope, Curvature factors
        ▼
Factor Time Series (T × 3 matrix)
        │  PC_t = Vᵀ y_t
        ▼
ARIMA(1,0,1) on each factor independently
        │  fits univariate time series model per factor
        ▼
1-Step Ahead Forecast
        │
        ▼
Reconstruct Yield Curve (ŷ_{t+1} = V_k · PC_{t+1})
        │  rotate back from PC space to yield space
        ▼
Undo Standardization → Forecasted Yield Levels
```

---

## Mathematical Framework

### PCA Decomposition

The yield curve at time $t$ is a vector of yields across maturities. PCA decomposes the covariance matrix:

```math
\Sigma = V \Lambda V^\top
```

where $V$ contains the eigenvectors (principal components) and $\Lambda$ is the diagonal matrix of eigenvalues. The factor scores are:

```math
PC_t = V^\top y_t
```

The yield curve is reconstructed using the first $k = 3$ components:

```math
y_t \approx \sum_{i=1}^{3} PC_t^{(i)} \cdot v^{(i)}
```

### ARIMA Forecasting

Each factor is modeled as a univariate ARMA(1,1) process:

```math
PC_{i,t} = \phi_1 PC_{i,t-1} + \theta_1 \varepsilon_{t-1} + \varepsilon_t
```

The one-step ahead forecast:

```math
\widehat{PC}_{i,t+1} = \mathbb{E}[PC_{i,t+1} \mid \mathcal{F}_t]
```

Yield curve forecast:

```math
\widehat{y}_{t+1} = V_k \cdot \widehat{PC}_{t+1}
```

### Yield Change from PCA Loadings

The change in any individual yield can be approximated as a dot product of its loadings with the factor changes:

```math
\Delta y_{\tau} = l_\tau^{(1)} \cdot \Delta PC_1 + l_\tau^{(2)} \cdot \Delta PC_2 + l_\tau^{(3)} \cdot \Delta PC_3
```

where $l_\tau^{(i)}$ is the loading of maturity $\tau$ on the $i$-th principal component.

### Nelson-Siegel / Diebold-Li

As an alternative to PCA, the Nelson-Siegel model parametrizes the yield curve directly:

```math
y(\tau) = \beta_0 + \beta_1 \cdot \frac{1 - e^{-\lambda\tau}}{\lambda\tau} + \beta_2 \cdot \left(\frac{1 - e^{-\lambda\tau}}{\lambda\tau} - e^{-\lambda\tau}\right)
```

Diebold-Li fix $\lambda = 0.0609$ and estimate $\beta_0, \beta_1, \beta_2$ at each date via OLS, making the factors time-varying and directly interpretable as Level, Slope, and Curvature.

---

## Exercises & Results

### Exercise 1 — Scree Plot

The scree plot shows how much variance each principal component explains. Results from the full daily dataset (2000–present):

| Component | Variance Explained | Cumulative |
|---|---|---|
| PC1 (Level) | ~85% | ~85% |
| PC2 (Slope) | ~10% | ~95% |
| PC3 (Curvature) | ~3% | ~98% |

The sharp drop from PC1 to PC2 and PC3 confirms that 3 components are sufficient to describe the yield curve. The elbow after PC3 justifies discarding the remaining components.

---

### Exercise 2 — ARIMA 1-Day Forecast (Daily Data)

ARIMA(1,0,1) was fit on each of the 3 daily factor time series. Key findings:

- The forecast curve is nearly identical to today's curve — differences are in the 1–15 bps range
- The pattern of forecasted changes across maturities reflects which factor dominated the previous day's move. A Slope-dominated day produces short-end moves in the opposite direction to long-end moves
- Daily yield changes are close to a **random walk** — ARIMA coefficients are often small or insignificant at daily frequency
- **5Y yield prediction:** model predicted -10.57 bps, actual was +1.00 bp (error: -11.57 bps). Both direction and magnitude were wrong, illustrating the difficulty of forecasting short-term rate moves

---

### Exercise 3 — Monthly Data

Resampling to monthly frequency (`resample('ME').last()`) gives 315 monthly observations. Notable differences from daily:

- Correlations between distant maturities are slightly higher on monthly data — short-term noise averages out
- ARIMA finds more statistically significant coefficients on monthly data — monthly rate changes have more persistent autocorrelation than daily changes
- The 1-month ahead forecast diverges more visibly from the current curve than the 1-day forecast
- The Slope factor time series clearly shows the 2009 steepening and the 2022–2023 inversion and re-steepening

---

### Exercise 4 — 2020 Subrange

Restricting to 2020 captures the COVID-driven rate shock. Results:

| Component | Variance Explained |
|---|---|
| PC1 (Level) | 80.9% |
| PC2 (Slope) | 12.0% |
| PC3 (Curvature) | 4.4% |

PC1 explains slightly less variance than the full-sample result (~85%) because PC2 played an unusually large role in 2020 — the Fed cut short rates to zero in March while long rates remained elevated, creating a dramatic steepening. The factor time series show a sharp spike in both Level and Slope in March 2020 corresponding to the emergency rate cuts.

---

### Exercise 5 — Levels vs Differences

Running PCA on yield **levels** instead of **differences** produces starkly different results:

| Component | Variance Explained (Levels) | Variance Explained (Differences) |
|---|---|---|
| PC1 | 89.8% | ~85% |
| PC2 | 9.6% | ~10% |
| PC3 | 0.4% | ~3% |

Key observations:

- PC3 collapses to near zero (0.4%) on levels — the non-stationarity of the level series dominates the covariance structure, leaving almost no variance for a third factor
- The Level factor on levels shows a clear trend — declining 2000–2020, rising sharply 2022–2023. On differences it oscillates around zero
- ARIMA on level factors requires `d=1` since the factors are non-stationary
- The reconstruction directly outputs the forecasted yield level — no need to add changes to today's curve

This exercise illustrates why practitioners run PCA on changes: levels capture the secular rate environment (non-stationary), while changes capture the co-movement structure (stationary and more useful for risk decomposition).

---

## Key Takeaways

1. **Three factors explain ~98% of yield curve variance.** The yield curve's complexity reduces from 8 correlated series to 3 uncorrelated factors without meaningful information loss.

2. **PCA factors have economic meaning.** Level, Slope, and Curvature correspond to the three most common types of yield curve moves observed in practice.

3. **Daily yield changes are hard to forecast.** ARIMA on daily PCA factors produces predictions close to zero (random walk), with errors often larger than the actual moves. This is consistent with the efficient markets hypothesis for Treasury rates.

4. **Monthly data shows more structure.** Moving to monthly frequency reveals more meaningful autocorrelation in the factors, making ARIMA more useful as a forecasting tool.

5. **Differences vs levels is a critical choice.** PCA on levels is dominated by the secular trend in rates; PCA on differences isolates the co-movement structure. For risk and hedging applications, differences are the right choice.

6. **PCA and Nelson-Siegel extract similar factors.** The statistical factors from PCA closely correspond to the parametric Level/Slope/Curvature decomposition from Nelson-Siegel, validating both approaches.

---

## Dependencies

```
pandas
pandas_datareader
numpy
scikit-learn
statsmodels
matplotlib
seaborn
```

---

## Data Source

US Treasury Constant Maturity Rates from the **Federal Reserve Economic Data (FRED)**:

| Series | Maturity |
|---|---|
| DGS1 | 1-Year |
| DGS2 | 2-Year |
| DGS3 | 3-Year |
| DGS5 | 5-Year |
| DGS7 | 7-Year |
| DGS10 | 10-Year |
| DGS20 | 20-Year |
| DGS30 | 30-Year |

Sample period: January 2000 — present. Missing values (weekends, holidays) forward-filled.