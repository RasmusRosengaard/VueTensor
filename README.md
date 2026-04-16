# VueTensor

A browser-based neural regression tool built with Vue 3 and TensorFlow.js. Upload a CSV, configure a model, train it entirely in-browser using WebGL, then predict on new values — no server, no data upload.

---

## Features

### Upload & data loading
- Drag-and-drop or browse for any `.csv` file. The first row must contain column headers.
- Alternatively load the built-in **KC House Data** sample (21,000+ house sales from King County, WA) with one click.
- Once loaded the app shows the row and column count.

### Column mapping
Columns are assigned roles by clicking them — each click cycles through:

`unset` → `feature` → `target` → `unset`

You can pick any number of numeric columns as **features** (inputs) and exactly one column as the **target** (what the model should predict).

### Hyperparameters
| Setting | Default | What it controls |
|---|---|---|
| Learning Rate | 0.1 | How large a step the optimiser takes each batch |
| Epochs | 100 | How many full passes through the training data |
| Batch Size | 32 | How many rows are processed before updating weights |
| Validation Split | 0.2 | Fraction of data held back to measure generalisation |

### Live training
- A progress indicator shows the current epoch while training.
- A **loss curve** (train loss and validation loss per epoch) updates live in the page.
- For single-feature models a **scatter plot** overlays the original data with the model's prediction line.

### Metrics & diagnostics
After training, four metric tiles appear:

| Metric | What it means |
|---|---|
| R² | How much variance the model explains (1 = perfect, 0 = no better than the mean) |
| RMSE | Average prediction error in the target's original units |
| Train Loss | Final MSE on the training set (normalised scale) |
| Val Loss | Final MSE on the held-out validation set (normalised scale) |

The app also runs automatic **diagnostics** and flags overfitting, underfitting, or a model that is still improving.

### Prediction
After training, go to the **Predict** page. Enter values for each feature column and click **Run Prediction** to get a result from the trained model instantly — no re-training needed.

---

## Math reference

### Min-max normalisation
Before training, every feature column and the target are rescaled to the range [0, 1]:

```
x_norm = (x - x_min) / (x_max - x_min)
```

This is done because neural network weights are initialised near zero and learn best when inputs are on a similar scale. Without it, a feature like "square footage" (thousands) would dominate a feature like "number of bedrooms" (single digits) and training would be slow or unstable. The same min/max values are saved and applied again at prediction time so the model always sees data in the same range it was trained on.

### Loss function — Mean Squared Error (MSE)
MSE is the average of the squared differences between the model's predictions and the actual target values:

```
MSE = (1/n) * sum((y_pred - y_actual)^2)
```

Squaring the errors means large mistakes are penalised much more than small ones, which pushes the model to avoid big outliers. The optimiser (SGD) adjusts the model's weights after each batch to reduce this value. The loss shown in the chart is MSE on the normalised scale.

### R² — coefficient of determination
R² measures what fraction of the target's total variance is explained by the model:

```
R² = 1 - (SS_res / SS_tot)

SS_res = sum((y_actual - y_pred)^2)   ← residual variance
SS_tot = sum((y_actual - y_mean)^2)   ← total variance
```

- **R² = 1** — the model predicts every value perfectly.
- **R² = 0** — the model is no better than always predicting the mean.
- **R² < 0** — the model is actively worse than predicting the mean.

### RMSE — Root Mean Squared Error
RMSE is the square root of MSE, scaled back to the original units of the target:

```
RMSE = sqrt(MSE_norm) * (y_max - y_min)
```

Where `y_max - y_min` is the range of the target before normalisation. This gives an error in the same units as the target (e.g. dollars for a house price model), making it much easier to interpret than the normalised loss.

### Activation functions

**Sigmoid** (hidden layer)

```
sigmoid(x) = 1 / (1 + e^(-x))
```

The sigmoid function squashes any real number into (0, 1). This introduces non-linearity, which allows the network to learn curved, non-linear relationships between features and the target. Without an activation function every layer would just be a linear transform and stacking them would have no effect.

**Linear** (output layer)

The output neuron uses no activation function (equivalently, `f(x) = x`). This lets the model output any real number, which is correct for regression tasks where the target is unbounded. Using sigmoid on the output would cap predictions at 1, which would be wrong after denormalisation.

### Overfitting vs underfitting

**Overfitting** — the model memorises the training data instead of learning general patterns. Signs:
- Validation loss is much higher than train loss (the app flags this when the ratio exceeds 1.8×).
- The loss curve shows train loss falling while val loss levels off or rises.

Remedies: fewer epochs, more training data, or a simpler model.

**Underfitting** — the model has not learned enough from the data. Signs:
- Both train and val loss are high.
- R² is low (below 0.3).

Remedies: more epochs, a higher learning rate, or adding more correlated feature columns.

The diagnostics panel reports which condition applies after each training run based on the final loss ratio and R² value.

---

## Tech stack

- **Vue 3** + TypeScript + Vite
- **TensorFlow.js** — in-browser training and inference via WebGL
- **tfjs-vis** — live loss and scatter charts

## Running locally

```bash
npm install
npm run dev
```
