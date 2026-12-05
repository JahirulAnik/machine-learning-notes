---
title: Gradient Boosting
tags: [machine-learning, supervised-learning, classification, regression, ensemble, boosting, algorithm-07]
created: 2026-12-01
type: algorithm-note
prev: "[[Random Forest]]"
---

# Gradient Boosting

> [!abstract] In one sentence
> Gradient boosting builds **many small decision trees one after another**. It starts with a simple guess (the average), measures the **mistakes** (residuals), fits a small tree to those mistakes, adds **a fraction** of that tree to the prediction, and repeats. Each new tree fixes what the earlier trees still get wrong.

![[gb-01-boosting-rounds.png]]

**Contents**
1. [[#1. Why we need it]]
2. [[#2. Real-life example]]
3. [[#3. Explanation step by step]]
4. [[#4. Many features and number types]]
5. [[#5. How good is the model? (evaluation)]]
6. [[#6. Assumptions, limits and fixes]]
7. [[#7. Code]]
8. [[#8. Common mistakes]]
9. [[#9. Summary and cheat sheet]]
10. [[#10. Exercises]]

---

## 1. Why we need it

A single [[Decision Tree]] is either too simple (a shallow tree misses patterns) or too eager (a deep tree memorizes the noise). A [[Random Forest]] fixes the second problem by averaging many deep trees that were grown **independently**.

Gradient boosting attacks the problem from the other side:

- Use **weak** trees, each one very small (often just 1 to 3 questions deep).
- Grow them **in sequence**, so that every tree learns from the mistakes of the ones before it.
- Add them up with small steps.

| | Single tree | Random forest | Gradient boosting |
|---|---|---|---|
| Trees | one | many, grown independently | many, grown one after another |
| Each tree is | deep or shallow | deep (low bias, high variance) | shallow (weak) |
| How trees combine | n/a | vote or average | **sum of small corrections** |
| Main effect | | mainly lowers variance | mainly lowers bias, step by step |
| Can run in parallel | n/a | yes | **no** (tree $m$ needs the mistakes of tree $m-1$) |
| Settings to tune | few | few | **more** (rounds, learning rate, depth) |

It is also what we need when the data is **not a straight line**. [[Linear Regression]] can only draw one line (or one flat plane). With data that curves, jumps, or depends on combinations of features, a line misses the pattern. In the picture below the data is made up: electricity use is high in the cold (heating), low when mild, and high again in the heat (air conditioning). The line is almost flat and ignores the U-shape (test MSE 59), while gradient boosting follows it (test MSE 10).

![[gb-04-linear-vs-boosting.png]]

> [!info] Type of problem
> **Supervised learning → regression or classification.** It is an **ensemble** method (a model made of many small models). The recipe of fitting each new tree to the current mistakes is called **boosting**. When "mistakes" are measured as the gradient of a loss function, it is **gradient** boosting.

---

## 2. Real-life example

**Problem:** predict the price of a flat from its size. Six sold flats:

| Size (m²) | 50 | 60 | 70 | 80 | 90 | 100 |
|---|---|---|---|---|---|---|
| Price (k€) | 150 | 170 | 200 | 300 | 310 | 340 |

Think of an estate agent with a poor first guess who keeps correcting it:
1. "Every flat costs the average."
2. "Small flats are cheaper than that, big flats more expensive, so adjust."
3. "Still wrong for the 60 m² flat, so adjust again."

Each correction is small. Together they get close. That is gradient boosting.

**Question:** what is the price of an 85 m² flat? **Answer at the end:** 306.6 k€ after 3 rounds.

> [!note] Why only 6 flats?
> A real problem has thousands of rows. We keep 6 so every number can be calculated by hand. The method is identical. Also, this toy data is almost a straight line, so [[Linear Regression]] does about as well here (the best straight line has a training MSE of 346.7, against 310.4 after 3 boosting rounds). The advantage of boosting appears on data that bends, as in section 1.

---

## 3. Explanation step by step

### Overview

```mermaid
flowchart TD
    A([Start]) --> B["Step 1: first guess F0<br/>(the average of the targets)"]
    B --> C["Step 2: residuals<br/>actual − current prediction"]
    C --> D["Step 3: fit a small tree<br/>to the residuals"]
    D --> E["Step 4: add a fraction (learning rate)<br/>of the tree to the prediction"]
    E --> F{"Enough rounds?<br/>(or validation error stops improving)"}
    F -- no --> C
    F -- yes --> G(["Final model: F0 + η · (tree 1 + tree 2 + …)"])
```

### Notation

| Symbol | Meaning | In our example |
|---|---|---|
| $x$ | the input | flat size in m² |
| $y$ | the true target | price in k€ |
| $F_0$ | the first guess, the same for every row | 245 |
| $F_m(x)$ | the prediction after $m$ rounds | $F_1$, $F_2$, $F_3$ |
| $r_m$ | residuals before round $m$ ($y - F_{m-1}$) | −95, −75, … |
| $h_m(x)$ | tree number $m$ (a lookup table of corrections) | one stump per round |
| $\eta$ | the learning rate | 0.5 |
| $M$ | the number of rounds (trees) | 3 |

---

### Step 1: the first guess

Predict the **average** price for every flat:

$$F_0 = \frac{150 + 170 + 200 + 300 + 310 + 340}{6} = 245$$

For squared error, the average is the best single number to predict, so the trees only have to explain what is left over.

---

### Step 2: the mistakes (residuals)

$$r = y - F_0$$

| Size | 50 | 60 | 70 | 80 | 90 | 100 |
|---|---|---|---|---|---|---|
| Actual | 150 | 170 | 200 | 300 | 310 | 340 |
| Prediction | 245 | 245 | 245 | 245 | 245 | 245 |
| **Residual** | −95 | −75 | −45 | +55 | +65 | +95 |

Small flats are over-predicted (negative residual), big flats under-predicted (positive).

---

### Step 3: fit a small tree to the mistakes

The target of the new tree is **the residuals, not the prices**. We use a **stump**, a tree with one question. The best question is "size < 75?". Each side predicts the **average residual** of its flats:

- Left (50, 60, 70): $(-95 - 75 - 45)/3 = $ **−71.7**
- Right (80, 90, 100): $(55 + 65 + 95)/3 = $ **+71.7**

How was "size < 75" chosen? Exactly as in the [[Decision Tree]] note, except that the score is the **squared error of the residuals** instead of entropy: the tree tries the midpoints between neighbouring sizes and keeps the split with the smallest total squared error.

---

### Step 4: add a fraction of the tree (the learning rate)

$$F_1(x) = F_0 + \eta \cdot h_1(x), \qquad \eta = 0.5$$

We take **half** of the correction:

| Group | Old prediction | Tree says | Half of it | New prediction |
|---|---|---|---|---|
| Small flats (50, 60, 70) | 245 | −71.7 | −35.8 | **209.2** |
| Big flats (80, 90, 100) | 245 | +71.7 | +35.8 | **280.8** |

**Why only half?** Think of walking to a shop in the fog. A friend says "go 100 m to the left". You walk 50 m, look around, and ask again. If your friend was a bit wrong, you lost only 50 m. A single stump is a rough guess (the 70 m² flat costs 200 but sits in a group with the cheaper flats), so we do not trust it fully. Small steps mean no single tree can do much damage, the next trees can fix leftovers, and the final model is smoother.

---

### Step 5: repeat

Now do Steps 2 to 4 again on the **new** mistakes.

**Round 2**

| Size | 50 | 60 | 70 | 80 | 90 | 100 |
|---|---|---|---|---|---|---|
| Prediction (after round 1) | 209.2 | 209.2 | 209.2 | 280.8 | 280.8 | 280.8 |
| **Residual** | −59.2 | −39.2 | −9.2 | +19.2 | +29.2 | +59.2 |

The best stump is again "size < 75?" with averages **−35.8** (left) and **+35.8** (right). Half of it is ∓17.9, so:
- small flats: 209.2 − 17.9 = **191.2**
- big flats: 280.8 + 17.9 = **298.8**

(The tables show one decimal. The exact values are 191.25 and 298.75, so subtracting the rounded numbers by hand can differ by 0.1.)

**Round 3**

| Size | 50 | 60 | 70 | 80 | 90 | 100 |
|---|---|---|---|---|---|---|
| Prediction (after round 2) | 191.2 | 191.2 | 191.2 | 298.8 | 298.8 | 298.8 |
| **Residual** | −41.2 | −21.2 | +8.8 | +1.2 | +11.2 | +41.2 |

The residuals now have a different shape: 50 and 60 are far too high, but 70 is slightly too **low**. So the best question changes to **"size < 65?"**:
- Left (50, 60): average **−31.2**, half is −15.6
- Right (70, 80, 90, 100): average **+15.6**, half is +7.8

| Size | 50 | 60 | 70 | 80 | 90 | 100 |
|---|---|---|---|---|---|---|
| Actual | 150 | 170 | 200 | 300 | 310 | 340 |
| After round 3 | 175.6 | 175.6 | **199.1** | 306.6 | 306.6 | 306.6 |

> [!important] Why does 70 end at 199.1 while 80, 90, 100 end at 306.6?
> In round 3, flat 70 falls into the **right** group together with 80, 90 and 100, so it receives the same correction (+7.8). But it **starts from a different level**: after round 2 it was still at 191.2 (with the small flats), while 80 to 100 were at 298.8. Round 3 only **adds** to what each flat already had: 191.2 + 7.8 = 199.1 and 298.8 + 7.8 = 306.6.
>
> The history of flat 70: 245 → 209.2 (round 1, small group) → 191.2 (round 2, small group) → **199.1** (round 3, right group). Rounds 1 and 2 pushed it down too far because they treated it like the small flats, and round 3 pushed it back up. Each tree looks only at the **current** mistakes and regroups the flats however works best now.

The picture below shows the residuals shrinking round by round:

![[gb-02-residuals-shrink.png]]

---

### Step 6: the final model and a prediction

Writing the updates out and substituting gives one formula:

$$F_M(x) = F_0 + \eta \sum_{m=1}^{M} h_m(x)$$

(Because $F_1 = F_0 + \eta h_1$, $F_2 = F_1 + \eta h_2$, and so on, the sum is the same as doing the rounds one by one.)

The three trees are lookup tables (values are the averages before multiplying by $\eta$):

| Tree | Question | If yes | If no |
|---|---|---|---|
| $h_1$ | size < 75? | −71.7 | +71.7 |
| $h_2$ | size < 75? | −35.8 | +35.8 |
| $h_3$ | size < 65? | −31.2 | +15.6 |

**Predict an 85 m² flat:**
- $h_1(85) = +71.7$, $h_2(85) = +35.8$, $h_3(85) = +15.6$
- Sum = 123.1, times $\eta$ = 61.6
- $F_3(85) = 245 + 61.6 = \mathbf{306.6}$ k€

Check on a small flat (60 m²): $245 + 0.5(-71.7 - 35.8 - 31.2) = 175.6$. ✓

The error drops with every round:

| Round | Mean squared error |
|---|---|
| Start (average) | 5491.7 |
| 1 | 1639.6 |
| 2 | 676.6 |
| 3 | 310.4 |

---

### Step 7: why is it called *gradient* boosting?

We have used squared error. For one flat, the loss is

$$L(y, F) = \tfrac{1}{2}(y - F)^2$$

Its slope with respect to the prediction $F$ is

$$\frac{\partial L}{\partial F} = F - y$$

and the **negative** slope is $y - F$, which is exactly the **residual**. So each round does this: *find the direction in which the loss falls fastest (the negative gradient), fit a tree to that direction, and take a small step.*

![[gb-05-negative-gradient.png]]

This is the same idea as gradient descent in [[Linear Regression]], with one difference: there we moved the **weights** downhill, and here we move the **predictions** downhill, by adding trees. The advantage is that the recipe works for **any** differentiable loss. We only change what "residual" means, and the trees are fitted to the negative gradient of that loss (called **pseudo-residuals**).

> [!example] Check with a flat
> The 80 m² flat: $y = 300$, $F_0 = 245$. The slope is $F - y = 245 - 300 = -55$. The negative slope is $+55$, which is the residual we found in Step 2. ✓

---

### Step 8: classification (the same idea with probabilities)

For a yes/no target, the model works with the **log-odds** $F$ and turns it into a probability with the sigmoid from [[Logistic Regression]]:

$$p = \frac{1}{1 + e^{-F}}$$

The loss is the log-loss, and its negative gradient is again simple: **residual = $y - p$** (actual 0 or 1 minus the predicted probability).

**Example:** will a student pass, given hours studied?

| Hours | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| Passed ($y$) | 0 | 0 | 1 | 0 | 1 | 1 |

**First guess.** Half pass, so the log-odds are $F_0 = \ln(3/3) = 0$ and $p = 0.5$ for everybody.

**Round 1.** Residuals $y - p$: −0.5, −0.5, +0.5, −0.5, +0.5, +0.5. The best stump is "hours < 2.5?". For each leaf, scikit-learn sets the value to

$$\text{leaf value} = \frac{\sum (y - p)}{\sum p(1-p)}$$

(this is one Newton step for the log-loss; the plain average residual points the same way but is not scaled for probabilities).
- Left (hours 1, 2): $-1.0 / 0.5 = $ **−2.0**
- Right (hours 3 to 6): $1.0 / 1.0 = $ **+1.0**

With $\eta = 0.5$: $F = -1.0$ for hours 1 and 2, and $F = +0.5$ for hours 3 to 6. In probabilities: **0.269** and **0.622**.

**Round 2.** The residuals are −0.269, −0.269, +0.378, −0.622, +0.378, +0.378. The best stump is "hours < 4.5?" with leaf values −0.907 (left) and +1.607 (right). After the update:

| Hours | 1, 2 | 3, 4 | 5, 6 |
|---|---|---|---|
| $F$ (log-odds) | −1.453 | +0.047 | +1.303 |
| $p$ (pass) | **0.189** | **0.512** | **0.786** |

More hours means a higher pass probability. Hours 3 and 4 get the same probability (0.512) because one of those two students passed and the other did not. The code in section 7 reproduces these numbers.

---

### Step 9: when to stop (how many rounds?)

There is no fixed number. Every round lowers the **training** error, but after some point the trees only fit noise and the error on **new** data rises again. The learning rate decides how fast this happens. This is the diabetes dataset (442 patients, shallow trees) with a small and a large learning rate:

![[gb-03-learning-rate.png]]

- Learning rate 0.1: the test error bottoms out at round 32 and rises slowly after that.
- Learning rate 0.5: it bottoms out at round 4 and then rises quickly. The training error goes almost to zero (the model memorizes).

(The "lowest test error" marks are found with the test data, so they are only for showing the shape of the curves. Do not tune on the test set.)

**What to do in practice: early stopping.**
1. Keep part of the training data as a **validation set**.
2. Allow many rounds (for example 1000).
3. After each round measure the error on the validation set.
4. Stop when it has not improved for a set number of rounds (**patience**, for example 20). Libraries differ on whether they keep the trees up to the best round or all trees fitted before stopping, so check the documentation.

A small learning rate (0.05 to 0.1) with early stopping is the standard recipe.

---

## 4. Many features and number types

- **Many features:** each stump or small tree chooses the best feature and threshold from all features, so the algorithm is the same however many columns there are. Different trees can use different features.
- **Numeric features:** the tree asks "feature ≤ t?" and tries the midpoints between sorted values, as in the [[Decision Tree]] note. No scaling is needed.
- **Text categories:** scikit-learn's classic gradient boosting needs numbers, so encode them (for example one-hot).
- **Tree depth:** boosting works best with **shallow** trees (`max_depth` 1 to 5). Depth controls how many features can interact inside one tree.
- **Regression loss:** squared error is the default. `absolute_error` and `huber` are less sensitive to outliers, and `quantile` predicts a percentile instead of the mean.
- **Several classes:** one set of trees per class, combined with a softmax (the multi-class form of the sigmoid).
- **Randomness (stochastic boosting):** using only a random part of the rows for each tree (`subsample` below 1) usually reduces overfitting and speeds things up.
- **Big data:** scikit-learn's `HistGradientBoostingClassifier` and `HistGradientBoostingRegressor` bin the feature values into histograms first, which is much faster on large tables. XGBoost, LightGBM and CatBoost are popular libraries built on the same idea.

---

## 5. How good is the model? (evaluation)

The 6 flats only illustrate the formulas. A real evaluation needs held-out data.

**Regression: diabetes data** (442 patients, 25% held out, trees of depth 2, learning rate 0.1, early stopping with patience 20 and 20% of the training data as validation):

| Model | Test MSE | Test R² |
|---|---|---|
| Linear regression | 2848 | 0.485 |
| Random forest (300 trees) | 2908 | 0.474 |
| Gradient boosting (64 trees found by early stopping) | 2904 | 0.475 |

On this noisy dataset all three tie. Gradient boosting is **not automatically better**: with a nearly linear, noisy relationship the extra flexibility does not help, so the simple model is a fine choice.

**Classification: breast cancer data** (569 tumors, 143 held out):

| Model | Test accuracy | 5-fold CV accuracy |
|---|---|---|
| Decision tree (depth 3) | 0.944 | 0.919 |
| Random forest (300 trees) | 0.958 | 0.961 |
| Gradient boosting (100 trees, depth 2, learning rate 0.1) | 0.958 | 0.954 |

In cross-validation both ensembles beat the single tree (0.961 and 0.954 against 0.919). The forest and boosting are within noise of each other: one test tumor is $1/143 = 0.7\%$.

![[gb-06-models-and-rounds.png]]

Confusion matrix of the boosting model (benign is the positive class):

| | Predicted malignant | Predicted benign |
|---|---|---|
| **Actually malignant** | 49 (TN) | 4 (FP) |
| **Actually benign** | 2 (FN) | 88 (TP) |

| Metric | Value |
|---|---|
| Accuracy | 0.958 |
| Precision (benign) | 0.957 |
| Recall (benign) | 0.978 |
| F1 (benign) | 0.967 |

The most used measurements were `worst concave points` (importance 0.354), `worst radius` (0.233) and `worst perimeter` (0.135).

> [!note] Training accuracy hits 100% here, and test accuracy did not fall
> In the right panel the training accuracy reaches 1.0 after about 100 rounds, yet the test accuracy stays at about 0.96. For classification, accuracy only counts right or wrong, while the log-loss keeps shrinking. For regression (section 3, Step 9) the test **error** did rise. Judge overfitting with the loss on validation data, not with training accuracy.

---

## 6. Assumptions, limits and fixes

| Issue | What it means | Fix |
|---|---|---|
| **Overfitting with too many rounds** | Late trees fit noise | Early stopping, small learning rate, shallow trees, `subsample` below 1 |
| **Sensitive to outliers and noise** | With squared error, one wild target keeps producing large residuals that later trees try to fix | `huber` or `absolute_error` loss, clean the target |
| **Sequential training** | Tree $m$ needs the residuals of tree $m-1$, so trees cannot be built in parallel (inside one tree work can be) | Histogram-based versions, fewer rounds with a larger learning rate |
| **More settings to tune** | Rounds, learning rate, depth, subsampling | Fix a small learning rate, use early stopping, tune depth and `subsample` |
| **Cannot extrapolate** | The model is a sum of constant pieces, so it never predicts beyond the range it has seen (for a 200 m² flat it would still say 306.6) | Use a linear model or add trend features |
| **Hard to explain** | A few hundred trees cannot be read | Feature importance, partial dependence plots |
| **Imbalanced classes** | The rare class gets few corrections | Class weights (`sample_weight`), threshold choice, check precision and recall |
| **Needs enough data** | With six rows it can only memorize | Cross-validation, or a simpler model |

### Main settings (scikit-learn names)

| Setting | Meaning | Effect |
|---|---|---|
| `n_estimators` | the number of rounds $M$ | More fits better until it overfits. Use early stopping. |
| `learning_rate` | $\eta$ | Smaller is safer but needs more rounds. 0.05 to 0.1 is typical. |
| `max_depth` | depth of each tree | 1 to 5. Deeper means more interactions and more overfitting. |
| `subsample` | share of rows per tree | 0.5 to 1.0. Below 1 is stochastic boosting. |
| `max_features` | features considered per split | Fewer means more randomness. |
| `min_samples_leaf` | minimum rows per leaf | Larger means smoother. |
| `n_iter_no_change`, `validation_fraction` | early stopping | Stop when the validation loss stops improving. |
| `loss` | what is minimized | `squared_error`, `absolute_error`, `huber`, `quantile` (regression) |

### When to choose which model

```mermaid
flowchart TD
    Q1{"Is the pattern close to<br/>a straight line?"} -- yes --> LR["Linear / Logistic Regression ✓<br/>simple, readable, extrapolates"]
    Q1 -- no --> Q2{"Need a rule someone<br/>can read?"}
    Q2 -- yes --> DT["Small Decision Tree ✓"]
    Q2 -- no --> Q3{"Want an accurate model<br/>with little tuning?"}
    Q3 -- yes --> RF["Random Forest ✓"]
    Q3 -- no --> GB["Gradient Boosting ✓<br/>often the most accurate on table data,<br/>but needs tuning"]
```

---

## 7. Code

### From scratch (NumPy)

This reproduces the house example: a stump finder, the boosting loop and the prediction.

```python
import numpy as np

x = np.array([50, 60, 70, 80, 90, 100], dtype=float)      # size in m²
y = np.array([150, 170, 200, 300, 310, 340], dtype=float)  # price in k€

def fit_stump(x, r):
    """Best one-question tree for the residuals r: returns (threshold, left value, right value)."""
    best = None
    for t in (x[:-1] + x[1:]) / 2:                  # midpoints between neighbouring sizes
        left, right = r[x < t], r[x >= t]
        sse = ((left - left.mean()) ** 2).sum() + ((right - right.mean()) ** 2).sum()
        if best is None or sse < best[0]:
            best = (sse, t, left.mean(), right.mean())
    return best[1:]

def boost(x, y, rounds=3, lr=0.5):
    f0 = y.mean()                                   # Step 1: first guess
    pred = np.full(len(y), f0)
    trees = []
    for m in range(1, rounds + 1):
        residual = y - pred                         # Step 2: the mistakes
        t, lv, rv = fit_stump(x, residual)          # Step 3: a tiny tree fitted to the mistakes
        pred = pred + lr * np.where(x < t, lv, rv)  # Step 4: add a fraction of it
        trees.append((t, lv, rv))
        print(f"round {m}: split at {t:g}, left {lv:+.1f}, right {rv:+.1f}, "
              f"predictions {pred.round(1)}, MSE {((y - pred) ** 2).mean():.1f}")
    return f0, trees

def predict(size, f0, trees, lr=0.5):
    return f0 + lr * sum(lv if size < t else rv for t, lv, rv in trees)

f0, trees = boost(x, y)
print("start guess:", f0)
print("85 m²:", round(predict(85, f0, trees), 1), "k€")
print("70 m²:", round(predict(70, f0, trees), 1), "k€")
```

Output:

```
round 1: split at 75, left -71.7, right +71.7, predictions [209.2 209.2 209.2 280.8 280.8 280.8], MSE 1639.6
round 2: split at 75, left -35.8, right +35.8, predictions [191.2 191.2 191.2 298.8 298.8 298.8], MSE 676.6
round 3: split at 65, left -31.2, right +15.6, predictions [175.6 175.6 199.1 306.6 306.6 306.6], MSE 310.4
start guess: 245.0
85 m²: 306.6 k€
70 m²: 199.1 k€
```

### With scikit-learn

**The same flats** (three stumps, learning rate 0.5). The result matches the hand calculation:

```python
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor

x = np.array([[50], [60], [70], [80], [90], [100]])
y = np.array([150, 170, 200, 300, 310, 340])

gb = GradientBoostingRegressor(n_estimators=3, learning_rate=0.5, max_depth=1, random_state=0)
gb.fit(x, y)
print(gb.predict(x).round(1))        # [175.6 175.6 199.1 306.6 306.6 306.6]
print(gb.predict([[85]]).round(1))   # [306.6]
```

**The pass/fail example** (Step 8). The probabilities match the hand calculation:

```python
from sklearn.ensemble import GradientBoostingClassifier

hours = np.array([[1], [2], [3], [4], [5], [6]])
passed = np.array([0, 0, 1, 0, 1, 1])

clf = GradientBoostingClassifier(n_estimators=2, learning_rate=0.5, max_depth=1, random_state=0)
clf.fit(hours, passed)
print(clf.predict_proba(hours)[:, 1].round(3))   # [0.189 0.189 0.512 0.512 0.786 0.786]
```

**Regression with early stopping** (diabetes data):

```python
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

X, y = load_diabetes(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

gb = GradientBoostingRegressor(
    n_estimators=1000, learning_rate=0.1, max_depth=2,
    validation_fraction=0.2, n_iter_no_change=20, random_state=42)
gb.fit(X_train, y_train)
print("trees actually used:", gb.n_estimators_)          # 64

for name, model in [("linear regression", LinearRegression()),
                    ("random forest", RandomForestRegressor(n_estimators=300, random_state=42)),
                    ("gradient boosting", gb)]:
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    print(f"{name:18s} MSE {mean_squared_error(y_test, pred):7.0f}   R² {r2_score(y_test, pred):.3f}")
# linear regression  MSE    2848   R² 0.485
# random forest      MSE    2908   R² 0.474
# gradient boosting  MSE    2904   R² 0.475
```

**Classification and comparison** (breast cancer data):

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import confusion_matrix, classification_report

data = load_breast_cancer()
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.25, stratify=data.target, random_state=42)

models = {
    "decision tree (depth 3)": DecisionTreeClassifier(max_depth=3, random_state=42),
    "random forest (300 trees)": RandomForestClassifier(n_estimators=300, random_state=42),
    "gradient boosting (100 trees)": GradientBoostingClassifier(
        n_estimators=100, learning_rate=0.1, max_depth=2, random_state=42),
}
for name, m in models.items():
    m.fit(X_train, y_train)
    cv = cross_val_score(m, data.data, data.target, cv=5).mean()
    print(f"{name:30s} test {m.score(X_test, y_test):.3f}   5-fold CV {cv:.3f}")
# decision tree (depth 3)        test 0.944   5-fold CV 0.919
# random forest (300 trees)      test 0.958   5-fold CV 0.961
# gradient boosting (100 trees)  test 0.958   5-fold CV 0.954

gb = models["gradient boosting (100 trees)"]
print(confusion_matrix(y_test, gb.predict(X_test)))
# [[49  4]
#  [ 2 88]]
```

---

## 8. Common mistakes

> [!bug] Watch out for these
> 1. **Using too many rounds with a big learning rate.** The model memorizes the training data. Use a small learning rate and early stopping.
> 2. **Tuning the number of rounds on the test set.** Use a validation set or cross-validation, and keep the test set for the final check.
> 3. **Fitting the trees to the targets instead of the residuals.** Each new tree must predict the **mistakes**, not the prices.
> 4. **Forgetting the learning rate when predicting.** The prediction is $F_0 + \eta \sum h_m(x)$, not $F_0 + \sum h_m(x)$.
> 5. **Using deep trees.** Boosting wants weak trees. Deep trees overfit quickly.
> 6. **Expecting a boosted model to extrapolate.** It never predicts outside the range of what it saw.
> 7. **Using it on a very small dataset** and trusting a perfect training score.
> 8. **Reading training accuracy as the sign of overfitting** in classification. Look at validation loss.
> 9. **Assuming it always beats simpler models.** On the diabetes data, linear regression tied with it.
> 10. **Ignoring outliers** when using squared error. Try `huber` loss.
> 11. **Comparing models on one random split.** Use cross-validation, as the differences are often within noise.

---

## 9. Summary and cheat sheet

| Item | Value |
|---|---|
| Type | Supervised: regression and classification (ensemble, boosting) |
| Idea | Trees in sequence, each fitted to the current mistakes |
| First guess | $F_0$ = mean of $y$ (regression), log-odds of the classes (classification) |
| Residual (squared error) | $r = y - F_{m-1}(x)$ (the negative gradient) |
| Residual (classification) | $r = y - p$, with $p = 1/(1 + e^{-F})$ |
| Update | $F_m = F_{m-1} + \eta\, h_m(x)$ |
| Final model | $F_M(x) = F_0 + \eta \sum_{m=1}^{M} h_m(x)$ |
| Weak learner | A shallow tree (often a stump) |
| Stop | Early stopping on validation loss |
| Typical settings | learning rate 0.05 to 0.1, depth 1 to 5, `subsample` 0.5 to 1 |
| Strengths | Very accurate on table data, handles curves, jumps and interactions, no scaling |
| Weaknesses | Needs tuning, sequential, can overfit, hard to explain, cannot extrapolate |
| Compared with random forest | Forest: independent deep trees, vote. Boosting: dependent shallow trees, sum of corrections. |

**Key ideas to remember**
1. Start with a simple guess, then keep fixing the mistakes.
2. Each tree is fitted to the **residuals**, which are the negative gradient of the loss.
3. Add only a **fraction** (the learning rate) of each tree.
4. Every flat is changed by every tree, and a flat can move between groups from round to round.
5. More rounds lower the training error forever, but the validation error turns up. Stop early.
6. It is not magic: if the pattern is a straight line, [[Linear Regression]] is just as good and simpler.

> [!quote] Sources
> The definitions and settings follow the standard treatments in:
> - scikit-learn user guide, [Gradient Boosting](https://scikit-learn.org/stable/modules/ensemble.html#gradient-boosting)
> - Friedman, "Greedy Function Approximation: A Gradient Boosting Machine" (*Annals of Statistics*, 2001)
>
> The six-flat example and the pass/fail example are my own illustrations, computed with the code in section 7. The electricity data in section 1 is made up. The diabetes and tumor examples use the datasets bundled with scikit-learn.

---

## 10. Exercises

- [ ] Predict the price of a **95 m²** flat with the final model from Step 6.
- [ ] Redo Round 1 with a learning rate of **1.0**. What are the new predictions, and what is the MSE?
- [ ] Why does flat 70 move from 191.2 up to 199.1 in round 3?
- [ ] Compute the negative gradient of $\tfrac{1}{2}(y - F)^2$ for the flat with $y = 340$ and $F_0 = 245$. Compare it with the residual.
- [ ] In Step 8, show that $p = 0.269$ corresponds to $F = -1$ and that $p = 0.622$ corresponds to $F = 0.5$.
- [ ] What are the residuals for the pass/fail example at the start (every $p = 0.5$)?
- [ ] Which needs more trees to reach its best result, learning rate 0.1 or 0.5? Why?
- [ ] Why can a random forest train its trees in parallel but boosting cannot?
- [ ] Run the diabetes code with `max_depth` 1, 2, 3 and 5. Which depth gives the lowest test MSE, and is the difference clear-cut?
- [ ] Add `subsample=0.5` to the breast cancer boosting model. Does the 5-fold CV accuracy change?
- [ ] Compare boosting, [[Random Forest]] and [[Logistic Regression]] on the same split. Which is easiest to explain?

> [!success]- Answers
> 1. 95 is above 75 and above 65, so every tree answers "no": $245 + 0.5(71.7 + 35.8 + 15.6) = 306.6$ k€.
> 2. With $\eta = 1$: the left group gets $245 - 71.7 = 173.3$ and the right group $245 + 71.7 = 316.7$. The residuals are −23.3, −3.3, +26.7, −16.7, −6.7, +23.3, so the MSE is $(544.4 + 11.1 + 711.1 + 277.8 + 44.4 + 544.4)/6 \approx 355.6$ (compare 1639.6 with $\eta = 0.5$). A bigger step fits the six training flats faster. After 3 rounds the MSE is 177.0 and the 50 m² flat is predicted at exactly 150: the model has started to memorize.
> 3. In round 3 the stump groups 70 with 80, 90 and 100 (all have positive residuals), so 70 gets +7.8. It started round 3 at 191.2 (too low by 8.8), so the correction moves it up to 199.1, close to the true 200.
> 4. The slope is $F - y = 245 - 340 = -95$. The negative slope is $+95$, which equals the residual $y - F_0 = 340 - 245 = 95$.
> 5. $p = 1/(1 + e^{1}) = 0.269$ for $F = -1$, and $p = 1/(1 + e^{-0.5}) = 0.622$ for $F = 0.5$.
> 6. $y - p$ gives $-0.5, -0.5, +0.5, -0.5, +0.5, +0.5$.
> 7. Learning rate 0.1: each tree adds only a small correction, so it needs many more trees (the lowest test error was near round 32 against round 4 for 0.5). The small steps also make the curve flatter, so stopping a bit late costs less.
> 8. Tree $m$ is fitted to the residuals left by trees $1$ to $m-1$, so it cannot start before they are done. A forest's trees only need the (resampled) original data.
> 9. Run it yourself and compare. The differences are small on this noisy dataset, so a single split cannot settle it; use cross-validation.
> 10. Run it yourself. A fraction below 1 often reduces overfitting a little, but with 569 rows the change can be within noise.
> 11. Compare after running. Logistic regression is usually the easiest to explain, because it gives one weight per feature.
