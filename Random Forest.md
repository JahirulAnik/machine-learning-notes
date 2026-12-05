---
title: Random Forest
tags: [machine-learning, supervised-learning, classification, regression, ensemble, algorithm-06]
created: 2026-11-26
type: algorithm-note
prev: "[[Decision Tree]]"
next: "[[Gradient Boosting]]"
---

# Random Forest

> [!abstract] In one sentence
> A random forest builds **many decision trees**, each on a **different random sample of the rows** and allowed to look at only a **random subset of the features** at every split, then answers a new example by **majority vote** (classification) or **average** (regression). The randomness makes the trees different, and the vote cancels their individual mistakes.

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

A single [[Decision Tree]] has one big weakness. If we grow it until every leaf is pure, it **memorizes the training data, noise included**. Change a few rows and we can get a very different tree. This is called **high variance**: the model is unstable.

Pruning and `max_depth` help, but there is a better idea: **do not trust one tree, ask many trees and let them vote.**

| Single decision tree | Random forest |
|---|---|
| One tree, one opinion | Many trees, a vote |
| A few odd rows can change the whole tree | Odd rows only affect some trees, and the vote outvotes them |
| Easily overfits | Much more stable on new data |
| Easy to read | Hard to read (hundreds of trees) |

Here is the problem and the fix on the same data (two noisy classes, 200 training points). Each of the first two trees is fully grown on a **different random sample of the rows**, and they draw very different boundaries. The forest of 100 trees votes them into one steadier boundary, which scores higher on 3,000 new points.

![[rf-01-one-tree-vs-forest.png]]

### Why averaging helps (the key fact)

Suppose each tree's prediction has variance $\sigma^2$, and any two trees have correlation $\rho$. The variance of the average of $T$ trees is

$$\text{Var}(\text{average}) = \rho\,\sigma^2 + \frac{(1-\rho)\,\sigma^2}{T}$$

- The second term shrinks as we add trees.
- The first term is a **floor** that more trees cannot remove. The only way to lower it is to make the trees **less correlated**, which means making them **different**.

That is exactly what the two random tricks in this algorithm do. The picture shows the formula for $\sigma^2 = 1$: each curve is a different correlation $\rho$, and every curve flattens at its floor.

![[rf-04-variance-floor.png]]

> [!info] Type of problem
> **Supervised learning → classification or regression.** It is an **ensemble** method: a model made of many small models. The specific recipe (bootstrap sampling plus voting) is called **bagging**, and the random feature choice is what turns bagging of trees into a random forest.

---

## 2. Real-life example

**Problem:** you organize a weekly football game. You kept a diary of 6 past days:

| Day | Outlook | Humidity | Wind | Played |
|---|---|---|---|---|
| A | Sunny | High | Weak | No |
| B | Sunny | Normal | Weak | Yes |
| C | Overcast | High | Strong | Yes |
| D | Rain | High | Weak | Yes |
| E | Rain | Normal | Strong | No |
| F | Overcast | Normal | Weak | Yes |

Counting the labels: **4 Yes and 2 No**.

**Question:** tomorrow is **Sunny, Normal humidity, Weak wind**. Do we play?

Instead of asking one person, you ask three friends: **Ali, Ben and Chris**.

- Nobody remembers the past perfectly. **Each friend remembers a different set of days**, some of them twice and some not at all.
- Nobody pays attention to everything. **Each friend looks at only some of the factors.**

**Answer at the end:** Play, by a vote of 2 to 1.

> [!example] Same idea elsewhere
> A telecom predicts which customers will cancel from hundreds of usage columns. A bank flags fraudulent card payments among millions of transactions. A real-estate site predicts a house price from size, location and age. In each case one tree is too jumpy, and a forest of trees gives a stable answer.

> [!note] Why 6 days here, and 14 later?
> Six days keep every number small enough to compute by hand. In [[#7. Code]] we use the same 14-day table as the [[Decision Tree]] note. A real problem has thousands of rows. The method is identical.

---

## 3. Explanation step by step

### Overview

```mermaid
flowchart TD
    A(["Training data: n rows"]) --> B["For each of T trees"]
    B --> C["Draw n rows WITH replacement<br/>(bootstrap sample)"]
    C --> D["Grow a tree on that sample.<br/>At every node: pick m random features,<br/>split on the best of those m"]
    D --> E(["Keep the tree"])
    E --> F["New example"]
    F --> G["Every tree answers"]
    G --> H(["Majority vote (or average)"])
```

### Notation

| Symbol | Meaning | In our example |
|---|---|---|
| $n$ | number of training rows | 6 days |
| $p$ | number of features | 3 (Outlook, Humidity, Wind) |
| $T$ | number of trees | 3 (Ali, Ben, Chris) |
| $m$ | features allowed at each split | 2 |
| $H(S)$ | entropy (messiness) of a group of rows | 0.918 for 4 Yes and 2 No |
| $\text{Gain}$ | impurity before minus weighted impurity after a split | 0.316 for Ali's Wind split |

---

### Step 1: Bootstrap, so every tree gets different rows

For each tree, draw $n$ rows **with replacement**: pick a row at random, write it down, **put it back**, and repeat $n$ times. Some rows appear twice or more, and some do not appear at all.

In real life this is like **imperfect memory**. Each friend remembers some days strongly (counted twice) and forgets others:

| Friend | Remembers (rows drawn) | Never drawn |
|---|---|---|
| Ali | A, B, B, D, E, F | C |
| Ben | C, D, D, E, E, F | A, B |
| Chris | A, A, B, C, E, F | D |

A computer does this with a random-number generator. Nobody chooses the rows: chance does.

**How many rows are left out?** One draw misses a given row with probability $1 - \tfrac{1}{n}$. All $n$ draws miss it with probability

$$\left(1-\frac{1}{n}\right)^{n} \;\longrightarrow\; e^{-1} \approx 0.368$$

For $n = 6$ it is $(5/6)^6 = 0.335$, and for $n = 14$ it is $0.354$. So **about one third of the rows are missing from every tree's sample**. These are the **out-of-bag (OOB) rows**, and we use them for a free test in [[#5. How good is the model? (evaluation)]].

On the left, the three friends' samples from the table above (a grey box is a day that friend never drew). On the right, the chance that a row is left out for different $n$.

![[rf-02-bootstrap.png]]

---

### Step 2: Random features, so every tree asks different questions

At every node, a tree does **not** look at all $p$ features. It is given a random subset of $m$ of them and must pick the best question **among those only**.

| Friend | Allowed features |
|---|---|
| Ali | Outlook, Wind |
| Ben | Outlook, Humidity |
| Chris | Humidity, Wind |

A feature is allowed at a node with probability $m/p = 2/3$. Without this step, every tree would see the same strongest feature and look alike, and $\rho$ in the formula in [[#1. Why we need it]] would stay high.

> [!tip] Common values for $m$
> Classification: $m = \sqrt{p}$. Regression: $m = p/3$. Smaller $m$ gives more different (but individually weaker) trees.

---

### Step 3: Grow each tree with entropy and gain

Each tree uses the same rule as a [[Decision Tree]]. Entropy measures how mixed a group is (0 = pure, 1 = 50/50), and the best question is the one with the largest gain:

$$H(S) = -\sum_k p_k \log_2 p_k \qquad \text{Gain} = H(\text{before}) - \sum_v \frac{|S_v|}{|S|}\,H(S_v)$$

To keep this example short, every tree asks **one** question. A real tree keeps going until the groups are pure or a limit is reached.

**Ali** has days A, B, B, D, E, F: 4 Yes and 2 No, so $H = 0.918$.

| Question | Groups (Yes / No) | Weighted entropy after | Gain |
|---|---|---|---|
| **Wind** | Weak 4/1 (0.722), Strong 0/1 (0) | (5/6)(0.722) + (1/6)(0) = 0.602 | **0.316** |
| Outlook | Sunny 2/1 (0.918), Overcast 1/0 (0), Rain 1/1 (1.0) | (3/6)(0.918) + (1/6)(0) + (2/6)(1.0) = 0.792 | 0.126 |

Wind wins. **Ali's rule:** Weak means play, Strong means don't play. This rule is wrong on day A (Weak wind, not played), which is fine: one question is never perfect, and Ali's group is only *almost* pure (4 Yes and 1 No).

**Ben** has days C, D, D, E, E, F (4 Yes, 2 No, $H = 0.918$) and may use Outlook or Humidity.

| Question | Weighted entropy after | Gain |
|---|---|---|
| **Humidity** | High 3/0 (0), Normal 1/2 (0.918): (3/6)(0) + (3/6)(0.918) = 0.459 | **0.459** |
| Outlook | Overcast 2/0 (0), Rain 2/2 (1.0): (2/6)(0) + (4/6)(1.0) = 0.667 | 0.252 |

**Ben's rule:** High means play, Normal means don't play (the Normal group has 2 No and 1 Yes).

**Chris** has days A, A, B, C, E, F (3 Yes, 3 No, $H = 1.0$) and may use Humidity or Wind.

| Question | Gain |
|---|---|
| **Humidity** (High 1/2, Normal 2/1, both 0.918) | **0.082** |
| Wind (Weak 2/2, Strong 1/1, both 1.0) | 0 |

**Chris's rule:** High means don't play, Normal means play. This is a weak tree, but it still gets a vote.

---

### Step 4: Predict by voting

Tomorrow is **Sunny, Normal humidity, Weak wind**:

| Friend | Looks at | Answer |
|---|---|---|
| Ali | Wind = Weak | **Play** |
| Ben | Humidity = Normal | **Don't play** |
| Chris | Humidity = Normal | **Play** |

$$\text{Yes} = 2,\quad \text{No} = 1 \;\Rightarrow\; \textbf{Play}\ \ (\text{confidence } 2/3)$$

![[rf-03-three-friends-vote.png]]

Ben was misled by his odd memory, and the other two outvoted him. For **regression**, each tree returns a number and the forest returns the **average**.

> [!summary] The whole algorithm
> 1. Draw a bootstrap sample of the rows.
> 2. Grow a tree on it. At every node, choose the best split among $m$ random features.
> 3. Repeat for $T$ trees.
> 4. Classify by majority vote, or regress by averaging.

---

## 4. Many features and number types

- **Numeric features:** each tree tests thresholds such as "Temp > 25". The candidate thresholds are scored with the same entropy, Gini or variance formulas. No scaling is needed.
- **Text categories:** the algorithm itself handles categories (as above), but scikit-learn needs numbers, so encode them first (one-hot).
- **Regression:** a leaf holds the **average target** of its rows, and the splits reduce **variance** (squared error) instead of entropy. The forest averages the trees' numbers.
- **How many features per split ($m$):** $\sqrt{p}$ for classification and $p/3$ for regression are good starting points. $m = p$ removes the feature randomness (that is plain bagging).
- **Feature importance:** each time a feature is used in a split, note how much impurity it removed, weighted by the share of rows in that node. Sum this per feature over all trees and normalize. It tells you which features matter most.

---

## 5. How good is the model? (evaluation)

**Train/test split.** Hold out some rows, train on the rest, and measure accuracy (classification) or RMSE and $R^2$ (regression) on the held-out rows, as in the earlier notes.

**Out-of-bag (OOB) score.** About 36.8% of the rows are missing from each tree's bootstrap sample (see Step 1). For every row:

1. Collect the votes only from the trees that **did not** train on that row.
2. Take the majority as its OOB prediction.
3. Compare with the true label.

$$\text{OOB accuracy} = \frac{\text{rows whose OOB prediction is correct}}{\text{rows with at least one OOB vote}}$$

This is an honest test score with **no separate test set**, and it comes free with training. With $T$ trees, each row gets about $0.368\,T$ OOB votes.

**Effect of the number of trees.** The chart uses scikit-learn's breast-cancer data (569 rows), averaged over 10 random train/test splits. A single tree scores 0.925. The forest reaches about 0.96 after roughly 50 trees and then stays flat, and the OOB score follows the test score closely, so it is a good free substitute for a test set.

![[rf-05-more-trees.png]]

**Permutation importance.** Shuffle one feature's values and see how much the score drops. A big drop means the feature matters. This is more reliable than impurity-based importance when features have many unique values.

---

## 6. Assumptions, limits and fixes

| Issue | What it means | Fix |
|---|---|---|
| **Needs enough data** | With very few rows, the trees have little to learn and the forest has no advantage | Collect more rows, or use a simpler model |
| **Hard to explain** | You cannot read 200 trees | Use feature importance, or fit one tree for explanation |
| **Slower and larger** | $T$ trees cost $T$ times the memory and time | Fewer trees, `max_depth`, `n_jobs=-1` (parallel) |
| **Cannot extrapolate** | A regression forest never predicts beyond the target range it saw | Use a linear model or add trend features |
| **Biased importance** | Impurity importance favors features with many unique values | Use permutation importance |
| **Imbalanced classes** | The majority class dominates | `class_weight="balanced"`, resampling |
| **Correlated trees** | Trees too similar means the variance floor $\rho\sigma^2$ stays high | Lower `max_features` |

### Main settings (hyperparameters)

| Setting (scikit-learn) | Meaning | Effect |
|---|---|---|
| `n_estimators` | number of trees $T$ | More is better and never overfits by itself. It only costs time. 100 to 500 is typical. |
| `max_features` | $m$ | The most important knob. Smaller gives more diverse trees. |
| `max_depth`, `min_samples_leaf` | limit each tree | Smaller trees are faster and smoother |
| `bootstrap` | use bootstrap samples | Keep `True` (needed for OOB) |
| `oob_score` | compute the OOB score | Set `True` |

### When to choose a forest, and when a single tree

Ask: **does someone need to read the rule, or do I just need the best accuracy?**

| Choose a **Decision Tree** | Choose a **Random Forest** |
|---|---|
| A support flowchart agents can follow | Predicting which customers will cancel a subscription |
| Explaining a loan rejection with clear reasons | Detecting credit-card fraud among millions of payments |
| A small shop with 80 customers deciding who gets a coupon | Predicting house prices from many interacting features |
| Exploring a new dataset to see the main rules | Forecasting crop yield from noisy weather and soil data |

A common workflow: use one tree to **understand** the data, and a forest to **predict**.

> [!warning] A forest is not always better
> On tiny data it can be worse. On the 14-row football table, 7-fold cross-validation gave about 0.71 for a single tree and 0.57 for a forest (scikit-learn, `random_state=42`). With 14 rows the folds are tiny and the scores are noisy. The advantage of a forest appears on realistic data sizes.

---

## 7. Code

### From scratch (pure Python)

This builds a forest of 100 trees on the 14-day table, using entropy, bootstrap sampling and $m = 2$ random features at every split.

```python
import math, random
from collections import Counter

FEATURES = ["Outlook", "Temp", "Humidity", "Wind"]
ROWS = [
    ("Sunny","Hot","High","Weak","No"),      ("Sunny","Hot","High","Strong","No"),
    ("Overcast","Hot","High","Weak","Yes"),  ("Rain","Mild","High","Weak","Yes"),
    ("Rain","Cool","Normal","Weak","Yes"),   ("Rain","Cool","Normal","Strong","No"),
    ("Overcast","Cool","Normal","Strong","Yes"), ("Sunny","Mild","High","Weak","No"),
    ("Sunny","Cool","Normal","Weak","Yes"),  ("Rain","Mild","Normal","Weak","Yes"),
    ("Sunny","Mild","Normal","Strong","Yes"),("Overcast","Mild","High","Strong","Yes"),
    ("Overcast","Hot","Normal","Weak","Yes"),("Rain","Mild","High","Strong","No"),
]

def entropy(rows):
    n = len(rows)
    counts = Counter(r[-1] for r in rows)
    return -sum(c / n * math.log2(c / n) for c in counts.values())

def gain(rows, f):
    groups = {}
    for r in rows:
        groups.setdefault(r[f], []).append(r)
    after = sum(len(g) / len(rows) * entropy(g) for g in groups.values())
    return entropy(rows) - after

def majority(rows):
    return Counter(r[-1] for r in rows).most_common(1)[0][0]

def build_tree(rows, features, m, rng, depth=0, max_depth=3):
    labels = {r[-1] for r in rows}
    if len(labels) == 1 or not features or depth == max_depth:
        return majority(rows)                                  # leaf
    candidates = rng.sample(features, min(m, len(features)))   # random subset of m features
    best = max(candidates, key=lambda f: gain(rows, f))
    if gain(rows, best) == 0:
        return majority(rows)
    node = {"feature": best, "default": majority(rows), "children": {}}
    for v in {r[best] for r in rows}:
        subset = [r for r in rows if r[best] == v]
        node["children"][v] = build_tree(subset, [f for f in features if f != best],
                                         m, rng, depth + 1, max_depth)
    return node

def predict_tree(tree, row):
    while isinstance(tree, dict):
        tree = tree["children"].get(row[tree["feature"]], tree["default"])
    return tree

def fit_forest(rows, n_trees=100, m=2, seed=0):
    rng = random.Random(seed)
    forest = []
    for _ in range(n_trees):
        idx = [rng.randrange(len(rows)) for _ in rows]          # bootstrap: n draws WITH replacement
        sample = [rows[i] for i in idx]
        forest.append({"tree": build_tree(sample, list(range(4)), m, rng), "in_bag": set(idx)})
    return forest

def predict_forest(forest, row, skip=None):
    votes = [predict_tree(t["tree"], row) for t in forest if skip is None or skip not in t["in_bag"]]
    return Counter(votes).most_common(1)[0][0] if votes else None

forest = fit_forest(ROWS, n_trees=100, m=2, seed=0)

new_day = ("Sunny", "Mild", "Normal", "Strong")
votes = Counter(predict_tree(t["tree"], new_day) for t in forest)
print("votes:", dict(votes), "->", predict_forest(forest, new_day))

# out-of-bag accuracy: each row is judged only by trees that never saw it
pairs = [(predict_forest(forest, r, skip=i), r[-1]) for i, r in enumerate(ROWS)]
pairs = [(p, y) for p, y in pairs if p is not None]
print("OOB accuracy: %d/%d = %.3f" % (sum(p == y for p, y in pairs), len(pairs),
      sum(p == y for p, y in pairs) / len(pairs)))
```

Output of this run:

```
votes: {'Yes': 83, 'No': 17} -> Yes
OOB accuracy: 8/14 = 0.571
```

83 of 100 trees say **Yes** for the new day (Sunny, Mild, Normal, Strong), which agrees with the single tree from the [[Decision Tree]] note. The OOB accuracy is only 57% because 14 rows are far too few to learn from.

### With scikit-learn

```python
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

df = pd.DataFrame(
    [("Sunny","Hot","High","Weak","No"),("Sunny","Hot","High","Strong","No"),
     ("Overcast","Hot","High","Weak","Yes"),("Rain","Mild","High","Weak","Yes"),
     ("Rain","Cool","Normal","Weak","Yes"),("Rain","Cool","Normal","Strong","No"),
     ("Overcast","Cool","Normal","Strong","Yes"),("Sunny","Mild","High","Weak","No"),
     ("Sunny","Cool","Normal","Weak","Yes"),("Rain","Mild","Normal","Weak","Yes"),
     ("Sunny","Mild","Normal","Strong","Yes"),("Overcast","Mild","High","Strong","Yes"),
     ("Overcast","Hot","Normal","Weak","Yes"),("Rain","Mild","High","Strong","No")],
    columns=["Outlook","Temp","Humidity","Wind","Played"])

X = pd.get_dummies(df.drop(columns="Played"))      # one-hot encode the text columns
y = df["Played"]

rf = RandomForestClassifier(n_estimators=200, max_features="sqrt",
                            oob_score=True, random_state=42)
rf.fit(X, y)
print("OOB score:", round(rf.oob_score_, 3))

new = pd.get_dummies(pd.DataFrame([{"Outlook":"Sunny","Temp":"Mild","Humidity":"Normal","Wind":"Strong"}]))
new = new.reindex(columns=X.columns, fill_value=0)
print("prediction:", rf.predict(new)[0], dict(zip(rf.classes_, rf.predict_proba(new)[0].round(2).tolist())))

imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
print(imp.round(3).head(5))
```

Output:

```
OOB score: 0.571
prediction: Yes {'No': 0.19, 'Yes': 0.81}
Outlook_Overcast    0.194
Outlook_Sunny       0.155
Humidity_High       0.138
Wind_Weak           0.103
Humidity_Normal     0.102
```

`predict_proba` is the share of trees voting for each class (averaged over the trees' leaf probabilities). The importance list agrees with the single tree: **Outlook** matters most.

![[rf-06-feature-importance.png]]

---

## 8. Common mistakes

1. **Using too few trees.** With 5 or 10 trees the vote is still noisy. Start with 100 to 500.
2. **Thinking more trees cause overfitting.** They do not. More trees only reduce variance, up to the floor $\rho\sigma^2$.
3. **Forgetting to encode text categories** before using scikit-learn.
4. **Trusting impurity importance blindly.** It favors features with many unique values (like an ID column). Check permutation importance.
5. **Scoring on the training rows.** A forest scores close to 100% on data it has seen. Use the OOB score or a test set.
6. **Expecting a forest on tiny data to beat a tree.** It needs enough rows.
7. **Expecting readable rules.** If you must explain each decision, use a single [[Decision Tree]] or add explanation tools.
8. **Letting every tree see every feature** (`max_features=None`). Then the trees look alike and the vote helps much less.

---

## 9. Summary and cheat sheet

| Item | Value |
|---|---|
| Type | Supervised: classification and regression (ensemble) |
| Idea | Many random trees, then vote or average |
| Randomness 1 | Bootstrap: $n$ rows drawn with replacement for each tree |
| Randomness 2 | $m$ random features considered at every split |
| Tree growing | Same as [[Decision Tree]] (entropy, Gini or variance), usually fully grown |
| Prediction | Classification: majority vote. Regression: average |
| Variance of the average | $\rho\sigma^2 + (1-\rho)\sigma^2/T$ |
| Rows missing from one bootstrap sample | $(1-1/n)^n \approx 36.8\%$ |
| $m$ (start values) | $\sqrt{p}$ for classification, $p/3$ for regression |
| Free test | Out-of-bag (OOB) score |
| Strengths | Accurate, stable, no scaling, few settings |
| Weaknesses | Hard to read, bigger and slower, needs enough data |
| Next step | [[Gradient Boosting]] (trees built one after another, each fixing the last one's errors) |

---

## 10. Exercises

1. A dataset has $n = 10$ rows. What is the probability that a given row is **not** in one bootstrap sample?
2. You have $p = 9$ features and use $m = \sqrt{p}$. What is the probability that a particular feature is allowed at a given node?
3. Trees have variance $\sigma^2 = 1$ and pairwise correlation $\rho = 0.5$. What is the variance of the average of $T = 100$ trees? What if $\rho = 0.2$?
4. Five independent trees are each correct 70% of the time. What is the chance the majority vote is correct?
5. Why does adding more trees never make a forest overfit, but making each tree deeper can?
6. A regression forest has three trees predicting 20, 22 and 30 for a house price (in thousands). What does the forest predict?
7. Use the 6-day table in [[#2. Real-life example]]. Suppose a fourth friend, Dana, remembers D, D, E, F, F, B and may use Outlook and Wind. Which question does she choose, and what does she say for the Sunny, Normal, Weak day? (Compute the gains.)

> [!success]- Answers
> 1. $(0.9)^{10} = 0.349$, about 35%.
> 2. $m/p = 3/9 = 1/3$.
> 3. $0.5 + 0.5/100 = 0.505$. With $\rho = 0.2$: $0.2 + 0.8/100 = 0.208$. Less correlated trees give a much lower floor.
> 4. $\binom{5}{3}0.7^3 0.3^2 + \binom{5}{4}0.7^4 0.3 + 0.7^5 = 0.309 + 0.360 + 0.168 = 0.837$, about 84%.
> 5. More trees reduce the variance term $(1-\rho)\sigma^2/T$ and cannot increase the bias or the floor. A deeper tree can memorize noise, which raises its own variance.
> 6. The average: $(20 + 22 + 30)/3 = 24$.
> 7. Dana's rows: D (Rain, High, Weak, Yes) twice, E (Rain, Normal, Strong, No), F (Overcast, Normal, Weak, Yes) twice, B (Sunny, Normal, Weak, Yes). That is 5 Yes and 1 No, so $H = 0.650$. Outlook: Rain has D, D, E (2/1, 0.918), Overcast has F, F (2/0, 0), Sunny has B (1/0, 0), so the weighted entropy is (3/6)(0.918) = 0.459 and the gain is 0.191. Wind: Weak has D, D, F, F, B (5/0, 0), Strong has E (0/1, 0), so the weighted entropy is 0 and the gain is **0.650**. She chooses **Wind**: Weak means play, Strong means don't play. For the Sunny, Normal, Weak day she says **Play**.
