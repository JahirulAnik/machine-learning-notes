---
title: Decision Tree
tags: [machine-learning, supervised-learning, classification, regression, algorithm-05]
created: 2026-11-26
type: algorithm-note
prev: "[[Naive Bayes]]"
next: "[[Random Forest]]"
---

# Decision Tree

> [!abstract] In one sentence
> A decision tree answers a new example with a chain of yes/no questions about its features. It **learns** the chain from data: at every step it picks the question that makes the answer groups as **pure** as possible (measured by **entropy** or **Gini impurity**), splits the data, and repeats on each group until the groups are pure or a limit is reached.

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

Many real decisions are **rules**, not smooth curves:
- "If it is sunny **and** humidity is high, don't play."
- "If income is high **and** there are no earlier defaults, approve the loan."
- "If the tumor radius is above a threshold **and** the surface is irregular, flag it."

The algorithms we already know handle this badly:

| Algorithm | Problem with rule-like data |
|---|---|
| [[Linear Regression]] | One straight line cannot express "this feature only matters when that one is high" |
| [[Logistic Regression]] | One smooth boundary, and the features usually need scaling and encoding |
| [[K-Nearest Neighbors]] | Must store all the data, and gives no readable reason for an answer |
| [[Naive Bayes]] | Assumes features are independent, so it cannot capture "A matters only when B" |

A decision tree learns the **if-then rules directly from the data**. It:
- handles **combinations** of conditions (interactions) naturally,
- needs **no feature scaling**,
- works for **classification and regression**,
- can be **read and explained**: you can follow the path to see why it decided as it did.

> [!info] Type of problem
> **Supervised learning → classification or regression.** We have labeled examples. The tree learns a set of rules that splits the feature space into boxes, and each box ends in a prediction (a class, or an average value).

---

## 2. Real-life example

**Problem:** decide whether to play football outside, from the weather. Data from 14 past days (adapted from the classic "play tennis" teaching example):

| Day | Outlook | Temp | Humidity | Wind | Played |
|---|---|---|---|---|---|
| D1 | Sunny | Hot | High | Weak | No |
| D2 | Sunny | Hot | High | Strong | No |
| D3 | Overcast | Hot | High | Weak | Yes |
| D4 | Rain | Mild | High | Weak | Yes |
| D5 | Rain | Cool | Normal | Weak | Yes |
| D6 | Rain | Cool | Normal | Strong | No |
| D7 | Overcast | Cool | Normal | Strong | Yes |
| D8 | Sunny | Mild | High | Weak | No |
| D9 | Sunny | Cool | Normal | Weak | Yes |
| D10 | Rain | Mild | Normal | Weak | Yes |
| D11 | Sunny | Mild | Normal | Strong | Yes |
| D12 | Overcast | Mild | High | Strong | Yes |
| D13 | Overcast | Hot | Normal | Weak | Yes |
| D14 | Rain | Mild | High | Strong | No |

Counting the labels: **9 Yes and 5 No**.

**Question:** a new day is **Sunny, Mild, Normal humidity, Strong wind**. Do we play?
**Answer at the end:** Yes, by following two questions: Outlook, then Humidity.

> [!example] Same idea elsewhere
> A bank approves or rejects a loan from income, history and age. A hospital triages patients from symptoms and vital signs. A shop predicts the price of a used car from its age and mileage (a regression tree). In each case the model is a chain of questions.

> [!note] Why 14 days?
> A real problem has thousands of rows. We keep 14 so every number can be calculated by hand. The method is identical.

---

## 3. Explanation step by step

### Overview

```mermaid
flowchart TD
    A(["Rows at this node"]) --> B{"All rows have the<br/>same label?"}
    B -- yes --> L1(["Leaf: that label"])
    B -- no --> C{"Features left or<br/>limit reached?"}
    C -- "none left / limit" --> L2(["Leaf: majority label"])
    C -- ok --> D["For every feature:<br/>split, then compute the gain"]
    D --> E["Pick the feature with<br/>the largest gain"]
    E --> F["One branch per value"]
    F --> G["Repeat on each branch<br/>with its own rows"]
```

### Notation

| Symbol | Meaning | In our example |
|---|---|---|
| $S$ | the set of rows at a node | all 14 days at the root |
| $p_k$ | share of class $k$ in $S$ | $p_{\text{Yes}} = 9/14$, $p_{\text{No}} = 5/14$ |
| $H(S)$ | entropy of $S$ | 0.940 at the root |
| $G(S)$ | Gini impurity of $S$ | 0.459 at the root |
| $S_v$ | rows of $S$ whose feature $A$ has value $v$ | Sunny days: $S_{\text{Sunny}}$ (5 rows) |
| $\text{Gain}(S, A)$ | impurity before minus weighted impurity after splitting on $A$ | 0.247 for Outlook |

---

### Step 1 — Impurity: how mixed is a group?

A group where every row has the same label is **pure** (easy to predict). A 50/50 group is a coin flip. The tree needs a number for "how mixed", so it can compare questions. Two common choices.

**Entropy** is the average *surprise* of picking a row and learning its label. The surprise of an outcome with probability $p$ is $-\log_2 p$ bits (certain = 0 bits, a fair coin flip = 1 bit, rarer = more):

$$H(S) = -\sum_{k} p_k \log_2 p_k$$

**Gini impurity** is the probability that two rows picked at random (with replacement) have **different** labels:

$$G(S) = 1 - \sum_{k} p_k^2$$

| Group (Yes / No) | Entropy | Gini |
|---|---|---|
| 4 / 0 (pure) | 0 | 0 |
| 3 / 1 | 0.811 | 0.375 |
| 2 / 1 | 0.918 | 0.444 |
| 2 / 3 | 0.971 | 0.480 |
| 1 / 1 (coin flip) | **1.000** | **0.500** |

Both are **0 for pure** groups and **largest at 50/50** (maximum 1 for entropy, 0.5 for Gini, with two classes). With three equal classes the entropy maximum is $\log_2 3 = 1.585$.

The curves show both measures for two classes. The root (9 Yes / 5 No) sits near the top of each curve, because it is quite mixed.

![[dt-01-impurity-curves.png]]

**The root, by hand** (9 Yes, 5 No):

$$H = -\tfrac{9}{14}\log_2\tfrac{9}{14} - \tfrac{5}{14}\log_2\tfrac{5}{14} = 0.4098 + 0.5305 = \mathbf{0.940}$$

$$G = 1 - \left(\tfrac{9}{14}\right)^2 - \left(\tfrac{5}{14}\right)^2 = 1 - \tfrac{106}{196} = \tfrac{90}{196} = \mathbf{0.459}$$

> [!tip] Logarithms without a calculator
> Memorize $\log_2 3 = 1.585$, $\log_2 5 = 2.322$, $\log_2 7 = 2.807$ (and $\log_2 2 = 1$). Then use $\log_2(ab) = \log_2 a + \log_2 b$ and $\log_2(a/b) = \log_2 a - \log_2 b$.
> Example: $\log_2\tfrac{9}{14} = 2(1.585) - (1 + 2.807) = -0.637$.
> In Python: `math.log2(x)`. Gini needs only fractions, so it is the easiest to do on paper.

---

### Step 2 — Gain: how much does a question help?

Split the rows $S$ by feature $A$ into groups $S_v$. The impurity **after** the split is the average impurity of the groups, **weighted by group size** (a big group counts more than a tiny one):

$$\text{Gain}(S, A) = H(S) - \sum_{v} \frac{|S_v|}{|S|}\, H(S_v)$$

A gain of 0 means the question taught us nothing. A gain equal to $H(S)$ means every group became pure. With entropy, this is called **information gain**. With Gini, call it the **Gini drop**.

---

### Step 3 — The root: score every question

Impurity before: $H = 0.940$.

| Question | Groups (Yes / No) | Weighted entropy after | Gain |
|---|---|---|---|
| **Outlook** | Sunny 2/3 (0.971), Overcast 4/0 (0), Rain 3/2 (0.971) | $\tfrac{5}{14}(0.971) + \tfrac{4}{14}(0) + \tfrac{5}{14}(0.971) = 0.694$ | **0.247** |
| Humidity | High 3/4 (0.985), Normal 6/1 (0.592) | $\tfrac{7}{14}(0.985) + \tfrac{7}{14}(0.592) = 0.789$ | 0.152 |
| Wind | Weak 6/2 (0.811), Strong 3/3 (1.0) | $\tfrac{8}{14}(0.811) + \tfrac{6}{14}(1.0) = 0.892$ | 0.048 |
| Temperature | Hot 2/2 (1.0), Mild 4/2 (0.918), Cool 3/1 (0.811) | $\tfrac{4}{14}(1.0) + \tfrac{6}{14}(0.918) + \tfrac{4}{14}(0.811) = 0.911$ | 0.029 |

The largest gain is **Outlook**, so it becomes the root question.

![[dt-02-root-gains.png]]

> [!check] Same winner with Gini
> Gini before: $0.459$. Drops: Outlook **0.116**, Humidity 0.092, Wind 0.031, Temperature 0.019. Entropy and Gini rank the questions in the same order here.
> Outlook after: $\tfrac{5}{14}(0.48) + 0 + \tfrac{5}{14}(0.48) = \tfrac{12}{35} = 0.343$, so the drop is $\tfrac{45}{98} - \tfrac{12}{35} = \tfrac{57}{490} = 0.116$.

> [!note] Why Outlook wins
> Outlook creates one **perfectly pure** group (Overcast: 4 Yes, 0 No). Wind's Strong group is a 3/3 coin flip, which barely helps. A good question makes groups that are lopsided, ideally all one label.

---

### Step 4 — Recurse: Overcast

Overcast = D3, D7, D12, D13: all Yes. The group is pure, so we stop. **Leaf = Yes.**

---

### Step 5 — Recurse: the Sunny branch

Rows: D1, D2, D8, D9, D11 (2 Yes, 3 No). Impurity before: $H = 0.971$. Outlook is already used on this path, so we score the other three:

| Question | Groups (Yes / No) | Weighted entropy after | Gain |
|---|---|---|---|
| **Humidity** | High 0/3 (0), Normal 2/0 (0) | 0 | **0.971** |
| Temperature | Hot 0/2 (0), Mild 1/1 (1.0), Cool 1/0 (0) | $\tfrac{2}{5}(1.0) = 0.400$ | 0.571 |
| Wind | Weak 1/2 (0.918), Strong 1/1 (1.0) | $\tfrac{3}{5}(0.918) + \tfrac{2}{5}(1.0) = 0.951$ | 0.020 |

Humidity wins, and **both children are pure**: High → **No**, Normal → **Yes**. Temperature and Wind were tested and simply lost.

---

### Step 6 — Recurse: the Rain branch

Rows: D4, D5, D6, D10, D14 (3 Yes, 2 No). Impurity before: $H = 0.971$.

| Question | Groups (Yes / No) | Weighted entropy after | Gain |
|---|---|---|---|
| **Wind** | Weak 3/0 (0), Strong 0/2 (0) | 0 | **0.971** |
| Humidity | High 1/1 (1.0), Normal 2/1 (0.918) | $\tfrac{2}{5}(1.0) + \tfrac{3}{5}(0.918) = 0.951$ | 0.020 |
| Temperature | Mild 2/1 (0.918), Cool 1/1 (1.0) | $\tfrac{3}{5}(0.918) + \tfrac{2}{5}(1.0) = 0.951$ | 0.020 |

Wind wins, and both children are pure: Weak → **Yes**, Strong → **No**.

> [!important] Every node recomputes its own gains
> Wind was only 3rd at the root (0.048) but is the **best** question in the Rain branch (0.971). Humidity was 2nd at the root but nearly useless under Rain (0.020). Each node looks only at **its own rows**, so a feature can be useless in one branch and the key question in another.

---

### Step 7 — The finished tree

```mermaid
flowchart TD
    R{"Outlook?"} -- Overcast --> Y1(["Yes · 4 days"])
    R -- Sunny --> S{"Humidity?"}
    R -- Rain --> W{"Wind?"}
    S -- High --> N1(["No · 3 days"])
    S -- Normal --> Y2(["Yes · 2 days"])
    W -- Weak --> Y3(["Yes · 3 days"])
    W -- Strong --> N2(["No · 2 days"])
```

As text:

```
Outlook?
├── Overcast → Yes
├── Sunny → Humidity?
│     ├── High   → No
│     └── Normal → Yes
└── Rain → Wind?
      ├── Weak   → Yes
      └── Strong → No
```

The same tree, drawn with the entropy at each question and the number of training days in each leaf:

![[dt-03-finished-tree.png]]

**Check on the training data:** D1 No ✓, D2 No ✓, D3 Yes ✓, D4 Yes ✓, D5 Yes ✓, D6 No ✓, D7 Yes ✓, D8 No ✓, D9 Yes ✓, D10 Yes ✓, D11 Yes ✓, D12 Yes ✓, D13 Yes ✓, D14 No ✓. **14 of 14 correct.**

> [!warning] 14 of 14 is a warning sign
> Getting every training row right is easy when the tree can keep splitting. On real, noisy data a fully grown tree memorizes the noise (see section 6).

---

### Step 8 — Predict a new day

New day: **Sunny, Mild, Normal humidity, Strong wind**.
1. Outlook = Sunny → go to the Humidity question.
2. Humidity = Normal → the leaf says **Yes**.

Temperature and Wind were never asked. A leaf predicts the **majority label** of its training rows (for a pure leaf, that is simply its label).

---

### Step 9 — The stopping rules

The recursion stops in one of three ways:
1. **The node is pure** (all rows have the same label), as at Overcast.
2. **No feature is left** (or the best gain is 0), so the leaf predicts the majority label.
3. **A limit is reached**, such as `max_depth`, `min_samples_leaf` or `min_impurity_decrease`. Limits are how you keep a tree from overfitting.

> [!example] When the tree has to go deeper
> Suppose a new Sunny day D15 (Humidity Normal, Wind Strong) was **No**. Then the Sunny/Normal group would be mixed (D9 Yes with Weak wind, D15 No with Strong wind), so the algorithm asks one more question there. Wind, useless one level up, separates them perfectly (Weak → Yes, Strong → No). Humidity alone was no longer enough.

---

### Step 10 — Features with more than two values

Outlook has three values, so our tree made three branches (a **multiway split**, as in ID3 and C4.5). Many libraries, including scikit-learn (CART), only ask **yes/no** questions (**binary splits**). With $k$ values there are $2^{k-1} - 1$ ways to divide them into two sides (3 ways for 3 values).

Example, Sunny branch with a third Humidity value (High: D1, D2, D8 = No; Normal: D9 = Yes; Low: D11 = Yes). Entropy before: 0.971.

| Question | Weighted entropy after | Gain |
|---|---|---|
| three-way split (High / Normal / Low) | 0 | **0.971** |
| High vs {Normal, Low} | 0 | **0.971** |
| Normal vs {High, Low} (right group 1 Yes / 3 No = 0.811) | $\tfrac{4}{5}(0.811) = 0.649$ | 0.322 |
| Low vs {High, Normal} | $\tfrac{4}{5}(0.811) = 0.649$ | 0.322 |

Both styles end with the same pure groups. Two things to know:
- **A multiway split never has a lower gain than a binary grouping of the same values**, because it is a finer split. So a feature with **many** values (for example a customer ID) can look perfect while being useless. C4.5 corrects this with the **gain ratio**, and binary splits reduce the problem.
- A binary tree can reproduce a multiway split in two steps ("Is it High?", then "Is it Normal?").

---

## 4. Many features and number types

### Many features

At every node the algorithm scores **every** feature and keeps the best, so the rule is the same however many features there are. A balanced tree costs about $O(n \cdot N \log N)$ to build ($n$ features, $N$ rows) and $O(\log N)$ to predict.

### Numeric features: thresholds

A number like humidity in % has no "values" to branch on. The tree asks **"Is humidity ≤ t?"** and tries the midpoints between neighbouring sorted values where the label changes.

Example: 7 days, humidity in % and the label (4 Yes, 3 No, entropy before $= 0.985$).

| Humidity | 65 | 70 | 72 | 75 | 80 | 85 | 90 |
|---|---|---|---|---|---|---|---|
| Played | Yes | Yes | Yes | No | Yes | No | No |

The label changes between 72|75, 75|80 and 80|85, so the candidates are 73.5, 77.5 and 82.5:

| Threshold | Left (Yes / No) | Right (Yes / No) | Weighted entropy after | Gain | Gini drop |
|---|---|---|---|---|---|
| **≤ 73.5** | 3/0 (0) | 1/3 (0.811) | $\tfrac{4}{7}(0.811) = 0.464$ | **0.522** | **0.276** |
| ≤ 77.5 | 3/1 (0.811) | 1/2 (0.918) | $\tfrac{4}{7}(0.811) + \tfrac{3}{7}(0.918) = 0.857$ | 0.128 | 0.085 |
| ≤ 82.5 | 4/1 (0.722) | 0/2 (0) | $\tfrac{5}{7}(0.722) = 0.516$ | 0.470 | 0.261 |

The best question is **Humidity ≤ 73.5**. A numeric feature can be asked **again** deeper in the tree with a different threshold.

### Categorical features

scikit-learn's classic trees need numbers, so encode categories first (for example one-hot: "Outlook = Sunny" becomes a 0/1 column). See the code in section 7 for what that does to the tree.

### Regression trees

For a **number** target, the leaf predicts the **mean** of its rows, and a split is scored by how much it reduces the **variance** (MSE), instead of entropy.

Example: targets 10, 12, 30, 32 (mean 21, variance $\tfrac{404}{4} = 101$). Splitting between 12 and 30 gives left $\{10, 12\}$ (mean 11, variance 1) and right $\{30, 32\}$ (mean 31, variance 1):

$$\text{reduction} = 101 - \left(\tfrac{2}{4}(1) + \tfrac{2}{4}(1)\right) = \mathbf{100}$$

---

## 5. How good is the model? (evaluation)

The 14 days only illustrate the formulas. For a real evaluation we need **held-out data**. Example: the Breast Cancer Wisconsin dataset in scikit-learn (569 tumors, 30 measurements each). We keep 25% (143 tumors: 90 benign, 53 malignant) as a test set and fit the tree on the other 426 (code in section 7).

**Depth versus accuracy** (the same split every time):

| `max_depth` | Actual depth | Leaves | Train accuracy | Test accuracy |
|---|---|---|---|---|
| 1 | 1 | 2 | 0.923 | 0.923 |
| 2 | 2 | 4 | 0.958 | 0.909 |
| 3 | 3 | 7 | 0.977 | **0.944** |
| 4 | 4 | 11 | 0.988 | **0.944** |
| 5 | 5 | 15 | 0.995 | 0.937 |
| 6 | 6 | 17 | 0.998 | 0.937 |
| none | 7 | 18 | **1.000** | 0.923 |

The unlimited tree is perfect on the data it has seen (1.000) but **worse on new data** (0.923). That gap is **overfitting**. Training accuracy only goes up with depth, while test accuracy peaks around depth 3 to 4.

For `max_depth=3`, taking "benign" as the positive class:

| | Predicted malignant | Predicted benign |
|---|---|---|
| **Actually malignant** | 48 (TN) | 5 (FP) |
| **Actually benign** | 3 (FN) | 87 (TP) |

| Metric | Formula | Value |
|---|---|---|
| Accuracy | $(TP + TN)/n$ | 0.944 |
| Precision | $TP/(TP + FP)$ | 0.946 |
| Recall | $TP/(TP + FN)$ | 0.967 |
| F1 | $2PR/(P + R)$ | 0.956 |

> [!warning] Small test sets are noisy
> One test tumor is $1/143 = 0.7\%$, so differences of one or two tumors in the table above are within noise. With 5-fold cross-validation, the depth-3 tree scores about **0.919** and the unlimited tree about **0.917**, which is nearly the same. Use cross-validation, not a single split, before you trust a choice of depth.

The depth-3 tree also tells us which measurements it used: `worst radius` (importance 0.758), `worst concave points` (0.127) and `texture error` (0.050).

---

## 6. Assumptions, limits and fixes

### Assumptions
- The target can be predicted by splitting the **feature space into boxes** with axis-aligned cuts ("feature ≤ t").
- Training examples are independent, and new data looks like the training data.
- Nothing needs to be linear, normal or scaled. This is a strength of trees.

### Limit 1 — Overfitting
A tree grown until every leaf is pure memorizes noise (section 5: train 1.000, test 0.923).
**Fixes:** `max_depth`, `min_samples_leaf`, `min_impurity_decrease`, **cost-complexity pruning** (`ccp_alpha`), and choosing these by cross-validation.

On noisy two-class data (200 training points), a tree limited to depth 1 is too simple, depth 3 is balanced, and a tree with no limit scores 1.00 on the training points but does worse on 3,000 new points:

![[dt-04-overfitting.png]]

### Limit 2 — Instability
A small change in the data (one row) can change the first split and so the whole tree.
**Fix:** average many trees (**Random Forest**, bagging) or build them in sequence (**gradient boosting**).

### Limit 3 — The greedy search
Each node picks the best question **for itself** and never looks ahead, so the final tree is not guaranteed to be the best possible one.

### Limit 4 — Axis-aligned boundaries
A tree can only cut parallel to the axes. A diagonal boundary needs many small steps.
**Fix:** add a combined feature (for example the sum or ratio of two features), or use a model with oblique boundaries.

Here the true boundary is the diagonal line $x + y = 1$. A tree approximates it with steps and needs more depth to get close:

![[dt-05-axis-aligned.png]]

### Limit 5 — Many-valued categories
A column like an ID gets the highest gain without being useful (see Step 10). Drop such columns, or use a gain ratio.

### Limit 6 — Regression trees cannot extrapolate
A regression tree predicts averages of the training targets, so it never predicts above the largest or below the smallest value it saw.

### Limit 7 — Imbalanced classes
A majority-class leaf can hide a rare class. Check precision and recall, and consider `class_weight="balanced"`.

### When to use it

```mermaid
flowchart TD
    Q1{"Need a model you can<br/>read and explain?"} -- yes --> DT["Decision Tree ✓<br/>keep it shallow"]
    Q1 -- no --> Q2{"Need the best accuracy<br/>on table data?"}
    Q2 -- yes --> EN["Random Forest or<br/>gradient boosting<br/>(many trees)"]
    Q2 -- no --> Q3{"Features mixed types,<br/>no scaling wanted?"}
    Q3 -- yes --> DT2["Decision Tree ✓"]
    Q3 -- no --> OTHER["Linear / Logistic<br/>Regression"]
```

---

## 7. Code

### 7a. From scratch: pandas and NumPy

```python
import numpy as np
import pandas as pd

rows = """Sunny Hot High Weak No
Sunny Hot High Strong No
Overcast Hot High Weak Yes
Rain Mild High Weak Yes
Rain Cool Normal Weak Yes
Rain Cool Normal Strong No
Overcast Cool Normal Strong Yes
Sunny Mild High Weak No
Sunny Cool Normal Weak Yes
Rain Mild Normal Weak Yes
Sunny Mild Normal Strong Yes
Overcast Mild High Strong Yes
Overcast Hot Normal Weak Yes
Rain Mild High Strong No"""
df = pd.DataFrame([r.split() for r in rows.split("\n")],
                  columns=["Outlook", "Temp", "Humidity", "Wind", "Played"])

def entropy(labels):                                   # Step 1
    p = labels.value_counts(normalize=True)
    return float(-(p * np.log2(p)).sum())

def gini(labels):                                      # Step 1
    p = labels.value_counts(normalize=True)
    return float(1 - (p ** 2).sum())

def gain(d, feature, measure=entropy):                 # Step 2
    after = sum(len(g) / len(d) * measure(g["Played"]) for _, g in d.groupby(feature))
    return measure(d["Played"]) - after

print(round(entropy(df["Played"]), 3), round(gini(df["Played"]), 3))   # 0.94 0.459
for f in ["Outlook", "Temp", "Humidity", "Wind"]:                      # Step 3
    print(f, round(gain(df, f), 3), round(gain(df, f, gini), 3))
# Outlook 0.247 0.116
# Temp 0.029 0.019
# Humidity 0.152 0.092
# Wind 0.048 0.031

def build(d, features):                                # Steps 4 to 9
    if d["Played"].nunique() == 1:                     # pure -> leaf
        return d["Played"].iloc[0]
    if not features:                                   # nothing left -> majority
        return d["Played"].mode()[0]
    best = max(features, key=lambda f: gain(d, f))
    rest = [f for f in features if f != best]
    return (best, {v: build(g, rest) for v, g in d.groupby(best)})

tree = build(df, ["Outlook", "Temp", "Humidity", "Wind"])
print(tree)
# ('Outlook', {'Overcast': 'Yes',
#              'Rain':  ('Wind',     {'Strong': 'No',  'Weak': 'Yes'}),
#              'Sunny': ('Humidity', {'High': 'No', 'Normal': 'Yes'})})

def predict(t, row):                                   # Step 8
    while isinstance(t, tuple):
        t = t[1][row[t[0]]]
    return t

print((df.apply(lambda r: predict(tree, r), axis=1) == df["Played"]).mean())   # 1.0
print(predict(tree, {"Outlook": "Sunny", "Temp": "Mild",
                     "Humidity": "Normal", "Wind": "Strong"}))                # Yes
```

### 7b. scikit-learn (what you use in practice)

**The same 14 days.** scikit-learn needs numbers, so we one-hot encode the categories:

```python
from sklearn.tree import DecisionTreeClassifier, export_text

X = pd.get_dummies(df.drop(columns="Played"))      # Outlook_Sunny, Temp_Hot, ...
y = df["Played"]

clf = DecisionTreeClassifier(criterion="entropy", random_state=0).fit(X, y)
print(clf.score(X, y), clf.get_depth(), clf.get_n_leaves())    # 1.0 4 7
print(export_text(clf, feature_names=list(X.columns)))
# |--- Outlook_Overcast <= 0.50
# |   |--- Humidity_Normal <= 0.50
# |   |   |--- Outlook_Rain <= 0.50
# |   |   |   |--- class: No
# |   |   |--- Outlook_Rain >  0.50
# |   |   |   |--- Wind_Strong <= 0.50
# |   |   |   |   |--- class: Yes
# |   |   |   |--- Wind_Strong >  0.50
# |   |   |   |   |--- class: No
# |   |--- Humidity_Normal >  0.50
# |   |   |--- Wind_Weak <= 0.50
# |   |   |   |--- Temp_Cool <= 0.50
# |   |   |   |   |--- class: Yes
# |   |   |   |--- Temp_Cool >  0.50
# |   |   |   |   |--- class: No
# |   |   |--- Wind_Weak >  0.50
# |   |   |   |--- class: Yes
# |--- Outlook_Overcast >  0.50
# |   |--- class: Yes

new = pd.DataFrame([{c: 0 for c in X.columns}])
for c in ["Outlook_Sunny", "Temp_Mild", "Humidity_Normal", "Wind_Strong"]:
    new[c] = 1
print(clf.predict(new), clf.predict_proba(new))                # ['Yes'] [[0. 1.]]  -> classes: No, Yes
```

> [!note] Why the tree differs from the hand-built one
> Both trees get 14 of 14 right, but scikit-learn's has **4 levels and 7 leaves**, while ours has 2 levels and 5 leaves. scikit-learn only asks **yes/no** questions, and one-hot encoding turns Outlook into three separate yes/no columns. Its best first question is `Outlook_Overcast` (Overcast vs the rest, gain 0.226), which is slightly lower than the three-way Outlook split (0.247). The first split then differs, and so does everything below it. See Step 10. The prediction for the new day is the same: Yes.

**Evaluate on held-out data, and see overfitting:**

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import confusion_matrix, classification_report

data = load_breast_cancer()
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.25, stratify=data.target, random_state=42)

for d in [1, 2, 3, 4, 5, 6, 8, None]:                 # depth, leaves, train acc, test acc
    m = DecisionTreeClassifier(max_depth=d, random_state=42).fit(X_train, y_train)
    print(d, m.get_depth(), m.get_n_leaves(),
          round(m.score(X_train, y_train), 3), round(m.score(X_test, y_test), 3))
# 1 1 2 0.923 0.923
# 2 2 4 0.958 0.909
# 3 3 7 0.977 0.944
# 4 4 11 0.988 0.944
# 5 5 15 0.995 0.937
# 6 6 17 0.998 0.937
# 8 7 18 1.0 0.923
# None 7 18 1.0 0.923

m = DecisionTreeClassifier(max_depth=3, random_state=42).fit(X_train, y_train)
pred = m.predict(X_test)
print(confusion_matrix(y_test, pred))
# [[48  5]
#  [ 3 87]]
print(classification_report(y_test, pred, target_names=data.target_names, digits=3))
#               precision    recall  f1-score   support
#    malignant      0.941     0.906     0.923        53
#       benign      0.946     0.967     0.956        90
#     accuracy                          0.944       143

print(cross_val_score(DecisionTreeClassifier(max_depth=3, random_state=42),
                      data.data, data.target, cv=5).round(3))
# [0.912 0.895 0.939 0.956 0.894]    (mean 0.919)
```

**Useful settings:**

| Setting | Effect |
|---|---|
| `criterion="gini"` / `"entropy"` | Impurity measure (Gini is the default) |
| `max_depth` | Maximum number of levels |
| `min_samples_leaf` | Each leaf must have at least this many rows |
| `min_impurity_decrease` | Skip splits with a smaller gain |
| `ccp_alpha` | Cost-complexity pruning strength |
| `class_weight="balanced"` | Give rare classes more weight |

---

## 8. Common mistakes

> [!bug] Watch out for these
> - **Growing the tree without limits.** Training accuracy of 100% usually means overfitting. Set `max_depth` or `min_samples_leaf` and check on held-out data.
> - **Evaluating only on the training data.**
> - **Choosing the depth from one test split.** Use cross-validation, as the differences are small.
> - **Assuming gains from the root apply deeper.** Every node recomputes its own gains.
> - **Feeding raw text categories to scikit-learn.** Encode them first. Using plain 0, 1, 2 codes for unordered categories invents an order that does not exist.
> - **Keeping ID-like columns.** They give perfect gains and zero generalization.
> - **Reading feature importance as causation.** It only says which features the tree used.
> - **Trusting probabilities from a deep tree.** A pure leaf reports 100% even when it holds only two rows.
> - **Expecting a regression tree to extrapolate.**
> - **Forgetting that a different random seed or a small data change can give a different tree.**
> - **Mixing up entropy and Gini ranges.** Entropy peaks at 1, Gini at 0.5 (for two classes). Compare gains within one measure, never across.

---

## 9. Summary and cheat sheet

| Item | Formula |
|---|---|
| Entropy | $H(S) = -\sum_k p_k \log_2 p_k$ |
| Gini impurity | $G(S) = 1 - \sum_k p_k^2$ |
| Weighted impurity after a split | $\sum_v \dfrac{\lvert S_v \rvert}{\lvert S \rvert}\, \text{imp}(S_v)$ |
| Gain | $\text{imp}(S) - \sum_v \dfrac{\lvert S_v \rvert}{\lvert S \rvert}\, \text{imp}(S_v)$ |
| Choose the split | the question with the **largest gain** |
| Leaf prediction (classification) | the majority label |
| Leaf prediction (regression) | the mean of the targets, split chosen by variance (MSE) reduction |
| Numeric question | "feature ≤ t", with $t$ at midpoints where the label changes |
| Binary groupings of $k$ values | $2^{k-1} - 1$ |
| Cost | train $\approx O(n\,N \log N)$, predict $O(\log N)$ |

**Key ideas to remember**
1. A decision tree is a chain of **yes/no questions** learned from data.
2. **Impurity** (entropy or Gini) measures how mixed a group is: 0 = pure, largest at 50/50.
3. **Gain** = impurity before − size-weighted impurity after. The best question has the largest gain.
4. The tree is built **recursively and greedily**: split, then repeat on each branch with that branch's own rows.
5. **Every node recomputes** its gains, so one feature can be useless in one branch and the key question in another.
6. It stops when a node is **pure**, when no feature is left, or at a **limit** you set.
7. A tree grown without limits **overfits**: perfect on training data, worse on new data. Limit it and check with cross-validation.
8. Trees are easy to read and need no scaling, but are **unstable**. Many trees together (Random Forest, boosting) fix this.

> [!quote] Sources
> The definitions and settings follow the standard treatments in:
> - scikit-learn user guide, [Decision Trees](https://scikit-learn.org/stable/modules/tree.html)
> - Quinlan, "Induction of Decision Trees" (ID3, 1986), and Breiman et al., *Classification and Regression Trees* (CART, 1984)
>
> The 14-day example is adapted from the classic "play tennis" teaching example. All hand-calculated numbers in this note are computed with the code in section 7. The tumor example uses the Breast Cancer Wisconsin dataset bundled with scikit-learn.

---

## 10. Exercises

- [ ] Compute the entropy and Gini of the Rain branch (3 Yes, 2 No) by hand. Check that you get 0.971 and 0.480.
- [ ] Redo the root split for **Humidity** with Gini and check that the drop is $\tfrac{9}{98} = 0.092$.
- [ ] In the Sunny branch, compute the gain of Temperature by hand and check that it is 0.571.
- [ ] Add a day D15 (Sunny, Mild, Normal humidity, Strong wind, Played = No). Which question does the Sunny/Normal group need next? Redo the tree.
- [ ] Add a third Humidity value (Low) as in Step 10. Compute the binary splits with Gini and check that the best one is again "High vs the rest".
- [ ] For the numeric humidity example in section 4, add a day (95%, Yes) and recompute the best threshold.
- [ ] Why does Wind rank 3rd at the root but 1st in the Rain branch?
- [ ] Run the from-scratch code with `measure=gini` inside `build`. Does the tree change?
- [ ] On the breast cancer data, add `min_samples_leaf=5` instead of `max_depth` and compare the test accuracy.
- [ ] Use `cross_val_score` to compare `max_depth` from 1 to 8. Which depth would you choose, and why is the answer not clear-cut?
- [ ] Fit a `DecisionTreeRegressor(max_depth=1)` on the feature $x = 1, 2, 3, 4$ with the targets 10, 12, 30, 32. Check the split position (2.5) and the leaf values (11 and 31).
- [ ] Compare a decision tree with [[Logistic Regression]], [[K-Nearest Neighbors]] and [[Naive Bayes]] on the same split. Which is easiest to explain to a non-expert?

---

**Previous algorithm:** [[Naive Bayes]]
