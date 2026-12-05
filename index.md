---
title: Machine Learning Notes
tags: [machine-learning, index]
---

# Machine Learning Notes

Machine learning algorithms explained **step by step**. Every lesson answers three questions in the same order:

1. **Why do we need this algorithm?**
2. **What does it look like in real life?** One worked example runs through the whole note.
3. **How does it work, one step at a time?** Formulas, hand calculations, then code.

## Lessons

1. [[Linear Regression]]: fit a straight line, measure the error (MSE), and use derivatives and gradient descent to improve it.
2. [[Logistic Regression]]: turn a linear score into a probability with the sigmoid, and fit it by maximising the likelihood.
3. [[K-Nearest Neighbors]]: measure the distance to every stored example, take the k nearest, and let them vote or average.
4. [[Naive Bayes]]: multiply the class prior by the likelihood of each feature (Bayes' theorem plus an independence assumption), and train by counting.
5. [[Decision Tree]]: ask the yes/no question with the biggest impurity drop (entropy or Gini), split the data, and repeat on each branch until the groups are pure.
6. [[Random Forest]]: grow many decision trees on random samples of the rows and random subsets of the features, then let them vote (or average) so the odd mistakes cancel out.
7. [[Gradient Boosting]]: build small trees one after another, each fitted to the mistakes (residuals) the earlier trees left, and add a fraction of every tree to the prediction.

More algorithms will be added over time.

## Every note has the same layout

Why we need it, a real-life example, the explanation step by step, many features, evaluation, assumptions and limits, code, common mistakes, a cheat sheet, and exercises.

## About

Source and feedback: [github.com/JahirulAnik/machine-learning-notes](https://github.com/JahirulAnik/machine-learning-notes). Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
