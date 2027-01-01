# Logistic Regression

> **Logistic regression is a supervised classification algorithm** that estimates the probability of an input belonging to a class. It calculates a linear score, then passes that score through the **sigmoid function** to produce a probability between 0 and 1.

Although its name contains *regression*, logistic regression is commonly used for **classification**.

---

## 1. From a Linear Model to Logistic Regression

A linear model calculates a score from the input features:

\[
z = w_1x_1 + w_2x_2 + \cdots + w_nx_n + b
\]

In vector notation:

\[
z = \mathbf{w}^{T}\mathbf{x} + b
\]

Where:

- \(x_1, x_2, \ldots, x_n\) are the input features.
- \(w_1, w_2, \ldots, w_n\) are the model's weights.
- \(b\) is the bias (intercept).
- \(z\) is the model's raw score.

### Why can't we use this score directly?

In binary classification, the target label is usually either **0 or 1**. However, the linear score \(z\) can be any real number:

\[
-\infty < z < +\infty
\]

A probability must lie between 0 and 1. Therefore, we need a function that converts the unrestricted score into a valid probability.

**The solution:** pass \(z\) through the sigmoid function.

---

## 2. The Sigmoid Function

The sigmoid function, also called the logistic function, converts the linear score into a probability:

\[
\boxed{\hat{p} = \sigma(z) = \frac{1}{1 + e^{-z}}}
\]

Here, \(\hat{p}\) represents the model's predicted probability that the input belongs to class 1.

### How does it behave?

| Linear score \(z\) | Predicted probability \(\hat{p}\) |
|:---:|:---:|
| \(z \to -\infty\) | Approaches 0 |
| \(-2\) | Approximately 0.12 |
| \(0\) | 0.50 |
| \(2\) | Approximately 0.88 |
| \(z \to +\infty\) | Approaches 1 |

The important observations are:

- When \(z = 0\), the predicted probability is exactly \(0.5\).
- As \(z\) increases, the predicted probability approaches 1.
- As \(z\) decreases, the predicted probability approaches 0.

### Log-odds interpretation

Rearranging the sigmoid equation gives:

\[
\boxed{z = \ln\left(\frac{\hat{p}}{1-\hat{p}}\right)}
\]

The expression inside the logarithm is called the **odds**. Its logarithm is called the **log-odds** or **logit**.

Since \(z = \mathbf{w}^{T}\mathbf{x}+b\), logistic regression models the **log-odds as a linear function of the input features**.

---

## 3. The Cost Function: Log Loss

In linear regression, we commonly use **Mean Squared Error (MSE)** to measure prediction error.

Logistic regression instead uses **Log Loss**, also known as **Binary Cross-Entropy**, to evaluate its probability predictions.

For one training example:

\[
\boxed{
L(\hat{p},y) =
-\left[y\log(\hat{p})+(1-y)\log(1-\hat{p})\right]
}
\]

Where:

- \(y\) is the actual label (0 or 1).
- \(\hat{p}\) is the predicted probability of class 1.
- \(L\) is the loss for that example.

### Why does Log Loss work?

The formula behaves differently depending on the actual class.

**When the actual label is \(y=1\):**

\[
L = -\log(\hat{p})
\]

- If the model predicts a probability close to 1, the loss is close to 0.
- If it predicts a probability close to 0, the loss becomes very large.

**When the actual label is \(y=0\):**

\[
L = -\log(1-\hat{p})
\]

- If the model predicts a probability close to 0, the loss is close to 0.
- If it predicts a probability close to 1, the loss becomes very large.

In short, **Log Loss penalizes confident, incorrect predictions heavily**.

### Cost over the entire dataset

For \(m\) training examples, the average cost is:

\[
\boxed{
J(\mathbf{w},b) =
-\frac{1}{m}\sum_{i=1}^{m}
\left[
y^{(i)}\log(\hat{p}^{(i)})
+
(1-y^{(i)})\log(1-\hat{p}^{(i)})
\right]
}
\]

The model learns by finding weights and a bias that minimize this cost.

### Why not use MSE?

For logistic regression, using the sigmoid output with MSE generally gives a non-convex optimization objective. Log Loss gives a **convex objective with respect to the model parameters** for standard binary logistic regression, making optimization more reliable.

---

## 4. Training with Gradient Descent

Unlike linear regression with the Normal Equation, standard logistic regression does not have a closed-form solution for its optimal weights.

Instead, we use an iterative optimization method such as **Gradient Descent**.

The gradient for the weights is:

\[
\boxed{
\frac{\partial J}{\partial \mathbf{w}}
=
\frac{1}{m}\mathbf{X}^{T}(\hat{\mathbf{p}}-\mathbf{y})
}
\]

The gradient for the bias is:

\[
\boxed{
\frac{\partial J}{\partial b}
=
\frac{1}{m}\sum_{i=1}^{m}
(\hat{p}^{(i)}-y^{(i)})
}
\]

The parameters are updated using the learning rate \(\alpha\):

\[
\mathbf{w} \leftarrow
\mathbf{w} -
\alpha\frac{\partial J}{\partial \mathbf{w}}
\]

\[
b \leftarrow b -
\alpha\frac{\partial J}{\partial b}
\]

The process repeats until the cost converges or a stopping condition is reached.

> **Important:** The gradient has a similar structure to the one used in linear regression. The key difference is that logistic regression uses predicted probabilities \(\hat{\mathbf{p}}\), rather than raw linear predictions.

---

## 5. Thresholding: Converting Probabilities into Classes

Logistic regression outputs a probability, not a class label.

To obtain a class prediction, we choose a **threshold**.

With the default threshold of 0.5:

\[
\hat{y} =
\begin{cases}
1 & \text{if } \hat{p} \geq 0.5 \\
0 & \text{if } \hat{p} < 0.5
\end{cases}
\]

For example:

| Predicted probability | Predicted class |
|:---:|:---:|
| 0.92 | 1 |
| 0.75 | 1 |
| 0.50 | 1 |
| 0.34 | 0 |
| 0.08 | 0 |

### Decision boundary

Recall that:

\[
\hat{p} = \sigma(z)
\]

And:

\[
\sigma(0)=0.5
\]

Therefore, using a threshold of 0.5 is equivalent to predicting class 1 whenever:

\[
\boxed{\mathbf{w}^{T}\mathbf{x}+b \geq 0}
\]

The equation

\[
\boxed{\mathbf{w}^{T}\mathbf{x}+b=0}
\]

defines the **decision boundary**. It separates the feature space into the regions predicted as class 0 and class 1.

For two features, this boundary is a line; for three features, it is a plane. In higher dimensions, it is called a hyperplane.

### Changing the threshold

The threshold does not have to be 0.5. It can be adjusted depending on the cost of different classification errors.

| Threshold | Typical effect |
|:---:|---|
| Lower (e.g. 0.3) | More positive predictions; usually higher recall and lower precision. |
| Higher (e.g. 0.8) | Fewer positive predictions; usually higher precision and lower recall. |

**Examples:**

- **Medical screening:** A lower threshold may be preferred to reduce false negatives.
- **Spam filtering:** A higher threshold may be preferred to reduce legitimate emails being incorrectly marked as spam.

The best threshold depends on the problem and should be selected using validation data and the desired precision-recall trade-off.

---

## 6. The Complete Logistic Regression Pipeline

<pre>
Input features (X)
       |
       v
Linear score: z = w^T X + b
       |
       v
Sigmoid function
       |
       v
Predicted probability (p-hat)
       |
       +------> Log Loss ------> Gradient Descent
       |                              |
       |                         Update w and b
       |                              |
       |<-----------------------------+
       |
       v
Apply classification threshold
       |
       v
Predicted class (0 or 1)
</pre>

### Key points to remember

1. **Linear score:** Computes a weighted sum of the input features.
2. **Sigmoid:** Converts the score into a probability between 0 and 1.
3. **Log Loss:** Measures how good the predicted probabilities are.
4. **Gradient Descent:** Learns the weights and bias by minimizing Log Loss.
5. **Threshold:** Converts the predicted probability into a class label.
6. **Decision boundary:** Separates the regions classified as class 0 and class 1.

---

*Note: This document covers binary logistic regression. Multiclass classification can be handled using approaches such as softmax regression.*
