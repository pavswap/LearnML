Logistic regression is a classification algorithm that predicts the probability of an event occurring by passing the output of a linear regression equation through a sigmoid function.
Below is a clean, structured breakdown of how it builds directly on linear regression, complete with formulas you can easily copy.

1. From Linear Regression to Logistic Regression

In linear regression, the model predicts a continuous number (\(z\)) using a weighted sum of input features:
text
z = w1*x1 + w2*x2 + ... + wn*xn + b   (or in vector form: z = w^T * x + b)
Use code with caution.
• The Problem for Classification: In binary classification (where labels \(y\) are 0 or 1), \(z\) can range from \(-\infty \) to \(+\infty \). A raw linear equation cannot represent probabilities, which must stay strictly between 0 and 1, and outliers can heavily skew the line.
• The Solution: Keep the linear equation \(z\) as the internal engine, and wrap it inside a squashing function to map any real number into a valid probability between 0 and 1.

2. The Sigmoid (Logistic) Function

To convert the linear output \(z\) into a probability \(\^{p}\), logistic regression uses the sigmoid function (\(\sigma \)):
text
p_hat = sigma(z) = 1 / (1 + e^(-z))
Use code with caution.
• How it behaves:
	• When \(z = 0\), \(e^0 = 1\), so \(\hat{p} = \frac{1}{1 + 1} = 0.5\).
	• As \(z \to +\infty\), \(e^{-z} \to 0\), so \(\hat{p} \to 1\).
	• As \(z \to -\infty\), \(e^{-z} \to +\infty\), so \(\hat{p} \to 0\).
• Log-Odds Intuition: Rearranging the sigmoid equation shows that \(z = \ln\left(\frac{\hat{p}}{1 - \hat{p}}\right)\). This means logistic regression is just a linear regression model predicting the log-odds (logit) of the positive class.

3. The Cost Function (Log Loss / Binary Cross-Entropy)

In linear regression, you minimize Mean Squared Error (MSE). If you plug the non-linear sigmoid function into MSE, the cost surface becomes non-convex (wavy with many local minima), which prevents gradient descent from reliably finding the global minimum.
Instead, logistic regression uses Log Loss (Binary Cross-Entropy), which guarantees a smooth, convex bowl-shaped cost surface:
text
Cost(p_hat, y) = -[ y * log(p_hat) + (1 - y) * log(1 - p_hat) ]
Use code with caution.
Across an entire dataset of \(m\) examples, the full cost function \(J(w, b)\) is the average loss:
text
J(w, b) = -(1 / m) * sum_{i=1 to m} [ y^(i) * log(p_hat^(i)) + (1 - y^(i)) * log(1 - p_hat^(i)) ]
Use code with caution.
• Why it works:
	• When actual \(y = 1\): The second term cancels out, leaving \(-\log(\hat{p})\). If the model predicts \(\hat{p} \approx 1\), the penalty is near 0. If \(\hat{p} \to 0\), the penalty shoots toward \(+\infty \).
	• When actual \(y = 0\): The first term cancels out, leaving \(-\log(1 - \hat{p})\). If \(\hat{p} \approx 0\), the penalty is near 0. If \(\hat{p} \to 1\), the penalty shoots toward \(+\infty \).
• Optimization: Because there is no closed-form Normal Equation for Log Loss, weights (\(w, b\)) are learned iteratively using Gradient Descent (whose gradient update rule looks identical in structure to linear regression: \(\frac{1}{m} X^T (\hat{p} - y)\)).

4. Thresholding (Converting Probabilities to Classes)

Logistic regression outputs a continuous probability \(\hat{p} \in (0, 1)\), not a hard class label. Thresholding applies a cutoff rule to turn \(\^{p}\) into a discrete prediction \(\^{y}\):
text
y_hat = 1  if p_hat >= threshold  (default is 0.5)
y_hat = 0  if p_hat <  threshold
Use code with caution.
• Default 0.5 Threshold: Since \(\sigma(0) = 0.5\), predicting \(\hat{y} = 1\) when \(\hat{p} \ge 0.5\) is mathematically identical to predicting 1 whenever \(z = w^T x + b \ge 0\). That hyperplane (\(w^T x + b = 0\)) is the linear decision boundary.
• Adjusting the Threshold: You can shift the threshold depending on your problem's error trade-offs:
	• Lower threshold (e.g., 0.3): Flags more positives—increases Recall (fewer false negatives), useful in medical screening.
	• Higher threshold (e.g., 0.8): Requires higher confidence—increases Precision (fewer false positives), useful in spam filtering.
