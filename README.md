### Tangent Slope & Area from Scratch

A concise, visual exploration of how the slope of a curve leads directly to gradient-based optimization built from first principles.
How the Algorithm finds the Area under the curve (The fitted line).

## Inspiration

Inspired by Professor Leonard's Calculus 1 lectures, bridged directly into basic machine learning optimization.

## Calculus 1 to Machine Learning: Optimization & Area Under the Curve ($f(x) = 3x^5 - 5x^3 + 3$)

From **Calculus 1** concepts (derivatives, extrema, and definite integrals) with **Machine Learning** optimization and area computation using the quintic function:

$$f(x) = 3x^5 - 5x^3 + 3$$

### 1. Analytical Calculus & Extrema via Gradient Descent / Ascent
* **Analytical baseline:** Found critical points , inflection points, and local extrema—a relative maximum and a relative minimum , with a horizontal inflection point.
* 
* **Numerical optimization:** Implemented **Gradient Descent**to step downhill toward the relative minimum at and **Gradient Ascent** to step uphill toward the relative maximum , comparing starting-point sensitivity ($x_0$), flat inflection slowdowns near $x = 0$, and step-size ($\alpha$) behavior.

### 2. Definite Integral vs. Automated Area  on $[-1, 1]$
* **Antiderivative & exact integral:** Computed $F(x) = \frac{x^6}{2} - \frac{5x^4}{4} + 3x$ and evaluated:
  $$\int_{-1}^{1} (3x^5 - 5x^3 + 3)\,dx = F(1) - F(-1) = 2.25 - (-3.75) = 6.0$$
* **Automated area calculation:** Verified the exact value numerically using scipy.integrate.quad and sklearn.metrics.auc(x, y) (trapezoidal integration over sampled points on $[-1, 1]$), distinguishing geometric curve integration from classification ROC-AUC.

### 3. Fitting a Line with Gradient Descent & Comparing Areas
* **Noisy data + linear model:** Sampled noisy observations from $f(x)$ on $[-1, 1]$ and trained a straight line $\hat{y} = mx + b$ from scratch using **Batch Gradient Descent** to minimize **Mean Squared Error (MSE)**:


  $$\text{MSE}(m, b) = \frac{1}{N}\sum_{i=1}^{N} \bigl((mx_i + b) - y_i\bigr)^2$$
* **Loss bowl & gradient convergence:** Visualized the MSE "bowl" over $(m, b)$, confirming that GD settles into the minimum-loss valley where the gradient magnitude $\|\nabla \text{MSE}(m, b)\|$ approaches $0$ 
  
* **Area comparison:** Computed the area under the GD-fitted line on $[-1, 1]$ via auc (matching the analytical integral $2b$ on $[-1, 1]$) alongside the true curve's area.


![GD & AUC](image.png)