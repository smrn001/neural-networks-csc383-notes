## Introduction – Model Building Through Regression

Regression is a statistical and machine learning technique used to establish the relationship between a dependent variable and one or more independent variables.

**Main objectives:**

1. To understand the relationship between input and output variables.
2. To predict unknown or future values.
3. To build a mathematical model from training data.
4. To minimize the difference between actual and predicted outputs.

**Key Concepts:**

- **Model Building:** Developing a mathematical model using available data.
- **Regression:** Estimating the relationship between variables.
- **Parameter Estimation:** Finding suitable values of model parameters.
- **Prediction:** Using the trained model to estimate new outputs.

**Conclusion:** Model building through regression involves developing a mathematical relationship from available data to make accurate predictions and understand patterns.

## Linear Regression Model: Preliminary Considerations

**Definition:**

Linear regression is a supervised learning technique that models the relationship between a dependent variable (output) and one or more independent variables (inputs) using a linear equation.

### Mathematical Model

$$y = \mathbf{w}^T\mathbf{x} + b + e$$

Where:

- $y$ = Output (dependent variable)
- $\mathbf{x}$ = Input (independent variable)
- $\mathbf{w}$ = Weight or parameter vector
- $b$ = Bias
- $e$ = Random error or noise

### Preliminary Considerations

1. **Linearity:** Assumes a linear relationship between input and output variables.
2. **Independent Variables:** Input variables are used to predict the output.
3. **Error Term:** The difference between actual and predicted values is called error.
4. **Parameter Estimation:** Model parameters (weights and bias) must be estimated from training data.
5. **Least Squares:** Parameters are commonly estimated by minimizing the sum of squared errors.
6. **Noise:** Observed data may contain random noise or errors.

### Objective Function

The goal is to minimize the sum of squared errors:

$$J(\mathbf{w})=\sum_{i=1}^{N}\left(y_i-\mathbf{w}^T\mathbf{x}_i-b\right)^2$$

**Conclusion:** Linear regression builds a linear mathematical relationship between input and output variables to predict values by estimating suitable model parameters while minimizing prediction errors.

![Figure 2.1 — (a) Unknown stationary stochastic environment. (b) Linear regression model of the environment.](images/fig-2-1.png)

## Maximum a Posteriori (MAP) Estimation of the Parameter Vector

**Definition:**

Maximum a Posteriori (MAP) estimation is a statistical method used to estimate the unknown parameter vector by finding the values that maximize the posterior probability given the observed training data.

In simple words, MAP estimation finds the most probable parameter values using both **observed data and prior knowledge**.

### Mathematical Formula

Using Bayes' theorem:

$$P(\mathbf{w}\mid D)=\frac{P(D\mid\mathbf{w})P(\mathbf{w})}{P(D)}$$

Where:

- $P(\mathbf{w}\mid D)$ = Posterior probability
- $P(D\mid\mathbf{w})$ = Likelihood of data
- $P(\mathbf{w})$ = Prior probability of parameters
- $P(D)$ = Evidence

The MAP estimate is:

$$\boxed{\mathbf{w}_{\mathrm{MAP}}=\arg\max_{\mathbf{w}} P(D\mid\mathbf{w})P(\mathbf{w})}$$

### Steps of MAP Estimation

1. Define the parameter vector $\mathbf{w}$.
2. Obtain the training data $D$.
3. Calculate the likelihood $P(D\mid\mathbf{w})$.
4. Choose a prior probability $P(\mathbf{w})$.
5. Apply Bayes' theorem to calculate posterior probability.
6. Select the parameter values that maximize the posterior probability.

### Advantages

1. Uses prior knowledge along with observed data.
2. Helps reduce overfitting.
3. Provides better parameter estimation when training data is limited.

### Difference Between ML and MAP Estimation

| ML Estimation | MAP Estimation |
|---|---|
| Uses only observed data. | Uses data and prior knowledge. |
| Maximizes likelihood. | Maximizes posterior probability. |
| No prior information required. | Requires prior information. |

**Conclusion:** MAP estimation determines the most probable parameter vector by combining prior knowledge with observed training data.

## Relationship Between Regularized Least-Squares Estimation and MAP Estimation

**Definition:**

Regularized Least-Squares Estimation and Maximum a Posteriori (MAP) Estimation are closely related methods used to estimate model parameters while preventing overfitting.

### 1. Regularized Least-Squares Estimation

It estimates parameters by minimizing the squared prediction error along with a penalty term.

$$J(\mathbf{w})=\sum_{i=1}^{N}\left(y_i-\mathbf{w}^T\mathbf{x}_i\right)^2+\lambda\|\mathbf{w}\|^2$$

Where:

- $\mathbf{w}$ = Parameter vector
- $\lambda$ = Regularization parameter
- First term = Prediction error
- Second term = Penalty on large weights

### 2. MAP Estimation

MAP estimation finds the parameter values that maximize the posterior probability using Bayes' theorem.

$$P(\mathbf{w}\mid D)\propto P(D\mid\mathbf{w})P(\mathbf{w})$$

It considers both observed data (likelihood) and prior knowledge (prior).

### 3. Relationship

- Regularized Least-Squares can be derived from MAP estimation.
- If the observation noise follows a Gaussian distribution, the likelihood becomes related to squared error.
- If the parameter vector has a zero-mean Gaussian prior, the prior introduces an L2 regularization penalty.
- Therefore, minimizing regularized least-squares is equivalent to maximizing the posterior probability under these assumptions.

### Conclusion

**Regularized Least-Squares Estimation is equivalent to MAP Estimation when Gaussian noise and a Gaussian prior on parameters are assumed.** Both methods help prevent overfitting and improve model generalization.

## Computer Experiment: Pattern Classification

**Definition:**

Pattern classification is a supervised learning process in which a computer classifies input data into predefined categories or classes based on their features.

### Steps Involved

1. **Data Collection:** Collect training data with known class labels.
2. **Data Preprocessing:** Clean and prepare the collected data.
3. **Feature Extraction:** Identify important features from the data.
4. **Model Training:** Train a classifier using training data.
5. **Testing:** Test the trained model using unseen data.
6. **Evaluation:** Measure classification accuracy and performance.

### Example

An email classification system classifies emails into two categories:

- Spam
- Not Spam

### Performance Evaluation

$$\text{Accuracy}=\frac{\text{Correct Predictions}}{\text{Total Predictions}}\times100$$

### Conclusion

Computer experiments in pattern classification help evaluate the performance of classification models using training and testing datasets.

![Figure 2.2 — Least Squares classification of the double-moon of Fig. 1.8 with distance $d=1$.](images/fig-2-2.png)

![Figure 2.3 — Least-squares classification of the double-moon of Fig. 1.8 with distance $d=-4$.](images/fig-2-3.png)

## 1. The Minimum Description Length (MDL) Principle

**Definition:**

The Minimum Description Length (MDL) principle is a model selection technique that selects the model that provides the shortest total description of the model and the data.

In simple words, it selects the simplest model that explains the given data accurately.

**Main Points:**

1. Balances model complexity and prediction accuracy.
2. Helps prevent overfitting.
3. Prefers simpler models when multiple models explain the data.
4. Selects the model with minimum description length.

**Formula:**

$$L_{\text{total}}=L(\text{Model})+L(\text{Data}\mid\text{Model})$$

Where:

- $L(\text{Model})$ = Description length of the model.
- $L(\text{Data}\mid\text{Model})$ = Description length of data given the model.

**Conclusion:** MDL selects the best model by minimizing the combined description length of the model and the data.

## 2. Finite Sample-Size Considerations

**Definition:**

Finite sample-size considerations refer to the problems and limitations that occur when a model is trained using a limited number of training samples.

**Main Points:**

1. **Limited Data:** Small datasets may not represent the entire population.
2. **Overfitting:** The model may learn training data instead of general patterns.
3. **Estimation Error:** Limited samples can produce inaccurate parameter estimates.
4. **Generalization:** A model trained on small data may perform poorly on unseen data.
5. **Model Complexity:** Complex models require more training samples.
6. **Regularization:** Helps reduce overfitting when training data is limited.

**Conclusion:** Finite sample-size considerations are important because the number of training samples affects parameter estimation, model accuracy and generalization performance.

![Figure 2.4 — (a) Mathematical model of a stochastic environment, parameterized by the vector $\mathbf{w}$. (b) Physical model of the environment, where $\hat{\mathbf{w}}$ is an estimate of the unknown parameter vector $\mathbf{w}$.](images/fig-2-4.png)

![Figure 2.5 — Decomposition of the natural measure $L_{\mathrm{av}}(f(\mathbf{x},\mathbf{w}), F(\mathbf{x},\hat{\mathbf{w}}))$, defined in Eq. (2.46), into bias and variance terms for linear regression models.](images/fig-2-5.png)

## The Instrumental-Variables Method

**Definition:**

The Instrumental-Variables (IV) Method is a statistical technique used to estimate model parameters when input variables are correlated with the error term or when input data contains measurement errors.

It uses an additional variable called an **instrumental variable** to obtain more reliable parameter estimates.

### Main Points

1. **Instrumental Variable:** An additional variable used to estimate unknown parameters.
2. **Correlation:** The instrument must be correlated with the input variable.
3. **Independence:** The instrument should not be correlated with the error term.
4. **Parameter Estimation:** Helps obtain more accurate and reliable estimates.
5. **Application:** Used when ordinary least-squares estimation produces biased results.

### Advantages

- Reduces estimation bias.
- Handles errors in input variables.
- Provides more reliable parameter estimates.

**Conclusion:** The Instrumental-Variables Method improves parameter estimation by using suitable additional variables when ordinary least-squares estimation becomes unreliable.
