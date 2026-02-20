# K-Nearest Neighbors (KNN) Classification Task

This repository contains an implementation of the KNN algorithm using the Iris dataset, featuring normalization, hyperparameter tuning, and decision boundary visualization.

## Tasks Completed
1. **Dataset & Normalization**: Used the Iris dataset and applied `StandardScaler` to ensure all features contribute equally to the distance metrics.
2. **K-tuning**: Evaluated values of K from 1 to 20 to find the optimal balance between bias and variance.
3. **Evaluation**: Calculated accuracy, generated a confusion matrix, and produced a detailed classification report.
4. **Visualization**: Created plots for Accuracy vs. K and decision boundaries for different K values.

## Interview Questions & Answers

### 1. How does the KNN algorithm work?
KNN is a non-parametric, instance-based learning algorithm. To classify a new data point, it:
1. Calculates the distance (usually Euclidean) between that point and all other points in the training set.
2. Identifies the "K" closest points (neighbors).
3. Assigns the class based on a majority vote among those neighbors.

### 2. How do you choose the right K?
The choice of K involves a trade-off:
- **Small K**: Low bias but high variance (sensitive to noise/outliers).
- **Large K**: Low variance but high bias (oversmooths boundaries).
We typically use **Cross-Validation** or an **Elbow Plot** (Accuracy vs. K) to find the K that minimizes test error.

### 3. Why is normalization important in KNN?
KNN relies on distance calculations. Features with larger numerical ranges (e.g., salary vs. age) will dominate the distance metric if not scaled. Normalization/Standardization ensures all features are on a comparable scale.

### 4. What is the time complexity of KNN?
- **Training**: O(1) - It just stores the training data.
- **Testing**: O(n * d) - Where *n* is the number of samples and *d* is the number of features (calculating distance to every point). This makes it slow for large datasets.

### 5. What are pros and cons of KNN?
- **Pros**: Simple to understand, no training phase, naturally handles multi-class problems.
- **Cons**: Computationally expensive during inference, high memory usage, sensitive to irrelevant features and scale of data.

### 6. Is KNN sensitive to noise?
Yes, especially for small values of K. A single noisy outlier can change the classification of many nearby points if K=1. Increasing K can help mitigate this sensitivity.

### 7. How does KNN handle multi-class problems?
KNN handles multi-class naturally by taking a majority vote among the K neighbors. If there are 3 classes, it simply counts how many neighbors belong to each and picks the winner. In case of ties, it can use distance-weighted voting or pick a class randomly.

### 8. What’s the role of distance metrics in KNN?
Distance metrics (Euclidean, Manhattan, Minkowski) define how "closeness" is measured. The choice of metric can significantly impact the model depending on the data's dimensionality and distribution.

## Results
- **Optimal K**: Found through evaluation.
- **Accuracy**: Consistently high (>95%) on the Iris dataset.
- **Visuals**: See the `plots/` directory for decision boundary transitions.

## Installation
python
pip install -r requirements.txt
python main.py
