import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from matplotlib.colors import ListedColormap
import os

# Create plots directory
if not os.path.exists('plots'):
    os.makedirs('plots')

def plot_decision_boundaries(X, y, k_value):
    # We take only first two features for visualization (Sepal length, Sepal width)
    X_vis = X[:, :2]
    
    h = .02  # step size in the mesh
    cmap_light = ListedColormap(['orange', 'cyan', 'cornflowerblue'])
    cmap_bold = ['darkorange', 'c', 'darkblue']

    clf = KNeighborsClassifier(n_neighbors=k_value)
    clf.fit(X_vis, y)

    x_min, x_max = X_vis[:, 0].min() - 1, X_vis[:, 0].max() + 1
    y_min, y_max = X_vis[:, 1].min() - 1, X_vis[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))
    Z = clf.predict(np.c_[xx.ravel(), yy.ravel()])

    Z = Z.reshape(xx.shape)
    plt.figure(figsize=(8, 6))
    plt.contourf(xx, yy, Z, cmap=cmap_light)

    sns.scatterplot(x=X_vis[:, 0], y=X_vis[:, 1], hue=load_iris().target_names[y],
                    palette=cmap_bold, alpha=1.0, edgecolor="black")
    plt.title(f"KNN Decision Boundaries (k={k_value})")
    plt.xlabel("Sepal length (normalized)")
    plt.ylabel("Sepal width (normalized)")
    plt.savefig(f'plots/decision_boundary_k{k_value}.png')
    plt.close()

def run_knn_task():
    # 1. Load and Normalize
    print("Loading Iris dataset...")
    iris = load_iris()
    X, y = iris.data, iris.target
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    
    # Normalize
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 2. Experiment with different K values
    print("\nExperimenting with K values...")
    k_range = range(1, 21)
    accuracies = []
    
    for k in k_range:
        knn = KNeighborsClassifier(n_neighbors=k)
        knn.fit(X_train_scaled, y_train)
        y_pred = knn.predict(X_test_scaled)
        acc = accuracy_score(y_test, y_pred)
        accuracies.append(acc)
        print(f"K={k}, Accuracy={acc:.4f}")

    # Plot K vs Accuracy
    plt.figure(figsize=(10, 6))
    plt.plot(k_range, accuracies, marker='o', linestyle='dashed', color='red')
    plt.title('Accuracy vs. K Value')
    plt.xlabel('K')
    plt.ylabel('Accuracy')
    plt.xticks(k_range)
    plt.grid(True)
    plt.savefig('plots/k_accuracy_analysis.png')
    print("K-accuracy analysis saved to plots/k_accuracy_analysis.png")

    # 3. Best K Evaluation
    best_k = k_range[np.argmax(accuracies)]
    print(f"\nEvaluating Best K ({best_k})...")
    knn_best = KNeighborsClassifier(n_neighbors=best_k)
    knn_best.fit(X_train_scaled, y_train)
    y_pred_best = knn_best.predict(X_test_scaled)
    
    print("\nConfusion Matrix:")
    cm = confusion_matrix(y_test, y_pred_best)
    print(cm)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=iris.target_names, yticklabels=iris.target_names)
    plt.title(f"Confusion Matrix (K={best_k})")
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.savefig('plots/confusion_matrix.png')
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred_best, target_names=iris.target_names))

    # 4. Visualize Decision Boundaries (using first 2 normalized features)
    X_all_scaled = scaler.fit_transform(X) # Scale all for visualization
    print("\nGenerating decision boundary plots...")
    plot_decision_boundaries(X_all_scaled, y, 1)   # Complex, potentially overfitting
    plot_decision_boundaries(X_all_scaled, y, 5)   # Balanced
    plot_decision_boundaries(X_all_scaled, y, 15)  # Smoother, potentially underfitting
    print("Decision boundary plots saved to plots directory.")

if __name__ == "__main__":
    run_knn_task()
