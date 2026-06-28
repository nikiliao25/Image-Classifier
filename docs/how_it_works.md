# How It Works — SVM Image Classification on CIFAR-10

## The Pipeline

This project classifies 32×32 color images into 10 categories using a classic machine learning pipeline. Here's what happens at each stage.

---

## 1. Data Loading

**CIFAR-10** contains 60,000 images (50K train / 10K test) across 10 classes. Each image is 32×32 pixels with 3 color channels (RGB), giving **3,072 features** when flattened.

For SVM training efficiency, we use a stratified subset (default: 5,000 samples) that preserves class balance.

---

## 2. Preprocessing

Raw pixel values (0–255) aren't ideal for SVMs. We apply three transformations:

### a) Normalization
Scale pixel values from [0, 255] to [0.0, 1.0]. This prevents features with large ranges from dominating.

### b) Standardization (StandardScaler)
Transform each feature to have zero mean and unit variance:

```
X_scaled = (X - mean) / std
```

SVMs are sensitive to feature scale, so this step is critical.

### c) PCA (Principal Component Analysis)
Reduce dimensionality from 3,072 → 100 features. PCA finds the directions of maximum variance and projects the data onto them.

**Why PCA?** SVM training time is roughly O(n² × d) where d = features. Reducing from 3,072 to 100 features makes training ~30x faster while typically retaining 85–95% of the image information.

---

## 3. SVM Classification

**Support Vector Machines** find the optimal hyperplane that separates classes with maximum margin.

### LinearSVC
We use `LinearSVC` (linear kernel) instead of `SVC(kernel='rbf')` because:
- Much faster on high-dimensional data
- Competitive accuracy after PCA reduction
- Scales well to thousands of samples

The regularization parameter **C** controls the tradeoff:
- **High C** → Fit training data closely (risk overfitting)
- **Low C** → Wider margin, more regularization (risk underfitting)

For multiclass (10 classes), LinearSVC uses a one-vs-rest strategy by default.

---

## 4. Evaluation

### Metrics
- **Accuracy** — Overall correct predictions / total predictions
- **Precision** — Of all predicted class X, how many were actually X?
- **Recall** — Of all actual class X, how many did we predict as X?
- **F1-Score** — Harmonic mean of precision and recall

### Confusion Matrix
Shows which classes get confused with each other. Common confusions on CIFAR-10 include cat↔dog, automobile↔truck, and airplane↔ship.

---

## 5. Expected Performance

| Subset | Components | Accuracy |
|--------|-----------|----------|
| 5,000 | 100 | ~40–45% |
| 10,000 | 100 | ~45–50% |
| 50,000 | 200 | ~50–55% |

**Note:** State-of-the-art deep learning models achieve 95%+ on CIFAR-10. SVM is used here as a pedagogical tool to demonstrate classic ML pipelines. The accuracy ceiling for linear SVMs on raw/PCA features is around 55%.

---

## Key Concepts

### Why Not Just Use Deep Learning?
This project deliberately uses classical ML to demonstrate:
- Feature preprocessing (normalization, standardization, PCA)
- The SVM algorithm and its parameters
- Proper train/test splitting and evaluation
- The importance of dimensionality reduction

These concepts are foundational and transfer to any ML workflow.

### Potential Improvements
1. **HOG features** — Extract Histogram of Oriented Gradients instead of raw pixels
2. **RBF kernel** — Use `SVC(kernel='rbf')` for non-linear decision boundaries (slower)
3. **Grid search** — Tune C and PCA components via cross-validation
4. **Data augmentation** — Flip/rotate training images for more variety
5. **Ensemble** — Combine SVM with other classifiers (Random Forest, etc.)

---

## References
- Krizhevsky, A. (2009). *Learning Multiple Layers of Features from Tiny Images*. (CIFAR-10 dataset paper)
- scikit-learn documentation: https://scikit-learn.org/stable/modules/svm.html
- PCA explanation: https://scikit-learn.org/stable/modules/decomposition.html#pca
