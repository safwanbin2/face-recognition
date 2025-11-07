import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_olivetti_faces
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import seaborn as sns
import time

# ==========================================
# FACE RECOGNITION USING SVM
# ==========================================

print("=" * 60)
print("FACE RECOGNITION USING SVM (Olivetti Faces Dataset)")
print("=" * 60)
print()

# ==========================================
# STEP 1: LOAD DATASET
# ==========================================
print("STEP 1: Loading Face Dataset...")
print("-" * 60)

faces = fetch_olivetti_faces(shuffle=True, random_state=42)
X = faces.data          # Flattened face images (4096 features)
y = faces.target        # Labels (Person IDs 0–39)
images = faces.images   # Original images (64x64)

n_samples, n_features = X.shape
n_people = len(np.unique(y))
h, w = images.shape[1], images.shape[2]

print(f"Total images: {n_samples}")
print(f"Number of people: {n_people}")
print(f"Image size: {h}x{w}")
print()

# ==========================================
# STEP 2: VISUALIZE SAMPLE FACES
# ==========================================
print("STEP 2: Visualizing Sample Faces...")
print("-" * 60)

fig, axes = plt.subplots(4, 10, figsize=(12, 6))
fig.suptitle('Sample Faces from Dataset', fontsize=14, fontweight='bold')

for i in range(40):
    ax = axes[i // 10, i % 10]
    ax.imshow(images[i], cmap='gray')
    ax.set_title(f"P{y[i]}", fontsize=8)
    ax.axis('off')

plt.tight_layout()
plt.savefig('sample_faces.png', dpi=150, bbox_inches='tight')
print("✓ Sample faces saved as 'sample_faces.png'")
print()

# ==========================================
# STEP 3: SPLIT DATA INTO TRAIN & TEST
# ==========================================
print("STEP 3: Splitting Dataset...")
print("-" * 60)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

print(f"Training samples: {len(X_train)}")
print(f"Testing samples: {len(X_test)}")
print()

# ==========================================
# STEP 4: APPLY PCA FOR DIMENSIONALITY REDUCTION
# ==========================================
print("STEP 4: Applying PCA...")
print("-" * 60)

n_components = 150
pca = PCA(n_components=n_components, whiten=True, random_state=42)

X_train_pca = pca.fit_transform(X_train)
X_test_pca = pca.transform(X_test)

print(f"Original features: {n_features}")
print(f"Reduced features: {n_components}")
print(f"Explained variance: {pca.explained_variance_ratio_.sum()*100:.2f}%")
print()

# Visualize top eigenfaces
eigenfaces = pca.components_.reshape((n_components, h, w))
fig, axes = plt.subplots(3, 5, figsize=(10, 6))
fig.suptitle('Top 15 Eigenfaces', fontsize=14, fontweight='bold')

for i, ax in enumerate(axes.flat):
    ax.imshow(eigenfaces[i], cmap='gray')
    ax.axis('off')

plt.tight_layout()
plt.savefig('eigenfaces.png', dpi=150, bbox_inches='tight')
print("✓ Eigenfaces saved as 'eigenfaces.png'")
print()

# ==========================================
# STEP 5: TRAIN SVM CLASSIFIER
# ==========================================
print("STEP 5: Training SVM Model...")
print("-" * 60)

svm_model = SVC(kernel='rbf', C=10, gamma=0.001, random_state=42)

start_time = time.time()
svm_model.fit(X_train_pca, y_train)
train_time = time.time() - start_time

# Predictions
y_pred = svm_model.predict(X_test_pca)

# Accuracy
train_acc = accuracy_score(y_train, svm_model.predict(X_train_pca))
test_acc = accuracy_score(y_test, y_pred)

print(f"Training Time: {train_time:.3f} sec")
print(f"Training Accuracy: {train_acc*100:.2f}%")
print(f"Testing Accuracy: {test_acc*100:.2f}%")
print()

# ==========================================
# STEP 6: MODEL EVALUATION
# ==========================================
print("STEP 6: Model Evaluation")
print("-" * 60)

# Classification Report
print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, cmap='Blues', annot=False)
plt.title('Confusion Matrix - SVM', fontsize=14, fontweight='bold')
plt.xlabel('Predicted')
plt.ylabel('True')
plt.tight_layout()
plt.savefig('confusion_matrix_svm.png', dpi=150, bbox_inches='tight')
print("✓ Confusion matrix saved as 'confusion_matrix_svm.png'")
print()

# ==========================================
# STEP 7: VISUALIZE PREDICTIONS
# ==========================================
print("STEP 7: Visualizing Predictions...")
print("-" * 60)

n_show = 20
test_indices = np.random.choice(len(X_test), n_show, replace=False)

fig, axes = plt.subplots(4, 5, figsize=(12, 10))
fig.suptitle('Sample Predictions (Green=Correct, Red=Incorrect)', fontsize=14, fontweight='bold')

for idx, ax in enumerate(axes.flat):
    i = test_indices[idx]
    true_label = y_test[i]
    pred_label = y_pred[i]
    img = X_test[i].reshape((h, w))
    color = 'green' if true_label == pred_label else 'red'
    ax.imshow(img, cmap='gray')
    ax.set_title(f"T: P{true_label} | P: P{pred_label}", color=color, fontsize=9)
    ax.axis('off')

plt.tight_layout()
plt.savefig('svm_predictions.png', dpi=150, bbox_inches='tight')
print("✓ Predictions saved as 'svm_predictions.png'")
print()

# ==========================================
# FINAL SUMMARY
# ==========================================
print("=" * 60)
print("FINAL SUMMARY")
print("=" * 60)
print(f"Dataset: Olivetti Faces ({n_samples} images, {n_people} people)")
print(f"Feature Reduction: {n_features} → {n_components} via PCA")
print(f"SVM Test Accuracy: {test_acc*100:.2f}%")
print(f"Correctly Classified: {np.sum(y_test == y_pred)}/{len(y_test)}")
print(f"Misclassified: {np.sum(y_test != y_pred)}/{len(y_test)}")
print()
print("Generated Files:")
print("  1. sample_faces.png")
print("  2. eigenfaces.png")
print("  3. confusion_matrix_svm.png")
print("  4. svm_predictions.png")
print()
print("=" * 60)
print("FACE RECOGNITION USING SVM COMPLETED SUCCESSFULLY!")
print("=" * 60)
