import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_olivetti_faces
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
import seaborn as sns
import time

# ==========================================
# FACE RECOGNITION PROJECT
# ==========================================

print("=" * 70)
print("FACE RECOGNITION USING MACHINE LEARNING")
print("Dataset: Olivetti Faces (AT&T Database)")
print("=" * 70)
print()

# ==========================================
# STEP 1: LOAD DATASET
# ==========================================
print("STEP 1: Loading Face Dataset...")
print("-" * 70)

# Download and load the Olivetti faces dataset
faces = fetch_olivetti_faces(shuffle=True, random_state=42)
X = faces.data  # Face images as feature vectors
y = faces.target  # Person IDs (0-39)
images = faces.images  # Face images in 2D format (64x64 pixels)

n_samples, n_features = X.shape
n_people = len(np.unique(y))
h, w = images.shape[1], images.shape[2]

print(f"Total number of face images: {n_samples}")
print(f"Number of people: {n_people}")
print(f"Images per person: {n_samples // n_people}")
print(f"Image resolution: {h}x{w} pixels")
print(f"Number of features per image: {n_features}")
print(f"Pixel value range: [{X.min():.3f}, {X.max():.3f}]")
print()

# ==========================================
# STEP 2: VISUALIZE THE DATASET
# ==========================================
print("STEP 2: Visualizing Sample Faces...")
print("-" * 70)

# Display sample faces from different people
fig, axes = plt.subplots(4, 10, figsize=(15, 6))
fig.suptitle('Sample Faces from Dataset (40 Different People)', fontsize=14, fontweight='bold')

for i in range(40):
    # Get first image of each person
    person_indices = np.where(y == i)[0]
    first_image_idx = person_indices[0]
    
    ax = axes[i // 10, i % 10]
    ax.imshow(images[first_image_idx], cmap='gray')
    ax.set_title(f'P{i}', fontsize=8)
    ax.axis('off')

plt.tight_layout()
plt.savefig('all_people_faces.png', dpi=150, bbox_inches='tight')
print("✓ Sample faces saved as 'all_people_faces.png'")
print()

# Show multiple images of the same person
print("Displaying variations of same person...")
fig, axes = plt.subplots(4, 10, figsize=(15, 6))
fig.suptitle('10 Different Expressions/Poses of Each Person (First 4 People)', fontsize=14, fontweight='bold')

for person in range(4):
    person_indices = np.where(y == person)[0]
    for img_num in range(10):
        ax = axes[person, img_num]
        ax.imshow(images[person_indices[img_num]], cmap='gray')
        if img_num == 0:
            ax.set_ylabel(f'Person {person}', fontsize=10, fontweight='bold')
        ax.axis('off')

plt.tight_layout()
plt.savefig('person_variations.png', dpi=150, bbox_inches='tight')
print("✓ Person variations saved as 'person_variations.png'")
print()

# ==========================================
# STEP 3: SPLIT DATA
# ==========================================
print("STEP 3: Splitting Dataset...")
print("-" * 70)

# Split: 75% training, 25% testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

print(f"Training samples: {len(X_train)} ({len(X_train)/len(X)*100:.1f}%)")
print(f"Testing samples: {len(X_test)} ({len(X_test)/len(X)*100:.1f}%)")
print()

# ==========================================
# STEP 4: DIMENSIONALITY REDUCTION WITH PCA
# ==========================================
print("STEP 4: Applying PCA (Principal Component Analysis)...")
print("-" * 70)

# Reduce dimensions from 4096 to 150 features
n_components = 150
pca = PCA(n_components=n_components, whiten=True, random_state=42)

X_train_pca = pca.fit_transform(X_train)
X_test_pca = pca.transform(X_test)

print(f"Original features: {n_features}")
print(f"Reduced features: {n_components}")
print(f"Variance explained: {pca.explained_variance_ratio_.sum()*100:.2f}%")
print(f"Dimensionality reduction: {(1 - n_components/n_features)*100:.1f}%")
print()

# Visualize eigenfaces (principal components)
eigenfaces = pca.components_.reshape((n_components, h, w))

fig, axes = plt.subplots(3, 5, figsize=(12, 7))
fig.suptitle('Top 15 Eigenfaces (Principal Components)', fontsize=14, fontweight='bold')

for i, ax in enumerate(axes.flat):
    ax.imshow(eigenfaces[i], cmap='gray')
    ax.set_title(f'Component {i+1}', fontsize=9)
    ax.axis('off')

plt.tight_layout()
plt.savefig('eigenfaces.png', dpi=150, bbox_inches='tight')
print("✓ Eigenfaces saved as 'eigenfaces.png'")
print()

# ==========================================
# STEP 5: TRAIN MULTIPLE MODELS
# ==========================================
print("STEP 5: Training Multiple Classification Models...")
print("-" * 70)

models = {
    'Support Vector Machine (SVM)': SVC(kernel='rbf', C=10, gamma=0.001, random_state=42),
    'K-Nearest Neighbors (KNN)': KNeighborsClassifier(n_neighbors=5),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, max_depth=20)
}

results = {}

for model_name, model in models.items():
    print(f"\nTraining {model_name}...")
    start_time = time.time()
    
    model.fit(X_train_pca, y_train)
    
    train_time = time.time() - start_time
    
    # Predictions
    y_train_pred = model.predict(X_train_pca)
    y_test_pred = model.predict(X_test_pca)
    
    # Accuracy
    train_acc = accuracy_score(y_train, y_train_pred)
    test_acc = accuracy_score(y_test, y_test_pred)
    
    results[model_name] = {
        'model': model,
        'train_accuracy': train_acc,
        'test_accuracy': test_acc,
        'train_time': train_time,
        'predictions': y_test_pred
    }
    
    print(f"  Training Time: {train_time:.3f} seconds")
    print(f"  Training Accuracy: {train_acc*100:.2f}%")
    print(f"  Testing Accuracy: {test_acc*100:.2f}%")

print("\n" + "="*70)

# ==========================================
# STEP 6: MODEL COMPARISON
# ==========================================
print("\nSTEP 6: Model Performance Comparison")
print("-" * 70)

comparison_data = []
for model_name, result in results.items():
    comparison_data.append({
        'Model': model_name,
        'Train Acc': f"{result['train_accuracy']*100:.2f}%",
        'Test Acc': f"{result['test_accuracy']*100:.2f}%",
        'Time (s)': f"{result['train_time']:.3f}"
    })

print("\n{:<30} {:<12} {:<12} {:<12}".format('Model', 'Train Acc', 'Test Acc', 'Time (s)'))
print("-" * 70)
for data in comparison_data:
    print("{:<30} {:<12} {:<12} {:<12}".format(
        data['Model'], data['Train Acc'], data['Test Acc'], data['Time (s)']
    ))

# Find best model
best_model_name = max(results.keys(), key=lambda x: results[x]['test_accuracy'])
best_model_result = results[best_model_name]

print(f"\n🏆 Best Model: {best_model_name}")
print(f"   Testing Accuracy: {best_model_result['test_accuracy']*100:.2f}%")
print()

# ==========================================
# STEP 7: DETAILED EVALUATION OF BEST MODEL
# ==========================================
print("STEP 7: Detailed Evaluation of Best Model")
print("-" * 70)

y_pred_best = best_model_result['predictions']

# Classification report
print("\nClassification Report:")
print(classification_report(y_test, y_pred_best, zero_division=0))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred_best)
plt.figure(figsize=(12, 10))
sns.heatmap(cm, annot=False, fmt='d', cmap='Blues', cbar=True)
plt.title(f'Confusion Matrix - {best_model_name}', fontsize=14, fontweight='bold')
plt.ylabel('True Person ID', fontsize=12)
plt.xlabel('Predicted Person ID', fontsize=12)
plt.tight_layout()
plt.savefig('confusion_matrix_faces.png', dpi=150, bbox_inches='tight')
print("✓ Confusion matrix saved as 'confusion_matrix_faces.png'")
print()

# ==========================================
# STEP 8: VISUALIZE PREDICTIONS
# ==========================================
print("STEP 8: Visualizing Predictions...")
print("-" * 70)

# Show correct and incorrect predictions
n_samples_show = 20
test_indices = np.random.choice(len(X_test), n_samples_show, replace=False)

fig, axes = plt.subplots(4, 5, figsize=(15, 12))
fig.suptitle('Sample Predictions (Green=Correct, Red=Incorrect)', fontsize=14, fontweight='bold')

for idx, ax in enumerate(axes.flat):
    test_idx = test_indices[idx]
    
    # Get original image index
    original_idx = np.where((X == X_test[test_idx]).all(axis=1))[0][0]
    
    true_label = y_test[test_idx]
    pred_label = y_pred_best[test_idx]
    
    ax.imshow(images[original_idx], cmap='gray')
    
    color = 'green' if true_label == pred_label else 'red'
    ax.set_title(f'True: P{true_label} | Pred: P{pred_label}', 
                 color=color, fontsize=10, fontweight='bold')
    ax.axis('off')

plt.tight_layout()
plt.savefig('prediction_samples.png', dpi=150, bbox_inches='tight')
print("✓ Prediction samples saved as 'prediction_samples.png'")
print()

# Show misclassified examples
misclassified_indices = np.where(y_test != y_pred_best)[0]
if len(misclassified_indices) > 0:
    print(f"Number of misclassified images: {len(misclassified_indices)}")
    
    n_show = min(10, len(misclassified_indices))
    fig, axes = plt.subplots(2, 5, figsize=(15, 6))
    fig.suptitle('Misclassified Examples', fontsize=14, fontweight='bold', color='red')
    
    for idx, ax in enumerate(axes.flat):
        if idx < n_show:
            test_idx = misclassified_indices[idx]
            original_idx = np.where((X == X_test[test_idx]).all(axis=1))[0][0]
            
            true_label = y_test[test_idx]
            pred_label = y_pred_best[test_idx]
            
            ax.imshow(images[original_idx], cmap='gray')
            ax.set_title(f'True: P{true_label} | Predicted: P{pred_label}', 
                        fontsize=9, color='red')
            ax.axis('off')
        else:
            ax.axis('off')
    
    plt.tight_layout()
    plt.savefig('misclassified_faces.png', dpi=150, bbox_inches='tight')
    print("✓ Misclassified examples saved as 'misclassified_faces.png'")
else:
    print("🎉 Perfect classification! No misclassified images!")

print()

# ==========================================
# FINAL SUMMARY
# ==========================================
print("=" * 70)
print("FINAL SUMMARY")
print("=" * 70)
print(f"Dataset: Olivetti Faces - {n_samples} images of {n_people} people")
print(f"Image Resolution: {h}x{w} pixels")
print(f"Training samples: {len(X_train)} | Testing samples: {len(X_test)}")
print(f"Feature Reduction: {n_features} → {n_components} (using PCA)")
print(f"Best Model: {best_model_name}")
print(f"Best Testing Accuracy: {best_model_result['test_accuracy']*100:.2f}%")
print(f"Correctly Classified: {np.sum(y_test == y_pred_best)}/{len(y_test)}")
print(f"Misclassified: {np.sum(y_test != y_pred_best)}/{len(y_test)}")
print()
print("Generated Files:")
print("  1. all_people_faces.png - Sample face from each person")
print("  2. person_variations.png - Multiple poses of same people")
print("  3. eigenfaces.png - Principal components visualization")
print("  4. confusion_matrix_faces.png - Confusion matrix heatmap")
print("  5. prediction_samples.png - Sample predictions with labels")
if len(misclassified_indices) > 0:
    print("  6. misclassified_faces.png - Examples of errors")
print()
print("=" * 70)
print("FACE RECOGNITION PROJECT COMPLETED SUCCESSFULLY!")
print("=" * 70)
