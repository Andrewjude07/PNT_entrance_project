import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

print("🚀 Starting script...")

# Load the LOS and NLOS data
los_data = pd.read_excel("LOS_DATA_fin.xlsx")
nlos_data = pd.read_excel("NLOS_DATA_fin.xlsx")

# Add the label to each dataset
los_data['Label'] = 'LOS'
nlos_data['Label'] = 'NLOS'

# Combine datasets
data = pd.concat([los_data, nlos_data], ignore_index=True)

# Feature columns and target
features = ['Elevation', 'Azimuth', 'SNR']
X = data[features]
y = data['Label'].map({'LOS': 1, 'NLOS': 0})  # Encode target

print("📥 Data loaded successfully")

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Normalize data
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# KNN Model
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)

# Prediction
y_pred = knn.predict(X_test)

print("🧠 Model trained")

try:
    # Compute confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    labels = ['NLOS', 'LOS']  # 0 = NLOS, 1 = LOS

    # Plot confusion matrix using seaborn
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    plt.savefig("confusion_matrix_plot.png")
    plt.show()

    # Extract confusion matrix values
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
    else:
        raise ValueError(f"Unexpected confusion matrix shape: {cm.shape}")

    # Performance metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    print("💾 Saving evaluation metrics")

    # Save metrics
    results = pd.DataFrame({
        'Metric': ['True Positives (TP)', 'False Negatives (FN)', 'False Positives (FP)', 'True Negatives (TN)',
                   'Accuracy', 'Precision', 'Recall', 'F1 Score'],
        'Value': [tp, fn, fp, tn, accuracy, precision, recall, f1]
    })
    results.to_excel("performance_metrics.xlsx", index=False)

    # Classification report
    with open("classification_report.txt", "w") as f:
        f.write("Classification Report:\n")
        f.write(classification_report(y_test, y_pred, target_names=labels))

except Exception as e:
    print(f"❌ Error during evaluation or saving: {e}")


# Plot K-value tuning (optional)
accuracy_list = []
k_values = range(1, 21)
for k in k_values:
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train, y_train)
    acc = model.score(X_test, y_test)
    accuracy_list.append(acc)

plt.plot(k_values, accuracy_list)
plt.xlabel('K Value')
plt.ylabel('Accuracy')
plt.title('KNN Accuracy for Different K Values')
plt.grid(True)
plt.savefig("knn_accuracy_plot.png")
plt.show()

print("✅ Model trained and evaluation saved to Excel and text files.")

# 🧪 Manual input prediction
print("\n🧪 Enter GNSS sample data for prediction:")

try:
    elevation_input = float(input("→ Elevation angle (degrees): "))
    azimuth_input = float(input("→ Azimuth angle (degrees): "))
    snr_input = float(input("→ Signal-to-noise ratio (SNR): "))

    # Prepare input as array
    input_features = np.array([[elevation_input, azimuth_input, snr_input]])

    # Apply the same scaler used for training
    input_scaled = scaler.transform(input_features)

    # Make prediction
    prediction = knn.predict(input_scaled)[0]
    prediction_label = "LOS" if prediction == 1 else "NLOS"

    print(f"🔮 Prediction based on input: {prediction_label}")

except Exception as e:
    print(f"⚠️ Error during prediction: {e}")
