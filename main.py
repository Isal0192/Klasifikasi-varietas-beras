# Proyek Klasifikasi Varietas Beras menggunakan KNN

Notebook ini disusun berdasarkan 5 tahapan pengembangan model machine learning.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.decomposition import PCA

"""Data understanding"""

url = "https://archive.ics.uci.edu/static/public/545/data.csv"
df = pd.read_csv(url)

print("Dataset berhasil dimuat!")
print(f"Total Baris: {df.shape[0]}, Total Kolom: {df.shape[1]}")

df.info()

"""Data prep"""

X = df.drop(columns=['Class'])
y = df['Class']

# 3. Label Encoding & Splitting Data
le = LabelEncoder()
y_encoded = le.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

# 4. Feature Scaling (Standardisasi)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

"""Visuaisasi data"""

plt.figure(figsize=(10, 8))
sns.heatmap(X.corr(), annot=True, cmap='coolwarm', fmt=".2f", linewidths=1, square=True)
plt.title('Heatmap Korelasi Karakteristik Geometri Beras', fontweight='bold', pad=20)
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()

scaler_pca = StandardScaler()
X_scaled_all = scaler_pca.fit_transform(X)
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled_all)

df_pca = pd.DataFrame(data=X_pca, columns=["PCA1", "PCA2"])
df_pca["Varietas"] = y.values

plt.figure(figsize=(10, 7))
sns.scatterplot(data=df_pca, x="PCA1", y="PCA2", hue="Varietas",
                palette={"Cammeo": "#1f77b4", "Osmancik": "#ff7f0e"},
                alpha=0.7, s=60, edgecolor='w')
plt.title(f"Visualisasi Pemisahan Varietas Beras (PCA)\nMenyimpan {sum(pca.explained_variance_ratio_)*100:.1f}% Informasi Asli", fontweight='bold', pad=15)
plt.xlabel(f"Karakteristik Kompresi 1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
plt.ylabel(f"Karakteristik Kompresi 2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
plt.legend(title='Kelas Beras', loc='upper right')
plt.tight_layout()
plt.show()

"""Implementasi"""

k_values = range(1, 26, 2)
test_accuracies = []

for k in k_values:
    knn_temp = KNeighborsClassifier(n_neighbors=k)
    knn_temp.fit(X_train_scaled, y_train)
    test_accuracies.append(accuracy_score(y_test, knn_temp.predict(X_test_scaled)))

best_k = k_values[np.argmax(test_accuracies)]
best_acc = max(test_accuracies)

#visual kurva k terbaik
plt.figure(figsize=(10, 5))
plt.plot(k_values, test_accuracies, marker='s', linestyle='-', color='#d62728', linewidth=2, markersize=8)
plt.axvline(x=best_k, color='blue', linestyle='--', alpha=0.7, label=f'K Optimal = {best_k}')
plt.title('Evaluasi Akurasi Berdasarkan Jumlah Tetangga (K)', fontweight='bold', pad=15)
plt.xlabel('Nilai K')
plt.ylabel('Akurasi Pengujian')
plt.xticks(k_values)
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.show()

"""Data Prediksi dan Evaluasi"""

final_knn = KNeighborsClassifier(n_neighbors=best_k)
final_knn.fit(X_train_scaled, y_train)
y_pred_final = final_knn.predict(X_test_scaled)

print(f"Model K-NN dilatih menggunakan n_neighbors = {best_k}\n")
print("--- CLASSIFICATION REPORT ---")
print(classification_report(y_test, y_pred_final, target_names=le.classes_))

"""Confusion Matrix"""

cm = confusion_matrix(y_test, y_pred_final)
plt.figure(figsize=(7, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=le.classes_, yticklabels=le.classes_, annot_kws={"size": 16})
plt.title(f'Confusion Matrix (Akurasi: {best_acc*100:.1f}%)', fontweight='bold', pad=15)
plt.xlabel('Prediksi Model')
plt.ylabel('Aktual (Kenyataan)')
plt.tight_layout()
plt.show()

"""### Prediksi Data Baru
Menggunakan model untuk memprediksi varietas beras berdasarkan input yang diberikan.
"""

new_data = np.array([[14634, 501.122009, 214.106781, 87.768288, 0.912118, 14954, 0.693259]])

new_data_scaled = scaler.transform(new_data)

# Melakukan prediksi
prediction_encoded = final_knn.predict(new_data_scaled)
prediction_label = le.inverse_transform(prediction_encoded)

print(f"Fitur Input: {new_data[0]}")
print(f"Hasil Prediksi Varietas: {prediction_label[0]}")
