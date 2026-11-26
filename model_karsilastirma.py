import os
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder, label_binarize
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
    roc_curve,
    auc
)

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier
from sklearn.neural_network import MLPClassifier

warnings.filterwarnings("ignore")

# 1. DİZİN VE DOSYA YOLLARI
BASE_DIR = r"D:\Python\YZ"
DATA_PATH = os.path.join(BASE_DIR, "AI_Usage_Synthetic_13000.csv")
df = pd.read_csv(DATA_PATH)

print(f"Veri Seti Yüklendi: {df.shape[0]} satır, {df.shape[1]} sütun\n")

# 2. ÖZELLİK MÜHENDİSLİĞİ (FEATURE ENGINEERING)
df["Cost_Efficiency_Ratio"] = df["Time_Saved_Hours_Per_Week"] / (df["Monthly_AI_Cost"] + 1.0)
df["AI_Dependency_Ratio"] = df["AI_Usage_Hours_Per_Day"] / (df["Work_or_Study_Hours_Per_Day"] + 0.1)
df["Satisfaction_x_Accuracy"] = df["Satisfaction_Score"] * df["Accuracy_Rating"]
df["Income_to_Cost_Ratio"] = df["Monthly_AI_Cost"] / (df["Monthly_Income"] + 1.0)
df["Purpose_Tool_Pair"] = df["AI_Purpose"] + "_" + df["AI_Tool"]
df["Purpose_Tool_Pair"] = df["AI_Purpose"] + "_" + df["AI_Tool"]
df["Modality_Count"] = (
    (df["Image_Gen_Usage"] == "Yes").astype(int)
    + (df["Audio_Gen_Usage"] == "Yes").astype(int)
    + (df["Video_Gen_Usage"] == "Yes").astype(int)
)

# 3. HEDEF DEĞİŞKEN VE ÖZELLİKLERİN AYRILMASI
X = df.drop(columns=["User_ID", "Tasks_Performed", "Would_Recommend"])

# Hedef sınıfı sayısal etiketlere (0, 1, 2) dönüştür (MLPClassifier uyumluluğu için)
classes = ["No", "Maybe", "Yes"]
le = LabelEncoder()
le.fit(classes)
y = le.transform(df["Would_Recommend"])

cat_cols = X.select_dtypes(include="object").columns.tolist()
num_cols = X.select_dtypes(exclude="object").columns.tolist()

# Train / Test Bölünmesi (%80 Eğitim, %20 Test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# 4. ÖN İŞLEME PİPELINE'I
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ]
)

# 5. KARŞILAŞTIRILACAK 5 FARKLI MODEL
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=16, min_samples_leaf=3, random_state=42),
    "Extra Trees": ExtraTreesClassifier(n_estimators=200, max_depth=18, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=180, max_depth=4, learning_rate=0.08, random_state=42),
    "MLP Neural Network": MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, early_stopping=True, random_state=42)
}

y_test_bin = label_binarize(y_test, classes=[0, 1, 2])

results = []
trained_pipelines = {}

print("Modeller eğitiliyor ve değerlendiriliyor...\n")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for name, clf in models.items():
    pipe = Pipeline([("prep", preprocessor), ("clf", clf)])
    
    # 5-Katlı Çapraz Doğrulama (Cross-Validation)
    cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy", n_jobs=-1)
    
    # Test seti eğitimi ve tahmini
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="macro")
    rec = recall_score(y_test, y_pred, average="macro")
    f1 = f1_score(y_test, y_pred, average="macro")
    roc_auc = roc_auc_score(y_test_bin, y_prob, multi_class="ovr", average="macro")
    
    results.append({
        "Model": name,
        "CV Accuracy (%)": round(cv_scores.mean() * 100, 2),
        "Test Accuracy (%)": round(acc * 100, 2),
        "Macro Precision": round(prec, 4),
        "Macro Recall": round(rec, 4),
        "Macro F1": round(f1, 4),
        "ROC-AUC (OvR)": round(roc_auc, 4)
    })
    trained_pipelines[name] = (pipe, y_pred, y_prob)

# 6. KARŞILAŞTIRMA TABLOSU
results_df = pd.DataFrame(results).sort_values(by="Test Accuracy (%)", ascending=False)
print("=" * 90)
print("MODEL KARŞILAŞTIRMA SONUÇLARI (TEST SETİ: 1.700 SATIR)")
print("=" * 90)
print(results_df.to_string(index=False))
print("=" * 90)

# En İyi Modeli Seç ve Detaylı Rapor Yazdır
best_model_name = results_df.iloc[0]["Model"]
best_pipe, best_pred, best_prob = trained_pipelines[best_model_name]

print(f"\nEN İYİ MODEL: {best_model_name}")
print("\nSınıf Bazlı Detaylı Sınıflandırma Raporu:")
print(classification_report(y_test, best_pred, target_names=le.classes_))

# En İyi Modeli ve LabelEncoder'ı Birlikte Kaydet
model_save_path = os.path.join(BASE_DIR, "best_ai_recommendation_model.joblib")
joblib.dump({"pipeline": best_pipe, "label_encoder": le}, model_save_path)
print(f"En iyi model kaydedildi -> {model_save_path}")

# 7. GÖRSELLEŞTİRME (3'LÜ ANALİZ GRAFİĞİ)
fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))

# Grafik A: Model Doğruluk Karşılaştırması
sns.barplot(data=results_df, x="Test Accuracy (%)", y="Model", palette="viridis", ax=axes[0])
axes[0].set_xlim(70, 95)
axes[0].set_title("Model Test Doğrulukları (%)")
for index, row in enumerate(results_df.itertuples()):
    axes[0].text(row._3 + 0.4, index, f"%{row._3:.2f}", va="center", fontweight="bold")

# Grafik B: En İyi Model için Karmaşıklık Matrisi (Confusion Matrix)
cm = confusion_matrix(y_test, best_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=le.classes_, yticklabels=le.classes_, ax=axes[1])
axes[1].set_title(f"Confusion Matrix ({best_model_name})")
axes[1].set_xlabel("Tahmin Edilen Sınıf")
axes[1].set_ylabel("Gerçek Sınıf")

# Grafik C: Çok Sınıflı ROC Eğrileri (One-vs-Rest)
colors = ["#f39c12", "#e74c3c", "#2ecc71"]
for i, (cls, color) in enumerate(zip(le.classes_, colors)):
    fpr, tpr, _ = roc_curve(y_test_bin[:, i], best_prob[:, i])
    roc_val = auc(fpr, tpr)
    axes[2].plot(fpr, tpr, color=color, lw=2, label=f"{cls} (AUC = {roc_val:.3f})")

axes[2].plot([0, 1], [0, 1], "k--", lw=1)
axes[2].set_title(f"Çok Sınıflı ROC Eğrileri ({best_model_name})")
axes[2].set_xlabel("False Positive Rate")
axes[2].set_ylabel("True Positive Rate")
axes[2].legend(loc="lower right")

plt.tight_layout()
plot_path = os.path.join(BASE_DIR, "model_analiz_sonuclari.png")
plt.savefig(plot_path, dpi=150)
print(f"Analiz grafikleri kaydedildi -> {plot_path}")
plt.show()