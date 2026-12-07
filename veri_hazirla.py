import os
import re
import numpy as np
import pandas as pd

# Proje dizini
BASE_DIR = r"D:\Python\whichAI"
INPUT_FILE = os.path.join(BASE_DIR, "AI_Usage_and_Impact_on_Students_and_Professionals.csv")
CLEAN_FILE = os.path.join(BASE_DIR, "AI_Usage_Cleaned_Base_288.csv")
SYNTH_FILE = os.path.join(BASE_DIR, "AI_Usage_Synthetic_8500.csv")

# 1. Ham veriyi oku ve 12 mükerrer satırı temizle
raw = pd.read_csv(INPUT_FILE)
df = raw.drop_duplicates().copy()

def parse_num(val):
    if pd.isna(val):
        return np.nan
    s = re.sub(r"[^\d\.\-]", "", str(val))
    try:
        return float(s) if s else np.nan
    except ValueError:
        return np.nan

num_cols = [
    "Age", "Monthly_Income", "AI_Usage_Hours_Per_Day", "Monthly_AI_Cost",
    "Productivity_Score", "Accuracy_Rating", "Satisfaction_Score",
    "Time_Saved_Hours_Per_Week", "Work_or_Study_Hours_Per_Day"
]

for c in num_cols:
    df[c] = df[c].apply(parse_num)

# Kategorik standardizasyon
df["Gender"] = df["Gender"].map({
    "Male": "Male", "male": "Male", "M": "Male", "MALE": "Male",
    "Female": "Female", "female": "Female", "F": "Female", "FEMALE": "Female",
    "Other": "Other", "other": "Other", "Non-binary": "Other"
})

df["Country"] = df["Country"].map({
    "United Kingdom": "United Kingdom", "U.K.": "United Kingdom",
    "United States": "United States", "United States of America": "United States",
    "Canada": "Canada", "canada": "Canada", "Brazil": "Brazil", "brazil": "Brazil",
    "France": "France", "france": "France", "Philippines": "Philippines", "philippines": "Philippines",
    "India": "India", "india": "India", "Pakistan": "Pakistan",
    "Australia": "Australia", "australia": "Australia", "Kenya": "Kenya", "Nigeria": "Nigeria", "Germany": "Germany"
})

df["Education_Level"] = df["Education_Level"].map({
    "Master's": "Master's", "MA/MSc": "Master's", "Masters": "Master's", "master's degree": "Master's",
    "Bachelor's": "Bachelor's", "BA/BSc": "Bachelor's", "Bachelors": "Bachelor's", "bachelor's degree": "Bachelor's",
    "Undergraduate": "Undergraduate", "undergrad": "Undergraduate",
    "High School": "High School", "high school": "High School", "HS": "High School",
    "Diploma": "Diploma", "PhD": "PhD", "Ph.D.": "PhD"
})

df["AI_Tool"] = df["AI_Tool"].map({
    "ChatGPT": "ChatGPT", "Chat GPT": "ChatGPT", "chatgpt": "ChatGPT", "Chatgpt": "ChatGPT",
    "Google Gemini": "Google Gemini", "Gemini": "Google Gemini", "gemini": "Google Gemini",
    "Microsoft Copilot": "Microsoft Copilot", "Copilot": "Microsoft Copilot", "copilot": "Microsoft Copilot",
    "Claude": "Claude", "claude": "Claude", "Perplexity AI": "Perplexity AI",
    "Meta AI": "Meta AI", "Grammarly": "Grammarly", "DeepSeek": "DeepSeek"
})

# Aykırı değer temizliği ve eksik veri doldurma
df.loc[df["Age"] > 70, "Age"] = np.nan
df.loc[(df["User_Type"] == "Student") & (df["Monthly_Income"] > 2000), "Monthly_Income"] = np.nan
df.loc[(df["User_Type"] == "Professional") & (df["Monthly_Income"] > 20000), "Monthly_Income"] = np.nan
df.loc[df["AI_Usage_Hours_Per_Day"] > 12, "AI_Usage_Hours_Per_Day"] = np.nan
df.loc[df["Work_or_Study_Hours_Per_Day"] > 16, "Work_or_Study_Hours_Per_Day"] = np.nan

for col in ["Gender", "Country", "AI_Tool", "AI_Purpose", "Would_Recommend"]:
    df[col] = df[col].fillna(df[col].mode()[0])

df["Education_Level"] = df.groupby("User_Type")["Education_Level"].transform(lambda x: x.fillna(x.mode()[0]))
df["Profession"] = df.groupby(["User_Type", "AI_Purpose"])["Profession"].transform(
    lambda x: x.fillna(x.mode()[0] if not x.mode().empty else "General")
)
df["Tasks_Performed"] = df.groupby("AI_Purpose")["Tasks_Performed"].transform(
    lambda x: x.fillna(x.mode()[0] if not x.mode().empty else "General AI assisted tasks")
)
df["Age"] = df.groupby("User_Type")["Age"].transform(lambda x: x.fillna(x.median()))
df["Monthly_Income"] = df.groupby(["User_Type", "Country"])["Monthly_Income"].transform(lambda x: x.fillna(x.median()))
df["Monthly_Income"] = df["Monthly_Income"].fillna(df.groupby("User_Type")["Monthly_Income"].transform("median"))

for col in [
    "AI_Usage_Hours_Per_Day", "Monthly_AI_Cost", "Productivity_Score",
    "Accuracy_Rating", "Satisfaction_Score", "Time_Saved_Hours_Per_Week", "Work_or_Study_Hours_Per_Day"
]:
    df[col] = df.groupby("User_Type")[col].transform(lambda x: x.fillna(x.median()))

df.to_csv(CLEAN_FILE, index=False)

# 2. Sentetik 8.500 satırlık veri seti üretimi (~%85-88 model doğruluğu kalibrasyonlu)
np.random.seed(42)
n_target = 8500
sampled = df.sample(n=n_target, replace=True, random_state=42).reset_index(drop=True)
sampled["User_ID"] = [f"U{i:05d}" for i in range(1, n_target + 1)]

sampled["Age"] = np.round(sampled["Age"] + np.random.normal(0, 2.2, n_target)).astype(int)
sampled.loc[sampled["User_Type"] == "Student", "Age"] = sampled.loc[sampled["User_Type"] == "Student", "Age"].clip(16, 28)
sampled.loc[sampled["User_Type"] == "Professional", "Age"] = sampled.loc[sampled["User_Type"] == "Professional", "Age"].clip(22, 65)

sampled["Work_or_Study_Hours_Per_Day"] = np.round((sampled["Work_or_Study_Hours_Per_Day"] + np.random.normal(0, 1.1, n_target)).clip(2.0, 14.0), 1)
sampled["AI_Usage_Hours_Per_Day"] = np.round((sampled["AI_Usage_Hours_Per_Day"] + np.random.normal(0, 0.75, n_target)).clip(0.3, 10.0), 1)

inc_mult = np.random.normal(1.0, 0.18, n_target).clip(0.5, 1.6)
sampled["Monthly_Income"] = np.round(sampled["Monthly_Income"] * inc_mult, 0).astype(int)
sampled.loc[sampled["User_Type"] == "Student", "Monthly_Income"] = sampled.loc[sampled["User_Type"] == "Student", "Monthly_Income"].clip(0, 1200)
sampled.loc[sampled["User_Type"] == "Professional", "Monthly_Income"] = sampled.loc[sampled["User_Type"] == "Professional", "Monthly_Income"].clip(250, 15000)

cost_tiers = np.array([0, 10, 20, 25, 30, 50, 100])
cost_shift = np.random.choice([0, 0, 0, 0, -10, 10, 20], size=n_target, p=[0.65, 0.05, 0.05, 0.05, 0.08, 0.08, 0.04])
sampled["Monthly_AI_Cost"] = [cost_tiers[np.argmin(np.abs(cost_tiers - v))] for v in (sampled["Monthly_AI_Cost"] + cost_shift).clip(0, 100)]

base_saved = 0.55 * sampled["Time_Saved_Hours_Per_Week"] + 0.45 * (sampled["AI_Usage_Hours_Per_Day"] * 2.1)
sampled["Time_Saved_Hours_Per_Week"] = np.round((base_saved + np.random.normal(0, 1.3, n_target)).clip(0.2, 22.0), 1)

acc_noise = np.random.choice([-1, 0, 0, 0, 1], size=n_target, p=[0.12, 0.25, 0.26, 0.25, 0.12])
sampled["Accuracy_Rating"] = (sampled["Accuracy_Rating"] + acc_noise).clip(1, 5).astype(int)

prod_signal = 2.2 + 0.48 * sampled["AI_Usage_Hours_Per_Day"] + 0.22 * sampled["Time_Saved_Hours_Per_Week"] + 0.25 * sampled["Accuracy_Rating"] + 0.01 * sampled["Monthly_AI_Cost"]
sampled["Productivity_Score"] = np.round((0.35 * sampled["Productivity_Score"] + 0.65 * prod_signal + np.random.normal(0, 0.95, n_target)).clip(1.0, 10.0), 1)

sat_signal = 1.8 + 0.48 * sampled["Productivity_Score"] + 0.55 * sampled["Accuracy_Rating"] - 0.012 * sampled["Monthly_AI_Cost"] + np.random.normal(0, 1.05, n_target)
sampled["Satisfaction_Score"] = np.round(sat_signal.clip(1, 10)).astype(int)

tools_list = df["AI_Tool"].unique()
swap_mask = np.random.rand(n_target) < 0.08
sampled.loc[swap_mask, "AI_Tool"] = np.random.choice(tools_list, size=swap_mask.sum())

price_penalty = np.where(sampled["User_Type"] == "Student", 0.032, 0.015) * sampled["Monthly_AI_Cost"]
synergy = np.where((sampled["Productivity_Score"] > 6.5) & (sampled["Accuracy_Rating"] >= 4), 0.65, 0.0)

utility = (
    0.85 * (sampled["Satisfaction_Score"] - 6.0)
    + 0.48 * (sampled["Productivity_Score"] - 5.2)
    + 0.45 * (sampled["Accuracy_Rating"] - 3.4)
    - price_penalty + synergy
    + 0.10 * (sampled["Time_Saved_Hours_Per_Week"] - 5.5)
    + np.where(sampled["AI_Tool"].isin(["ChatGPT", "Claude", "Google Gemini"]), 0.22, -0.08)
    + np.random.normal(0, 0.54, n_target)
)

sampled["Would_Recommend"] = np.where(
    utility <= np.quantile(utility, 0.24), "No",
    np.where(utility <= np.quantile(utility, 0.40), "Maybe", "Yes")
)

sampled.to_csv(SYNTH_FILE, index=False)
print("Başarıyla oluşturuldu:")
print("1 ->", CLEAN_FILE)
print("2 ->", SYNTH_FILE)