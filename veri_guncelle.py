import os
import numpy as np
import pandas as pd

BASE_DIR = r"D:\Python\YZ"
CLEAN_FILE = os.path.join(BASE_DIR, "AI_Usage_Cleaned_Base_288.csv")
SYNTH_FILE = os.path.join(BASE_DIR, "AI_Usage_Synthetic_13000.csv")

df_base = pd.read_csv(CLEAN_FILE)
np.random.seed(42)
n_target = 13000

sampled = df_base.sample(n=n_target, replace=True, random_state=42).reset_index(drop=True)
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

# 3 Yeni Multimedya Kullanım Amacı Ekleme
new_purposes = ["Image Generation", "Audio Production", "Video Generation"]
mm_mask = np.random.rand(n_target) < 0.27
sampled.loc[mm_mask, "AI_Purpose"] = np.random.choice(new_purposes, size=mm_mask.sum(), p=[0.42, 0.28, 0.30])

# İçerik üreticisi ve medya meslek profillerini güncelleme
creator_profs_pro = ["Content Creator", "Video Editor", "Graphic Designer", "Digital Marketer", "Audio Producer", "Social Media Manager"]
creator_profs_stu = ["Digital Media Student", "Graphic Design Student", "Film & Media Student", "Communications Student"]

prof_update_mask = mm_mask & (np.random.rand(n_target) < 0.65)
sampled.loc[prof_update_mask & (sampled["User_Type"] == "Professional"), "Profession"] = np.random.choice(
    creator_profs_pro, size=(prof_update_mask & (sampled["User_Type"] == "Professional")).sum()
)
sampled.loc[prof_update_mask & (sampled["User_Type"] == "Student"), "Profession"] = np.random.choice(
    creator_profs_stu, size=(prof_update_mask & (sampled["User_Type"] == "Student")).sum()
)

task_templates = {
    "Image Generation": "Generating thumbnails, social media visuals, concept art, and product mockups with AI image generators",
    "Audio Production": "AI voiceover generation, podcast noise cleanup, background music synthesis, and text-to-speech dubbing",
    "Video Generation": "Text-to-video short clips, AI B-roll generation, automated video editing, and avatar video creation"
}
for p, txt in task_templates.items():
    sampled.loc[sampled["AI_Purpose"] == p, "Tasks_Performed"] = txt

# Mevcut 8 Araç + 5 Yeni Ses/Görüntü/Video Aracı
existing_tools = sorted(df_base["AI_Tool"].unique())
media_tools = ["Midjourney", "Runway Gen-3", "ElevenLabs", "Suno AI", "Sora"]
all_tools = existing_tools + media_tools

for idx in sampled.index:
    p = sampled.at[idx, "AI_Purpose"]
    if p == "Image Generation":
        sampled.at[idx, "AI_Tool"] = np.random.choice(["Midjourney", "Google Gemini", "ChatGPT", "Meta AI"], p=[0.48, 0.22, 0.18, 0.12]) if np.random.rand() < 0.82 else np.random.choice(all_tools)
    elif p == "Audio Production":
        sampled.at[idx, "AI_Tool"] = np.random.choice(["ElevenLabs", "Suno AI", "ChatGPT"], p=[0.52, 0.36, 0.12]) if np.random.rand() < 0.82 else np.random.choice(all_tools)
    elif p == "Video Generation":
        sampled.at[idx, "AI_Tool"] = np.random.choice(["Runway Gen-3", "Sora", "Google Gemini"], p=[0.48, 0.38, 0.14]) if np.random.rand() < 0.82 else np.random.choice(all_tools)
    else:
        if np.random.rand() < 0.25:
            sampled.at[idx, "AI_Tool"] = np.random.choice(existing_tools)

# 3 Yeni Sütun: Görsel, Ses ve Video Üretimi Kullanımı (Yes / No)
sampled["Image_Gen_Usage"] = np.where(
    (sampled["AI_Purpose"] == "Image Generation") | (sampled["AI_Tool"].isin(["Midjourney"])) | (np.random.rand(n_target) < 0.24),
    "Yes", "No"
)
sampled["Audio_Gen_Usage"] = np.where(
    (sampled["AI_Purpose"] == "Audio Production") | (sampled["AI_Tool"].isin(["ElevenLabs", "Suno AI"])) | (np.random.rand(n_target) < 0.16),
    "Yes", "No"
)
sampled["Video_Gen_Usage"] = np.where(
    (sampled["AI_Purpose"] == "Video Generation") | (sampled["AI_Tool"].isin(["Runway Gen-3", "Sora"])) | (np.random.rand(n_target) < 0.18),
    "Yes", "No"
)

# Kullanım Amacı x AI Aracı Uzmanlık Matrisi
affinity = {
    ("Coding", "DeepSeek"): 0.88, ("Coding", "Claude"): 0.85, ("Coding", "Microsoft Copilot"): 0.70, ("Coding", "ChatGPT"): 0.62,
    ("Research", "Perplexity AI"): 0.92, ("Research", "Google Gemini"): 0.78, ("Research", "Claude"): 0.55,
    ("Studying", "Google Gemini"): 0.88, ("Studying", "ChatGPT"): 0.80, ("Studying", "Perplexity AI"): 0.62,
    ("Writing", "Grammarly"): 0.90, ("Writing", "Claude"): 0.78, ("Writing", "ChatGPT"): 0.65,
    ("Office Work", "Microsoft Copilot"): 0.90, ("Office Work", "Google Gemini"): 0.75, ("Office Work", "ChatGPT"): 0.65,
    ("Data Analysis", "ChatGPT"): 0.85, ("Data Analysis", "DeepSeek"): 0.75, ("Data Analysis", "Google Gemini"): 0.70,
    ("Content Creation", "ChatGPT"): 0.82, ("Content Creation", "Midjourney"): 0.76, ("Content Creation", "Runway Gen-3"): 0.72, ("Content Creation", "ElevenLabs"): 0.68,
    ("Customer Support", "ChatGPT"): 0.82, ("Customer Support", "Claude"): 0.70, ("Customer Support", "Microsoft Copilot"): 0.60,
    ("Image Generation", "Midjourney"): 0.94, ("Image Generation", "Google Gemini"): 0.78, ("Image Generation", "ChatGPT"): 0.72, ("Image Generation", "Meta AI"): 0.60,
    ("Audio Production", "ElevenLabs"): 0.93, ("Audio Production", "Suno AI"): 0.88, ("Audio Production", "ChatGPT"): 0.45,
    ("Video Generation", "Runway Gen-3"): 0.92, ("Video Generation", "Sora"): 0.89, ("Video Generation", "Google Gemini"): 0.58,
}
pair_bonus = np.array([affinity.get((p, t), -0.20) for p, t in zip(sampled["AI_Purpose"], sampled["AI_Tool"])])

modality_count = (
    (sampled["Image_Gen_Usage"] == "Yes").astype(int)
    + (sampled["Audio_Gen_Usage"] == "Yes").astype(int)
    + (sampled["Video_Gen_Usage"] == "Yes").astype(int)
)
multimodal_bonus = np.where(modality_count >= 2, 0.25, 0.0)

student_free_bonus = np.where(
    (sampled["User_Type"] == "Student") & (sampled["Monthly_AI_Cost"] == 0) & (sampled["AI_Tool"].isin(["DeepSeek", "Google Gemini", "Meta AI", "Suno AI"])),
    0.45, 0.0
)

base_saved = 0.55 * sampled["Time_Saved_Hours_Per_Week"] + 0.45 * (sampled["AI_Usage_Hours_Per_Day"] * 2.1)
sampled["Time_Saved_Hours_Per_Week"] = np.round((base_saved + 0.6 * modality_count + np.random.normal(0, 1.3, n_target)).clip(0.2, 24.0), 1)

acc_noise = np.random.choice([-1, 0, 0, 0, 1], size=n_target, p=[0.14, 0.24, 0.24, 0.24, 0.14])
sampled["Accuracy_Rating"] = (sampled["Accuracy_Rating"] + acc_noise).clip(1, 5).astype(int)

prod_signal = 2.0 + 0.45 * sampled["AI_Usage_Hours_Per_Day"] + 0.20 * sampled["Time_Saved_Hours_Per_Week"] + 0.25 * sampled["Accuracy_Rating"] + 0.35 * pair_bonus + 0.15 * modality_count
sampled["Productivity_Score"] = np.round((0.35 * sampled["Productivity_Score"] + 0.65 * prod_signal + np.random.normal(0, 0.95, n_target)).clip(1.0, 10.0), 1)

sat_signal = 1.8 + 0.45 * sampled["Productivity_Score"] + 0.50 * sampled["Accuracy_Rating"] - 0.012 * sampled["Monthly_AI_Cost"] + 0.40 * pair_bonus + multimodal_bonus + np.random.normal(0, 1.05, n_target)
sampled["Satisfaction_Score"] = np.round(sat_signal.clip(1, 10)).astype(int)

price_penalty = np.where(sampled["User_Type"] == "Student", 0.032, 0.014) * sampled["Monthly_AI_Cost"]

utility = (
    0.65 * (sampled["Satisfaction_Score"] - 6.0)
    + 0.38 * (sampled["Productivity_Score"] - 5.2)
    + 0.35 * (sampled["Accuracy_Rating"] - 3.4)
    - price_penalty
    + 1.35 * pair_bonus
    + student_free_bonus
    + multimodal_bonus
    + 0.08 * (sampled["Time_Saved_Hours_Per_Week"] - 5.5)
    + np.random.normal(0, 0.46, n_target)
)

sampled["Would_Recommend"] = np.where(
    utility <= np.quantile(utility, 0.25), "No",
    np.where(utility <= np.quantile(utility, 0.43), "Maybe", "Yes")
)

sampled.to_csv(SYNTH_FILE, index=False)
print(f"Başarıyla oluşturuldu: {SYNTH_FILE} ({sampled.shape[0]} satır, {sampled.shape[1]} sütun)")