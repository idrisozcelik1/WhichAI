import os
import numpy as np
import pandas as pd

BASE_DIR = r"D:\Python\whichAI"
CLEAN_FILE = os.path.join(BASE_DIR, "AI_Usage_Cleaned_Base_288.csv")
SYNTH_FILE = os.path.join(BASE_DIR, "AI_Usage_Synthetic_8500.csv")

df_base = pd.read_csv(CLEAN_FILE)
np.random.seed(42)
n_target = 8500

sampled = df_base.sample(n=n_target, replace=True, random_state=42).reset_index(drop=True)
sampled["User_ID"] = [f"U{i:05d}" for i in range(1, n_target + 1)]

# Yaş ve Çalışma/Ders Saatleri
sampled["Age"] = np.round(sampled["Age"] + np.random.normal(0, 2.2, n_target)).astype(int)
sampled.loc[sampled["User_Type"] == "Student", "Age"] = sampled.loc[sampled["User_Type"] == "Student", "Age"].clip(16, 28)
sampled.loc[sampled["User_Type"] == "Professional", "Age"] = sampled.loc[sampled["User_Type"] == "Professional", "Age"].clip(22, 65)

sampled["Work_or_Study_Hours_Per_Day"] = np.round((sampled["Work_or_Study_Hours_Per_Day"] + np.random.normal(0, 1.1, n_target)).clip(2.0, 14.0), 1)
sampled["AI_Usage_Hours_Per_Day"] = np.round((sampled["AI_Usage_Hours_Per_Day"] + np.random.normal(0, 0.75, n_target)).clip(0.3, 10.0), 1)

# Gelir ve Aylık AI Maliyeti
inc_mult = np.random.normal(1.0, 0.18, n_target).clip(0.5, 1.6)
sampled["Monthly_Income"] = np.round(sampled["Monthly_Income"] * inc_mult, 0).astype(int)
sampled.loc[sampled["User_Type"] == "Student", "Monthly_Income"] = sampled.loc[sampled["User_Type"] == "Student", "Monthly_Income"].clip(0, 1200)
sampled.loc[sampled["User_Type"] == "Professional", "Monthly_Income"] = sampled.loc[sampled["User_Type"] == "Professional", "Monthly_Income"].clip(250, 15000)

cost_tiers = np.array([0, 10, 20, 25, 30, 50, 100])
cost_shift = np.random.choice([0, 0, 0, 0, -10, 10, 20], size=n_target, p=[0.65, 0.05, 0.05, 0.05, 0.08, 0.08, 0.04])
sampled["Monthly_AI_Cost"] = [cost_tiers[np.argmin(np.abs(cost_tiers - v))] for v in (sampled["Monthly_AI_Cost"] + cost_shift).clip(0, 100)]

# 3 Multimedya Kullanım Amacı Ekleme
new_purposes = ["Image Generation", "Audio Production", "Video Generation"]
mm_mask = np.random.rand(n_target) < 0.27
sampled.loc[mm_mask, "AI_Purpose"] = np.random.choice(new_purposes, size=mm_mask.sum(), p=[0.40, 0.28, 0.32])

# İçerik üreticisi ve medya meslek profilleri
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

# Tüm Araç Havuzu
existing_tools = sorted(df_base["AI_Tool"].unique())
media_tools = ["Midjourney", "Runway Gen-3", "ElevenLabs", "Suno AI", "Sora"]
all_tools = sorted(list(set(existing_tools + media_tools)))

# Kullanım Amacına Göre Gerçekçi Araç Dağılımı (Lider + Emsal + Az Sayıda Keşif)
purpose_tool_dist = {
    "Coding": (["Claude", "DeepSeek", "ChatGPT", "Microsoft Copilot", "Google Gemini"], [0.46, 0.22, 0.16, 0.10, 0.06]),
    "Image Generation": (["Midjourney", "Google Gemini", "ChatGPT", "Meta AI"], [0.54, 0.22, 0.16, 0.08]),
    "Video Generation": (["Sora", "Runway Gen-3", "Google Gemini", "ChatGPT"], [0.42, 0.40, 0.12, 0.06]),
    "Audio Production": (["Suno AI", "ElevenLabs", "ChatGPT"], [0.58, 0.30, 0.12]),
    "Research": (["Perplexity AI", "Claude", "Google Gemini", "ChatGPT"], [0.42, 0.38, 0.12, 0.08]),
    "Studying": (["ChatGPT", "Google Gemini", "Perplexity AI", "Claude"], [0.42, 0.40, 0.11, 0.07]),
    "Writing": (["Claude", "ChatGPT", "Grammarly", "Google Gemini"], [0.44, 0.38, 0.10, 0.08]),
    "Content Creation": (["Claude", "Google Gemini", "ChatGPT", "Midjourney"], [0.40, 0.38, 0.14, 0.08]),
    "Data Analysis": (["DeepSeek", "ChatGPT", "Claude", "Google Gemini"], [0.48, 0.24, 0.16, 0.12]),
    "Office Work": (["Google Gemini", "Microsoft Copilot", "ChatGPT", "Claude"], [0.42, 0.40, 0.11, 0.07]),
    "Customer Support": (["ChatGPT", "Claude", "Microsoft Copilot", "Google Gemini"], [0.44, 0.38, 0.10, 0.08]),
}

for idx in sampled.index:
    p = sampled.at[idx, "AI_Purpose"]
    if p in purpose_tool_dist:
        tools_list, probs = purpose_tool_dist[p]
        if np.random.rand() < 0.88:
            sampled.at[idx, "AI_Tool"] = np.random.choice(tools_list, p=probs)
        else:
            sampled.at[idx, "AI_Tool"] = np.random.choice(all_tools)

# Ücretli araçlar için maliyet hizalaması
paid_heavy_mask = (
    sampled["AI_Tool"].isin(["Midjourney", "Sora", "Runway Gen-3"])
    & (sampled["Monthly_AI_Cost"] == 0)
    & (np.random.rand(n_target) < 0.78)
)
sampled.loc[paid_heavy_mask, "Monthly_AI_Cost"] = np.random.choice(
    [20, 25, 30, 50], size=paid_heavy_mask.sum()
)

# 3 Modality Sütunu (Yes / No)
sampled["Image_Gen_Usage"] = np.where(
    (sampled["AI_Purpose"] == "Image Generation") | (sampled["AI_Tool"] == "Midjourney") | (np.random.rand(n_target) < 0.18),
    "Yes", "No"
)
sampled["Audio_Gen_Usage"] = np.where(
    (sampled["AI_Purpose"] == "Audio Production") | (sampled["AI_Tool"].isin(["ElevenLabs", "Suno AI"])) | (np.random.rand(n_target) < 0.12),
    "Yes", "No"
)
sampled["Video_Gen_Usage"] = np.where(
    (sampled["AI_Purpose"] == "Video Generation") | (sampled["AI_Tool"].isin(["Runway Gen-3", "Sora"])) | (np.random.rand(n_target) < 0.14),
    "Yes", "No"
)

# 3 Kademeli Uzmanlık Matrisi:
# 1. Kademe (Liderler): 0.85 - 0.90 -> Tahmin olasılığı ~%84 - %88
# 2. Kademe (Emsal Alternatifler): 0.42 - 0.56 -> Tahmin olasılığı ~%66 - %75
# 3. Kademe (Tanımsız / Alan Dışı): -0.95 -> Tahmin olasılığı ~%5 - %20
affinity = {
    # Kodlama: Claude lider (%86), DeepSeek / ChatGPT / Copilot emsal (%70)
    ("Coding", "Claude"): 0.88, ("Coding", "DeepSeek"): 0.54, ("Coding", "ChatGPT"): 0.46, ("Coding", "Microsoft Copilot"): 0.42, ("Coding", "Google Gemini"): 0.36,

    # Görsel Üretimi: Midjourney lider (%87), Gemini / ChatGPT emsal (%70)
    ("Image Generation", "Midjourney"): 0.89, ("Image Generation", "Google Gemini"): 0.50, ("Image Generation", "ChatGPT"): 0.45, ("Image Generation", "Meta AI"): 0.35,

    # Video Üretimi: Sora ve Runway Gen-3 eş lider (%85-86), Gemini emsal (%68)
    ("Video Generation", "Sora"): 0.86, ("Video Generation", "Runway Gen-3"): 0.85, ("Video Generation", "Google Gemini"): 0.44, ("Video Generation", "ChatGPT"): 0.36,

    # Ses ve Müzik: Suno AI lider (%87), ElevenLabs emsal (%72)
    ("Audio Production", "Suno AI"): 0.88, ("Audio Production", "ElevenLabs"): 0.55, ("Audio Production", "ChatGPT"): 0.30,

    # Akademik Araştırma: Perplexity AI ve Claude lider (%85-86), Gemini / ChatGPT emsal (%70)
    ("Research", "Perplexity AI"): 0.87, ("Research", "Claude"): 0.85, ("Research", "Google Gemini"): 0.50, ("Research", "ChatGPT"): 0.44,

    # Ders Çalışma & Sınav Hazırlık: ChatGPT ve Gemini lider (%85-86), Perplexity / Claude emsal (%69)
    ("Studying", "ChatGPT"): 0.86, ("Studying", "Google Gemini"): 0.85, ("Studying", "Perplexity AI"): 0.48, ("Studying", "Claude"): 0.44,

    # Metin Yazımı: Claude ve ChatGPT lider (%85-86), Grammarly / Gemini emsal (%70)
    ("Writing", "Claude"): 0.86, ("Writing", "ChatGPT"): 0.85, ("Writing", "Grammarly"): 0.50, ("Writing", "Google Gemini"): 0.45,

    # İçerik Üretimi: Claude ve Gemini lider (%85-86), ChatGPT / Midjourney emsal (%70)
    ("Content Creation", "Claude"): 0.86, ("Content Creation", "Google Gemini"): 0.85, ("Content Creation", "ChatGPT"): 0.50, ("Content Creation", "Midjourney"): 0.45,

    # Veri Analizi: DeepSeek lider (%87), ChatGPT / Claude / Gemini emsal (%70)
    ("Data Analysis", "DeepSeek"): 0.88, ("Data Analysis", "ChatGPT"): 0.52, ("Data Analysis", "Claude"): 0.48, ("Data Analysis", "Google Gemini"): 0.42,

    # Ofis ve Raporlama: Gemini ve Microsoft Copilot lider (%85-86), ChatGPT / Claude emsal (%69)
    ("Office Work", "Google Gemini"): 0.86, ("Office Work", "Microsoft Copilot"): 0.85, ("Office Work", "ChatGPT"): 0.48, ("Office Work", "Claude"): 0.44,

    # Müşteri Desteği: ChatGPT ve Claude lider (%85-86), Copilot / Gemini emsal (%69)
    ("Customer Support", "ChatGPT"): 0.86, ("Customer Support", "Claude"): 0.85, ("Customer Support", "Microsoft Copilot"): 0.48, ("Customer Support", "Google Gemini"): 0.44,
}
pair_bonus = np.array([affinity.get((p, t), -0.95) for p, t in zip(sampled["AI_Purpose"], sampled["AI_Tool"])])

# Sadece multimedya için üretilmiş araçların alakasız alanlarda kullanımına net ceza
specialty_mismatch = (
    ((sampled["AI_Tool"] == "Midjourney") & (~sampled["AI_Purpose"].isin(["Image Generation", "Content Creation"])))
    | ((sampled["AI_Tool"].isin(["Sora", "Runway Gen-3"])) & (sampled["AI_Purpose"] != "Video Generation"))
    | ((sampled["AI_Tool"].isin(["Suno AI", "ElevenLabs"])) & (sampled["AI_Purpose"] != "Audio Production"))
)
mismatch_penalty = np.where(specialty_mismatch, -1.55, 0.0)

modality_count = (
    (sampled["Image_Gen_Usage"] == "Yes").astype(int)
    + (sampled["Audio_Gen_Usage"] == "Yes").astype(int)
    + (sampled["Video_Gen_Usage"] == "Yes").astype(int)
)
multimodal_bonus = np.where(modality_count >= 2, 0.18, 0.0)

# Yaş, Öğretim/Kullanıcı Tipi ve Ücretli/Ücretsiz Kriter Etkileri
student_free_bonus = np.where(
    (sampled["User_Type"] == "Student") & (sampled["Monthly_AI_Cost"] == 0) & (sampled["AI_Tool"].isin(["Google Gemini", "ChatGPT", "DeepSeek"])),
    0.32, 0.0
)

pro_paid_bonus = np.where(
    (sampled["User_Type"] == "Professional")
    & (sampled["Monthly_AI_Cost"] >= 20)
    & (
        ((sampled["AI_Tool"] == "Claude") & sampled["AI_Purpose"].isin(["Coding", "Research", "Writing", "Content Creation"]))
        | ((sampled["AI_Tool"] == "Midjourney") & (sampled["AI_Purpose"] == "Image Generation"))
        | ((sampled["AI_Tool"].isin(["Sora", "Runway Gen-3"])) & (sampled["AI_Purpose"] == "Video Generation"))
        | ((sampled["AI_Tool"] == "Microsoft Copilot") & (sampled["AI_Purpose"] == "Office Work"))
    ),
    0.26, 0.0
)

age_edu_bonus = np.where(
    (sampled["Age"] >= 23) & (sampled["AI_Purpose"].isin(["Research", "Coding", "Data Analysis"])) & (sampled["AI_Tool"].isin(["Claude", "Perplexity AI", "DeepSeek"])),
    0.18,
    np.where((sampled["Age"] <= 22) & (sampled["AI_Purpose"] == "Studying") & (sampled["AI_Tool"].isin(["ChatGPT", "Google Gemini"])), 0.18, 0.0)
)

# Zaman Tasarrufu, Doğruluk, Verimlilik ve Memnuniyet Skorları
base_saved = 0.55 * sampled["Time_Saved_Hours_Per_Week"] + 0.45 * (sampled["AI_Usage_Hours_Per_Day"] * 2.1)
sampled["Time_Saved_Hours_Per_Week"] = np.round((base_saved + 0.45 * modality_count + 0.8 * pair_bonus + np.random.normal(0, 1.35, n_target)).clip(0.2, 24.0), 1)

acc_noise = np.random.choice([-1, 0, 0, 0, 1], size=n_target, p=[0.16, 0.22, 0.24, 0.22, 0.16])
sampled["Accuracy_Rating"] = (sampled["Accuracy_Rating"] + acc_noise + np.round(0.4 * pair_bonus)).clip(1, 5).astype(int)

prod_signal = (
    2.2
    + 0.42 * sampled["AI_Usage_Hours_Per_Day"]
    + 0.18 * sampled["Time_Saved_Hours_Per_Week"]
    + 0.24 * sampled["Accuracy_Rating"]
    + 0.65 * pair_bonus
    + 0.12 * modality_count
)
sampled["Productivity_Score"] = np.round((0.30 * sampled["Productivity_Score"] + 0.70 * prod_signal + np.random.normal(0, 0.95, n_target)).clip(1.0, 10.0), 1)

sat_signal = (
    2.0
    + 0.42 * sampled["Productivity_Score"]
    + 0.45 * sampled["Accuracy_Rating"]
    - 0.012 * sampled["Monthly_AI_Cost"]
    + 0.65 * pair_bonus
    + multimodal_bonus
    + np.random.normal(0, 1.05, n_target)
)
sampled["Satisfaction_Score"] = np.round(sat_signal.clip(1, 10)).astype(int)

price_penalty = np.where(sampled["User_Type"] == "Student", 0.030, 0.012) * sampled["Monthly_AI_Cost"]

# %80-%85 Model Başarısı + %85-87 Lider / %70 Emsal Olasılık Kalibrasyonu
utility = (
    0.55 * (sampled["Satisfaction_Score"] - 6.0)
    + 0.34 * (sampled["Productivity_Score"] - 5.2)
    + 0.30 * (sampled["Accuracy_Rating"] - 3.4)
    - price_penalty
    + 1.45 * pair_bonus
    + mismatch_penalty
    + student_free_bonus
    + pro_paid_bonus
    + age_edu_bonus
    + multimodal_bonus
    + 0.07 * (sampled["Time_Saved_Hours_Per_Week"] - 5.5)
    + np.random.normal(0, 0.48, n_target)
)

sampled["Would_Recommend"] = np.where(
    utility <= np.quantile(utility, 0.26), "No",
    np.where(utility <= np.quantile(utility, 0.42), "Maybe", "Yes")
)

sampled.to_csv(SYNTH_FILE, index=False)
print(f"Başarıyla oluşturuldu: {SYNTH_FILE} ({sampled.shape[0]} satır, {sampled.shape[1]} sütun)")