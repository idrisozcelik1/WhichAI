
import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# Sayfa Yapılandırması
st.set_page_config(
    page_title="Yapay Zeka Araç & Verimlilik Danışmanı",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Açık Tema ve CSS Tasarımı
st.markdown(
    """
    <style>
    .stApp {
        background-color: #ffffff;
        color: #111827;
    }

    section[data-testid="stSidebar"] {
        background-color: #f4f6f9;
    }

    html, body, [class*="css"] {
        font-size: 18px !important;
        color: #111827 !important;
    }

    h1 {
        font-size: 2.3rem !important;
        font-weight: 800 !important;
        color: #0f172a !important;
    }

    h2, h3 {
        font-size: 1.55rem !important;
        font-weight: 700 !important;
        color: #1e293b !important;
    }

    section[data-testid="stSidebar"] label {
        font-size: 1.08rem !important;
        font-weight: 600 !important;
        color: #1e293b !important;
    }

    div[data-testid="stMetric"] {
        background-color: #f8fafc;
        border: 1px solid #cbd5e1;
        border-radius: 12px;
        padding: 16px 20px;
        box-shadow: 0 2px 6px rgba(0,0,0,0.04);
    }

    div[data-testid="stMetricLabel"] {
        font-size: 1.05rem !important;
        font-weight: 600 !important;
        color: #475569 !important;
    }

    div[data-testid="stMetricValue"] {
        font-size: 1.9rem !important;
        font-weight: 800 !important;
        color: #0f172a !important;
    }

    div[data-testid="stDataFrame"] {
        font-size: 1.05rem !important;
    }
    </style>
    """,
    unsafe_allow_html=True
)


# Dosya Yolları
BASE_DIR = r"D:\Python\YZ"

MODEL_PATH = os.path.join(
    BASE_DIR,
    "best_ai_recommendation_model.joblib"
)

DATA_PATH = os.path.join(
    BASE_DIR,
    "AI_Usage_Synthetic_8500.csv"
)


# Model ve Veri Setini Yükleme
@st.cache_resource
def load_assets():

    bundle = joblib.load(MODEL_PATH)
    df = pd.read_csv(DATA_PATH)

    pair_stats = (
        df.groupby(["AI_Purpose", "AI_Tool"])[
            [
                "Productivity_Score",
                "Accuracy_Rating",
                "Satisfaction_Score",
                "Time_Saved_Hours_Per_Week"
            ]
        ]
        .mean()
        .to_dict(orient="index")
    )

    return (
        bundle["pipeline"],
        bundle["label_encoder"],
        df,
        pair_stats
    )


try:
    pipeline, le, df, pair_stats = load_assets()

except Exception as e:

    st.error(
        "Model veya 8.500 satırlık veri seti yüklenemedi. "
        "Lütfen önce veri_guncelle.py ve model_karsilastirma.py "
        f"dosyalarını çalıştırın.\nHata: {e}"
    )

    st.stop()


# Kullanıcı Bilgileri
USER_TYPE_MAP = {
    "Öğrenci": "Student",
    "Profesyonel / Çalışan": "Professional"
}

GENDER_MAP = {
    "Erkek": "Male",
    "Kadın": "Female",
    "Diğer": "Other"
}

EDU_MAP = {
    "Lise": "High School",
    "Üniversite (Devam Ediyor)": "Undergraduate",
    "Lisans Mezunu": "Bachelor's",
    "Yüksek Lisans": "Master's",
    "Doktora": "PhD",
    "Ön Lisans / Sertifika": "Diploma"
}

PURPOSE_MAP = {
    "Kodlama & Yazılım": "Coding",
    "Görsel Üretimi (Tasarım / Thumbnail)": "Image Generation",
    "Video Üretimi & Kurgu": "Video Generation",
    "Ses & Müzik Üretimi": "Audio Production",
    "Akademik Araştırma": "Research",
    "Ders Çalışma & Sınav Hazırlık": "Studying",
    "Metin Yazımı & Düzenleme": "Writing",
    "İçerik Üretimi (Genel Sosyal Medya)": "Content Creation",
    "Veri Analizi": "Data Analysis",
    "Ofis & Raporlama İşleri": "Office Work",
    "Müşteri Desteği": "Customer Support"
}


# Kullanıcı Profilini Model Girdisine Dönüştürme
def build_profile_row(
    user_type_en,
    gender_en,
    age,
    edu_en,
    tool_name,
    purpose_en,
    ai_hours,
    monthly_cost,
    img_gen,
    aud_gen,
    vid_gen
):

    is_media_only_mismatch = (
        (
            tool_name == "Midjourney"
            and purpose_en not in [
                "Image Generation",
                "Content Creation"
            ]
        )
        or (
            tool_name in ["Sora", "Runway Gen-3"]
            and purpose_en != "Video Generation"
        )
        or (
            tool_name in ["Suno AI", "ElevenLabs"]
            and purpose_en != "Audio Production"
        )
    )

    fallback_stats = (
        {
            "Productivity_Score": 2.4,
            "Accuracy_Rating": 1.5,
            "Satisfaction_Score": 2.5,
            "Time_Saved_Hours_Per_Week": 1.2
        }
        if is_media_only_mismatch
        else {
            "Productivity_Score": 4.2,
            "Accuracy_Rating": 2.8,
            "Satisfaction_Score": 4.5,
            "Time_Saved_Hours_Per_Week": 3.5
        }
    )

    stats = pair_stats.get(
        (purpose_en, tool_name),
        fallback_stats
    )

    modality_count = (
        int(img_gen == "Yes")
        + int(aud_gen == "Yes")
        + int(vid_gen == "Yes")
    )

    usage_factor = np.clip(
        ai_hours / 2.5,
        0.45,
        2.2
    )

    est_time_saved = round(
        float(
            np.clip(
                stats["Time_Saved_Hours_Per_Week"] * usage_factor
                + 0.4 * modality_count,
                0.5,
                24.0
            )
        ),
        1
    )

    est_productivity = round(
        float(
            np.clip(
                stats["Productivity_Score"]
                * (0.82 + 0.12 * usage_factor),
                1.0,
                10.0
            )
        ),
        1
    )

    est_accuracy = int(
        np.clip(
            round(stats["Accuracy_Rating"]),
            1,
            5
        )
    )

    cost_effect = (
        -0.025 * monthly_cost
        if user_type_en == "Student"
        else -0.008 * monthly_cost
    )

    est_satisfaction = int(
        np.clip(
            round(stats["Satisfaction_Score"] + cost_effect + 0.25),
            1,
            10
        )
    )

    default_profession = (
        "Computer Science Student"
        if user_type_en == "Student"
        else "Content Creator"
    )

    default_income = (
        250
        if user_type_en == "Student"
        else 3500
    )

    default_work_hours = (
        6.5
        if user_type_en == "Student"
        else 8.0
    )

    row_dict = {
        "Age": age,
        "Gender": gender_en,
        "Country": "United States",
        "User_Type": user_type_en,
        "Education_Level": edu_en,
        "Profession": default_profession,
        "Monthly_Income": default_income,
        "AI_Tool": tool_name,
        "AI_Purpose": purpose_en,
        "AI_Usage_Hours_Per_Day": ai_hours,
        "Monthly_AI_Cost": monthly_cost,
        "Productivity_Score": est_productivity,
        "Accuracy_Rating": est_accuracy,
        "Satisfaction_Score": est_satisfaction,
        "Time_Saved_Hours_Per_Week": est_time_saved,
        "Work_or_Study_Hours_Per_Day": default_work_hours,
        "Image_Gen_Usage": img_gen,
        "Audio_Gen_Usage": aud_gen,
        "Video_Gen_Usage": vid_gen
    }

    sample = pd.DataFrame([row_dict])

    sample["Cost_Efficiency_Ratio"] = (
        sample["Time_Saved_Hours_Per_Week"]
        / (sample["Monthly_AI_Cost"] + 1.0)
    )

    sample["AI_Dependency_Ratio"] = (
        sample["AI_Usage_Hours_Per_Day"]
        / (sample["Work_or_Study_Hours_Per_Day"] + 0.1)
    )

    sample["Satisfaction_x_Accuracy"] = (
        sample["Satisfaction_Score"]
        * sample["Accuracy_Rating"]
    )

    sample["Income_to_Cost_Ratio"] = (
        sample["Monthly_AI_Cost"]
        / (sample["Monthly_Income"] + 1.0)
    )

    sample["Purpose_Tool_Pair"] = (
        sample["AI_Purpose"]
        + "_"
        + sample["AI_Tool"]
    )

    sample["Modality_Count"] = modality_count

    return sample


# ==========================================================
# ANA EKRAN
# ==========================================================

st.title(
    "🤖 Yapay Zeka Araç Öneri & Verimlilik Analiz Sistemi"
)

st.divider()


# ==========================================================
# SOL PANEL: KULLANICI GİRDİLERİ
# ==========================================================

st.sidebar.header("📋 Kullanıcı Profili")

user_type_tr = st.sidebar.selectbox(
    "Kullanıcı Tipi",
    list(USER_TYPE_MAP.keys())
)

user_type_en = USER_TYPE_MAP[user_type_tr]

gender_tr = st.sidebar.radio(
    "Cinsiyet",
    ["Erkek", "Kadın", "Diğer"],
    horizontal=True
)

age = st.sidebar.slider(
    "Yaş",
    16,
    65,
    22 if user_type_en == "Student" else 30
)

edu_tr = st.sidebar.selectbox(
    "Eğitim Durumu",
    list(EDU_MAP.keys()),
    index=1 if user_type_en == "Student" else 2
)


st.sidebar.header("⚙️ Yapay Zeka Tercihleri")

unique_tools = sorted(
    df["AI_Tool"].unique()
)

ai_tool = st.sidebar.selectbox(
    "Değerlendirilecek AI Aracı",
    unique_tools
)

purpose_tr = st.sidebar.selectbox(
    "Ana Kullanım Amacı",
    list(PURPOSE_MAP.keys())
)

purpose_en = PURPOSE_MAP[purpose_tr]


# Multimedya seçenekleri arayüzden kaldırıldı.
# Modelin beklediği özellikler korunuyor.
use_img = "No"
use_aud = "No"
use_vid = "No"


ai_hours = st.sidebar.slider(
    "Günlük AI Kullanımı (Saat)",
    0.5,
    10.0,
    2.5,
    0.5
)

monthly_cost = st.sidebar.select_slider(
    "Aylık Bütçe ($)",
    options=[0, 10, 20, 25, 30, 50, 100],
    value=10 if user_type_en == "Student" else 20
)


# ==========================================================
# SEÇİLEN ARAÇ İÇİN TAHMİN
# ==========================================================

X_input = build_profile_row(
    user_type_en,
    GENDER_MAP[gender_tr],
    age,
    EDU_MAP[edu_tr],
    ai_tool,
    purpose_en,
    ai_hours,
    monthly_cost,
    use_img,
    use_aud,
    use_vid
)

pred_idx = pipeline.predict(X_input)[0]

pred_label = le.inverse_transform(
    [pred_idx]
)[0]

probs = pipeline.predict_proba(X_input)[0]

prob_dict = dict(
    zip(le.classes_, probs)
)


# ==========================================================
# ÜST METRİK KARTLARI
# ==========================================================

col1, col2, col3 = st.columns(3)

label_tr = {
    "Yes": "Uygun / Tavsiye Edilir ✅",
    "Maybe": "Orta / Koşullu ⚠️",
    "No": "Uygun Değil ❌"
}

col1.metric(
    "Sistem Kararı",
    label_tr[pred_label]
)

col2.metric(
    "Tavsiye Olasılığı",
    f"%{prob_dict['Yes'] * 100:.1f}"
)

col3.metric(
    "Beklenen Verimlilik",
    f"{X_input['Productivity_Score'].values[0]:.1f} / 10"
)

st.divider()


# ==========================================================
# ORTA BÖLÜM: OLASILIK GRAFİĞİ VE AKILLI ÖNERİ AJANI
# ==========================================================

left_col, right_col = st.columns([1, 1.4])


# ----------------------------------------------------------
# SOL: KARAR OLASILIK DAĞILIMI
# ----------------------------------------------------------

with left_col:

    st.subheader("📊 Karar Olasılık Dağılımı")

    prob_df = pd.DataFrame({
        "Karar": [
            "Tavsiye Edilir",
            "Orta / Kararsız",
            "Tavsiye Etmez"
        ],
        "Olasılık (%)": [
            prob_dict["Yes"] * 100,
            prob_dict["Maybe"] * 100,
            prob_dict["No"] * 100
        ]
    })

    st.bar_chart(
        prob_df.set_index("Karar"),
        color="#1f6feb",
        height=360
    )


# ----------------------------------------------------------
# SAĞ: AKILLI ÖNERİ AJANI
# ----------------------------------------------------------

with right_col:

    st.subheader(
        f"🧠 Akıllı Öneri Ajanı: {len(unique_tools)} AI Aracı"
    )

    st.caption(
        f"**{user_type_tr}** profili, **{purpose_tr}** amacı "
        f"ve **${monthly_cost}/ay** bütçe için araç sıralaması:"
    )

    sim_results = []

    yes_index = list(le.classes_).index("Yes")

    # Bütün AI araçlarını aynı kullanıcı profiliyle değerlendir
    for tool_candidate in unique_tools:

        temp_X = build_profile_row(
            user_type_en,
            GENDER_MAP[gender_tr],
            age,
            EDU_MAP[edu_tr],
            tool_candidate,
            purpose_en,
            ai_hours,
            monthly_cost,
            use_img,
            use_aud,
            use_vid
        )

        yes_prob = (
            pipeline.predict_proba(temp_X)[0][yes_index]
            * 100
        )

        sim_results.append({
            "Yapay Zeka Aracı": tool_candidate,
            "Tavsiye Olasılığı (%)": round(yes_prob, 1),
            "Verimlilik (/10)": temp_X[
                "Productivity_Score"
            ].values[0]
        })


    # Tavsiye olasılığına göre büyükten küçüğe sırala
    sim_df = (
        pd.DataFrame(sim_results)
        .sort_values(
            by="Tavsiye Olasılığı (%)",
            ascending=False
        )
        .reset_index(drop=True)
    )


    # İlk üç aracı belirle
    top_three = sim_df.head(3)


    # ------------------------------------------------------
    # MADALYALI PODIUM TASARIMI
    # ------------------------------------------------------

    if len(top_three) == 3:

        col_silver, col_gold, col_bronze = st.columns(3)

        podium_data = [
            (
                col_silver,
                top_three.iloc[1],
                "🥈",
                "2. SIRA",
                "#94a3b8",
                35
            ),
            (
                col_gold,
                top_three.iloc[0],
                "🥇",
                "1. SIRA",
                "#eab308",
                0
            ),
            (
                col_bronze,
                top_three.iloc[2],
                "🥉",
                "3. SIRA",
                "#b45309",
                55
            )
        ]

        for column, item, medal, rank, color, spacer in podium_data:

            with column:

                st.markdown(
                    f"<div style='height:{spacer}px'></div>",
                    unsafe_allow_html=True
                )

                card_html = f"""
<div style="
    border: 2px solid {color};
    border-radius: 14px;
    padding: 18px 10px;
    text-align: center;
    background: #ffffff;
    min-height: 210px;
    display: flex;
    flex-direction: column;
    justify-content: center;
    align-items: center;
">
    <div style="font-size: 42px; margin-bottom: 8px;">
        {medal}
    </div>

    <div style="
        font-size: 13px;
        font-weight: bold;
        color: {color};
        margin-bottom: 12px;
    ">
        {rank}
    </div>

    <div style="
        font-size: 18px;
        font-weight: 700;
        color: #1e293b;
        overflow-wrap: anywhere;
    ">
        {item['Yapay Zeka Aracı']}
    </div>

    <div style="
        font-size: 25px;
        font-weight: 800;
        color: #0f172a;
        margin-top: 12px;
    ">
        %{item['Tavsiye Olasılığı (%)']:.1f}
    </div>
</div>
"""

                st.html(card_html)


    # ------------------------------------------------------
    # DİĞER ALTERNATİFLER
    # ------------------------------------------------------

    remaining_df = sim_df.iloc[3:]

    with st.expander(
        f"☰ Diğer Alternatifleri Gör ({len(remaining_df)} araç)",
        expanded=False
    ):

        if not remaining_df.empty:

            st.dataframe(
                remaining_df,
                use_container_width=True,
                hide_index=True
            )

        else:

            st.info(
                "Başka alternatif bulunamadı."
            )


    # ------------------------------------------------------
    # AJAN ÖNERİSİ
    # ------------------------------------------------------

    st.divider()

    best_tool = sim_df.iloc[0]["Yapay Zeka Aracı"]

    best_tool_prob = sim_df.iloc[0][
        "Tavsiye Olasılığı (%)"
    ]

    st.markdown("### 💡 Ajan Önerisi")

    if best_tool != ai_tool:

        st.info(
            f"**{purpose_tr}** amacınız ve **${monthly_cost}** "
            f"bütçeniz için **{ai_tool}** yerine "
            f"**{best_tool}** kullanmanız önerilir. "
            f"Tavsiye olasılığı: **%{best_tool_prob:.1f}**"
        )

    else:

        st.success(
            f"**{ai_tool}**, mevcut profiliniz ve "
            f"**{purpose_tr}** amacınız için en yüksek "
            f"tavsiye olasılığına sahip araçtır. "
            f"(%{best_tool_prob:.1f})"
        )
