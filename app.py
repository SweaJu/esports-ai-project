import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression

st.set_page_config(page_title="E스포츠 AI 예측 대시보드", layout="wide")

st.title("E스포츠 유저 감소, 시청자 증가 분석 및 AI 예측")

# 데이터
years = np.array([2019, 2020, 2021, 2022, 2023, 2024])
players = np.array([532, 565, 584, 590, 586, 580])
viewers = np.array([180, 230, 290, 350, 390, 430])

# 원 데이터 표시
df = pd.DataFrame({
    "연도": years,
    "유저 수(백만명)": players,
    "시청자 수(백만명)": viewers
})

st.subheader("📊 원 데이터")
st.dataframe(df)

# AI 모델 학습
X = years.reshape(-1, 1)
y = viewers
model = LinearRegression()
model.fit(X, y)

# 예측용
future_years = np.arange(2025, 2031)
future_pred = model.predict(future_years.reshape(-1, 1))

future_df = pd.DataFrame({
    "연도": future_years,
    "예측 시청자 수(백만명)": np.round(future_pred, 1)
})

st.subheader("🤖 AI가 예측한 시청자 수 (2025~2030)")
st.dataframe(future_df)

# 실제 + 예측 합치기 (그래프용)
combined_years = np.concatenate([years, future_years])
combined_viewers = np.concatenate([viewers, future_pred])
types = (["실제(2019~2024)"] * len(years)) + (["예측(2025~2030)"] * len(future_years))

combined_df = pd.DataFrame({
    "연도": combined_years,
    "시청자 수(백만명)": combined_viewers,
    "구분": types
})

# 그래프
st.subheader("📈 실제 시청자 수 vs AI 예측 시청자 수")
chart_df = combined_df.pivot(index="연도", columns="구분", values="시청자 수(백만명)")
st.line_chart(chart_df)

# 🔥 슬라이더 기능 (실시간 예측)
st.subheader("🎯 연도 선택해서 예측 시청자 수 확인하기")

select_year = st.slider(
    "연도 선택",
    min_value=2019,
    max_value=2030,
    value=2024,
    step=1
)

# 선택한 연도 예측값
if select_year <= 2024:
    value = df.loc[df["연도"] == select_year, "시청자 수(백만명)"].values[0]
    st.success(f"{select_year}년 실제 시청자 수: {value} 백만명")
else:
    value = model.predict([[select_year]])[0]
    st.success(f"{select_year}년 AI 예측 시청자 수: {value:.1f} 백만명")
