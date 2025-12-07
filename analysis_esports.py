import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

# 🔹 한글 깨짐 방지 (그래프용)
plt.rcParams['font.family'] = 'Malgun Gothic'  # 윈도우 기본 한글 폰트
plt.rcParams['axes.unicode_minus'] = False     # 마이너스 표시 깨짐 방지

# 1. DATA
years = np.array([2019, 2020, 2021, 2022, 2023, 2024])
players = np.array([532, 565, 584, 590, 586, 580])   # million (유저 수)
viewers = np.array([180, 230, 290, 350, 390, 430])   # million (시청자 수 예시)

df = pd.DataFrame({
    "year": years,
    "players_million": players,
    "viewers_million": viewers
})

print("=== RAW DATA ===")
print(df.to_string(index=False))
print()

# 2. MODEL (AI)
X = years.reshape(-1, 1)
y = viewers

model = LinearRegression()
model.fit(X, y)     # ★ AI가 과거 데이터 학습하는 부분

coef = model.coef_[0]
intercept = model.intercept_
r2 = model.score(X, y)

print("=== LINEAR MODEL ===")
print(f"viewers = {coef:.2f} * year + {intercept:.1f}")
print(f"R^2 = {r2:.3f}")
print()

# 3. FUTURE PREDICTION (2025~2030)
future_years = np.arange(2025, 2031)
future_pred = model.predict(future_years.reshape(-1, 1))

future_df = pd.DataFrame({
    "year": future_years,
    "pred_viewers_million": np.round(future_pred, 1)
})

print("=== PREDICTION 2025~2030 (million viewers) ===")
print(future_df.to_string(index=False))
print()

# 4. PLOT 1: 유저 수 & 시청자 수 추이
plt.figure(figsize=(8, 5))
plt.plot(years, players, marker="o", label="유저 수")
plt.plot(years, viewers, marker="o", label="시청자 수")
plt.xlabel("연도")
plt.ylabel("인원(백만명)")
plt.title("E스포츠 유저 수 vs 시청자 수 추이")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("trend_players_viewers.png", dpi=200)  # 파일로 저장
plt.show()  # 그래프 창 띄우기

# 5. PLOT 2: 실제 시청자 vs AI 예측 시청자
plt.figure(figsize=(8, 5))
plt.plot(years, viewers, marker="o", label="실제(2019~2024)")
plt.plot(future_years, future_pred, marker="o", linestyle="--",
         label="AI예측(2025~2030)")
plt.xlabel("연도")
plt.ylabel("시청자 수(백만명)")
plt.title("E스포츠 시청자 수 실제값 vs AI 예측값")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("viewers_prediction.png", dpi=200)
plt.show()
