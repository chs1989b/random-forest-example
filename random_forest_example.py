import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 랜덤 시드 설정
np.random.seed(42)

# 임의의 데이터 생성
n_samples = 1000

data = {
    'feature_1': np.random.randn(n_samples),
    'feature_2': np.random.randn(n_samples) * 2,
    'feature_3': np.random.uniform(0, 10, n_samples),
    'feature_4': np.random.exponential(2, n_samples),
}

df = pd.DataFrame(data)

# 타겟 변수 생성 (feature들의 조합으로 이진 분류)
df['target'] = ((df['feature_1'] + df['feature_2'] * 0.5 + df['feature_3'] * 0.3) > 3).astype(int)

print("데이터 샘플:")
print(df.head(10))
print(f"\n데이터 shape: {df.shape}")
print(f"\n타겟 분포:\n{df['target'].value_counts()}")

# 특성과 타겟 분리
X = df.drop('target', axis=1)
y = df['target']

# 학습/테스트 데이터 분할
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"\n학습 데이터: {X_train.shape[0]}개")
print(f"테스트 데이터: {X_test.shape[0]}개")

# 랜덤 포레스트 모델 생성 및 학습
rf_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    random_state=42
)

rf_model.fit(X_train, y_train)

# 예측
y_pred = rf_model.predict(X_test)

# 모델 평가
print("\n" + "=" * 50)
print("모델 평가 결과")
print("=" * 50)
print(f"\n정확도: {accuracy_score(y_test, y_pred):.4f}")

print("\n분류 리포트:")
print(classification_report(y_test, y_pred))

print("혼동 행렬:")
print(confusion_matrix(y_test, y_pred))

# 특성 중요도
print("\n특성 중요도:")
feature_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': rf_model.feature_importances_
}).sort_values('importance', ascending=False)
print(feature_importance)
