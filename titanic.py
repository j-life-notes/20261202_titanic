"""Titanic 生存預測 Streamlit 示範應用程式。"""

from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


ROOT = Path(__file__).resolve().parent
CSV_FILE = ROOT / "titanic_cleaned.csv"
NUMERIC_FEATURES = ["pclass", "age", "sibsp", "parch", "fare"]
CATEGORICAL_FEATURES = ["sex", "embarked"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


@st.cache_data
def load_data(csv_mtime: float) -> pd.DataFrame:
    """讀取第一階段產生的清理後 CSV。"""
    del csv_mtime  # CSV 修改時間納入快取鍵，檔案更新時重新讀取。
    return pd.read_csv(CSV_FILE)


@st.cache_resource
def train_model(csv_mtime: float) -> Pipeline:
    """使用 CSV 訓練隨機森林；前處理會在 Pipeline 中一併套用。"""
    # csv_mtime 納入快取鍵，CSV 更新後會觸發重新訓練。
    data = load_data(csv_mtime)
    transformer = ColumnTransformer(
        transformers=[
            ("類別欄位", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("數值欄位", "passthrough", NUMERIC_FEATURES),
        ]
    )
    model = Pipeline(
        steps=[
            ("前處理", transformer),
            (
                "隨機森林",
                RandomForestClassifier(
                    n_estimators=300,
                    random_state=42,
                    class_weight="balanced",
                ),
            ),
        ]
    )
    model.fit(data[FEATURES], data["survived"])
    return model


def main() -> None:
    st.set_page_config(page_title="鐵達尼號生存預測", page_icon="🚢")
    st.title("🚢 鐵達尼號生存預測")
    st.write("輸入乘客資料，讓隨機森林模型預測其生存可能性。")

    if not CSV_FILE.exists():
        st.error("找不到 titanic_cleaned.csv。請先執行 `python prepare_data.py` 產生資料檔。")
        st.stop()

    try:
        csv_mtime = CSV_FILE.stat().st_mtime
        data = load_data(csv_mtime)
        model = train_model(csv_mtime)
    except Exception as error:
        st.error(f"讀取資料或訓練模型時發生錯誤：{error}")
        st.stop()

    st.caption(f"模型使用清理後的 {len(data):,} 筆乘客資料訓練。")

    with st.form("passenger_form"):
        st.subheader("乘客資料")
        col1, col2 = st.columns(2)
        with col1:
            pclass = st.selectbox("艙等", [1, 2, 3], format_func=lambda value: f"{value} 等艙")
            sex_label = st.selectbox("性別", ["女性", "男性"])
            age = st.number_input("年齡", min_value=0.0, max_value=100.0, value=30.0, step=1.0)
            fare = st.number_input("票價", min_value=0.0, max_value=600.0, value=32.0, step=1.0)
        with col2:
            sibsp = st.number_input("同行兄弟姊妹／配偶人數", min_value=0, max_value=10, value=0, step=1)
            parch = st.number_input("同行父母／子女人數", min_value=0, max_value=10, value=0, step=1)
            embarked_label = st.selectbox("登船港口", ["南安普敦 (S)", "瑟堡 (C)", "皇后鎮 (Q)"])

        submitted = st.form_submit_button("預測生存結果", type="primary")

    if submitted:
        # 將中文介面選項轉成模型使用的資料代碼。
        sex = "female" if sex_label == "女性" else "male"
        embarked = {"南安普敦 (S)": "S", "瑟堡 (C)": "C", "皇后鎮 (Q)": "Q"}[embarked_label]
        passenger = pd.DataFrame(
            [{"pclass": pclass, "sex": sex, "age": age, "sibsp": sibsp,
              "parch": parch, "fare": fare, "embarked": embarked}],
            columns=FEATURES,
        )
        prediction = int(model.predict(passenger)[0])
        probability = float(model.predict_proba(passenger)[0][1])

        if prediction == 1:
            st.success(f"預測結果：較可能生還（生還機率 {probability:.1%}）")
        else:
            st.warning(f"預測結果：較可能未生還（生還機率 {probability:.1%}）")
        st.caption("此模型僅供教學示範，預測結果不代表真實情況。")


if __name__ == "__main__":
    main()
