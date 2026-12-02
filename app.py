"""Streamlit-приложение для предсказания цены автомобилей."""

from datetime import date
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from inference import load_artifact, prepare_features


ROOT = Path(__file__).resolve().parent
LABELS = {
    "year": "Год выпуска", "km_driven": "Пробег, км",
    "mileage": "Километров на единицу топлива", "engine": "Объём двигателя, см³",
    "max_power": "Мощность, л. с.", "seats": "Число мест",
    "selling_price": "Цена", "fuel": "Топливо", "seller_type": "Продавец",
    "transmission": "Коробка передач", "owner": "Владелец"
}
OPTIONS = {
    "fuel": {"Diesel": "Дизель", "Petrol": "Бензин", "CNG": "Газ CNG", "LPG": "Газ LPG"},
    "seller_type": {"Individual": "Частное лицо", "Dealer": "Дилер", "Trustmark Dealer": "Проверенный дилер"},
    "transmission": {"Manual": "Механическая", "Automatic": "Автоматическая"},
    "owner": {"First Owner": "Первый", "Second Owner": "Второй", "Third Owner": "Третий",
              "Fourth & Above Owner": "Четвёртый и далее", "Test Drive Car": "Тестовая машина"}
}


@st.cache_resource
def get_model():
    return load_artifact(ROOT / "car_price_model.pickle")


@st.cache_data
def get_data():
    return pd.read_csv(ROOT / "data" / "cars_train_clean.csv")


def calculate_prices(data, artifact):
    if data.empty:
        raise ValueError("В таблице нет машин. Добавьте хотя бы одну строку.")
    prepared = prepare_features(data, artifact)
    encoder = artifact["pipeline"].named_steps["preprocessor"].named_transformers_["cat"]
    unknown = any(
        (~prepared[column].isin(categories)).any()
        for column, categories in zip(["fuel", "seller_type", "transmission", "owner", "seats"],
                                      encoder.categories_)
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Found unknown categories in columns.*", category=UserWarning)
        prices = artifact["pipeline"].predict(prepared)
    return prices, unknown


def feature_label(name):
    if name.startswith("num__"):
        return LABELS[name.removeprefix("num__")]
    name = name.removeprefix("cat__")
    for column in ["seller_type", "transmission", "fuel", "owner", "seats"]:
        if name.startswith(column + "_"):
            value = name[len(column) + 1:]
            return f"{LABELS[column]}: {OPTIONS.get(column, {}).get(value, value)}"
    return name


st.set_page_config(page_title="Оценка стоимости автомобиля", page_icon="🚘", layout="wide")
st.title("Оценка стоимости автомобиля")
st.caption("Учебная модель по характеристикам подержанных машин. Цены показаны в единицах исходного датасета, без пересчёта валют.")

artifact = get_model()
train_data = get_data()
left, middle, right = st.columns(3)
left.metric("R² на тестовой выборке", f"{artifact['metrics']['R2']['test']:.3f}")
middle.metric("Прогнозы с ошибкой до 10%", f"{artifact['business_metric']['test']:.1%}")
right.metric("Машин в обучающей выборке", f"{len(train_data):,}".replace(",", " "))

single_tab, csv_tab, eda_tab, model_tab = st.tabs(
    ["Оценить машину", "Загрузить CSV", "Данные и графики", "Коэффициенты модели"]
)

with single_tab:
    st.subheader("Характеристики машины")
    with st.form("car_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            year = st.number_input("Год выпуска", min_value=1980, max_value=date.today().year, value=2014, key="car_year")
            km_driven = st.number_input("Пробег, км", min_value=0, max_value=3_000_000, value=70_000, step=1000, key="car_km")
            engine = st.number_input("Объём двигателя, см³", min_value=100, max_value=10_000, value=1248, step=50)
            power = st.number_input("Мощность, л. с.", min_value=1.0, max_value=1500.0, value=81.86, step=1.0)
        with col2:
            fuel = st.selectbox("Топливо", list(OPTIONS["fuel"]), format_func=OPTIONS["fuel"].get)
            transmission = st.selectbox("Коробка передач", list(OPTIONS["transmission"]), format_func=OPTIONS["transmission"].get)
            mileage = st.number_input("Километров на единицу топлива", min_value=0.1, max_value=60.0, value=19.37, step=0.1,
                                      help="Км/л для бензина и дизеля, км/кг для газа CNG.")
        with col3:
            seats = st.selectbox("Число мест", [2, 4, 5, 6, 7, 8, 9, 10, 14], index=2)
            seller = st.selectbox("Продавец", list(OPTIONS["seller_type"]), format_func=OPTIONS["seller_type"].get)
            owner = st.selectbox("Владелец", list(OPTIONS["owner"]), format_func=OPTIONS["owner"].get)
        submitted = st.form_submit_button("Рассчитать цену", type="primary")

    if submitted:
        car = pd.DataFrame([{
            "year": year, "km_driven": km_driven, "fuel": fuel, "seller_type": seller,
            "transmission": transmission, "owner": owner, "mileage": mileage,
            "engine": engine, "max_power": power, "seats": seats
        }])
        prices, _ = calculate_prices(car, artifact)
        st.session_state["single_result"] = (float(prices[0]), int(year))

    if "single_result" in st.session_state:
        price, result_year = st.session_state["single_result"]
        st.metric("Предсказанная цена", f"{price:,.0f}".replace(",", " "))
        st.caption("Это оценка модели. Фактическая цена зависит в том числе от марки и состояния машины.")
        if result_year > int(train_data.year.max()):
            st.warning("Этот год выпуска новее машин в обучении. Оценка может быть менее надёжной.")
        if price <= 0:
            st.warning("Модель получила неположительную цену. Для такой машины эту оценку использовать не стоит.")

with csv_tab:
    st.subheader("Предсказания для нескольких машин")
    st.write("Загрузите CSV с характеристиками. Стоимость и название машины указывать не обязательно.")
    with st.expander("Какие столбцы нужны"):
        st.code(",".join(artifact["feature_columns"]), language=None)
        st.write("Числа можно передать без единиц измерения или в исходном формате: `1248 CC`, `81.86 bhp`, `19.37 kmpl`. "
                 "Пустые числовые значения заполнятся медианами обучающей выборки. "
                 "Категории передавайте в исходном написании, как в примере CSV.")
    st.download_button("Скачать пример CSV", (ROOT / "example_cars.csv").read_bytes(),
                       file_name="example_cars.csv", mime="text/csv", key="download_example")
    upload = st.file_uploader("CSV с машинами", type="csv", key="cars_csv")
    sample_clicked = st.button("Рассчитать пример из трёх машин", key="sample_csv")

    if upload is not None or sample_clicked:
        try:
            incoming = (pd.read_csv(ROOT / "example_cars.csv") if sample_clicked
                        else pd.read_csv(upload, sep=None, engine="python"))
            prices, unknown = calculate_prices(incoming, artifact)
            result = incoming.copy()
            result["predicted_price"] = prices
            st.session_state["csv_result"] = result
            st.session_state["csv_unknown"] = unknown
        except (ValueError, TypeError, UnicodeDecodeError, pd.errors.ParserError) as error:
            st.session_state.pop("csv_result", None)
            st.error(f"Не получилось обработать CSV: {error}")

    if "csv_result" in st.session_state:
        result = st.session_state["csv_result"]
        st.success(f"Рассчитано машин: {len(result)}. Ниже показаны первые 5 строк.")
        st.dataframe(result.head(5), hide_index=True)
        if st.session_state.get("csv_unknown"):
            st.warning("Есть категории, которых не было в обучении. Для таких строк оценка может быть менее надёжной.")
        if (result.predicted_price <= 0).any():
            st.warning("Для части строк получились неположительные цены. Такие оценки использовать не стоит.")
        st.download_button("Скачать все предсказания", result.to_csv(index=False).encode("utf-8-sig"),
                           file_name="car_price_predictions.csv", mime="text/csv", key="download_predictions")

with eda_tab:
    st.subheader("Что видно в обучающих данных")
    st.caption("5840 машин после удаления повторов и заполнения пропусков. Эти графики не меняют обученную модель.")
    col1, col2 = st.columns(2)
    with col1:
        fig = px.histogram(train_data, x="selling_price", nbins=50, log_y=True,
                           labels=LABELS, title="Распределение цен", color_discrete_sequence=["#137C6B"])
        fig.update_yaxes(title="Число машин, логарифмическая шкала")
        st.plotly_chart(fig, width="stretch")
    with col2:
        fig = px.histogram(train_data, x="year", nbins=38, labels=LABELS,
                           title="Год выпуска", color_discrete_sequence=["#4267AC"])
        fig.update_yaxes(title="Число машин")
        st.plotly_chart(fig, width="stretch")
    col1, col2 = st.columns(2)
    with col1:
        fig = px.scatter(train_data, x="max_power", y="selling_price", color="transmission",
                         hover_data=["year", "engine"], labels=LABELS,
                         title="Мощность и цена", opacity=0.45, render_mode="webgl",
                         color_discrete_sequence=["#137C6B", "#4267AC"])
        st.plotly_chart(fig, width="stretch")
    with col2:
        fig = px.box(train_data, x="transmission", y="selling_price", log_y=True,
                     labels=LABELS, title="Цена и коробка передач", color="transmission",
                     color_discrete_sequence=["#137C6B", "#4267AC"])
        st.plotly_chart(fig, width="stretch")
    st.write("Цена связана с мощностью и годом выпуска. В группе с автоматической коробкой цены обычно выше. "
             "Сами по себе эти графики не доказывают причинную связь.")
    with st.expander("Корреляции числовых признаков"):
        correlation = train_data.select_dtypes(include="number").corr()
        correlation = correlation.rename(index=LABELS, columns=LABELS)
        st.plotly_chart(px.imshow(correlation, text_auto=".2f", zmin=-1, zmax=1,
                                 color_continuous_scale="RdBu_r", aspect="auto"), width="stretch")

with model_tab:
    st.subheader("Как признаки связаны с прогнозом")
    st.write("Используется Ridge с числовыми и категориальными признаками. "
             "Положительный коэффициент увеличивает прогноз цены, отрицательный уменьшает его, "
             "если остальные признаки не меняются.")
    preprocessor = artifact["pipeline"].named_steps["preprocessor"]
    weights = pd.DataFrame({
        "Признак": [feature_label(name) for name in preprocessor.get_feature_names_out()],
        "Коэффициент": artifact["pipeline"].named_steps["model"].coef_
    })
    weights["Модуль"] = weights["Коэффициент"].abs()
    top_n = st.slider("Сколько коэффициентов показать", min_value=5, max_value=len(weights), value=10)
    visible = weights.nlargest(top_n, "Модуль").sort_values("Коэффициент")
    fig = px.bar(visible, x="Коэффициент", y="Признак", orientation="h", color="Коэффициент",
                 color_continuous_scale="RdBu", color_continuous_midpoint=0,
                 title="Коэффициенты с наибольшим модулем", height=max(420, top_n * 30))
    fig.update_layout(showlegend=False, coloraxis_showscale=False)
    st.plotly_chart(fig, width="stretch")
    st.caption("Для числового признака коэффициент соответствует увеличению на одно стандартное отклонение train. "
               "Для категории это разница с базовой категорией. Поэтому трактовать все веса как одинаковую меру важности нельзя.")
    with st.expander("Все коэффициенты и базовые категории"):
        st.dataframe(weights.drop(columns="Модуль").sort_values("Коэффициент", ascending=False).round(2), hide_index=True)
        encoder = preprocessor.named_transformers_["cat"]
        category_columns = ["fuel", "seller_type", "transmission", "owner", "seats"]
        baseline = [{"Признак": LABELS[column],
                     "Базовая категория": str(OPTIONS.get(column, {}).get(str(categories[0]), categories[0]))}
                    for column, categories in zip(category_columns, encoder.categories_)]
        st.dataframe(pd.DataFrame(baseline), hide_index=True)
    st.info("Только 24.9% тестовых прогнозов попали в интервал ±10% от реальной цены. "
            "В данных нет оценки состояния машины, а название и марка исключены по условию задания.")
