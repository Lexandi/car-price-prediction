import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import pickle

from pathlib import Path


# Настройки страницы
st.set_page_config(
    page_title="Прогнозирование стоимости автомобилей",
    layout="wide"
)

# Путь к папке проекта
BASE_DIR = Path(__file__).resolve().parent

# Загрузка данных
df = pd.read_csv(BASE_DIR / 'cars_eda.csv')

# Загрузка модели
with open(BASE_DIR / 'model.pickle', 'rb') as file:
    artifact = pickle.load(file)

model = artifact['model']
encoder = artifact['encoder']
medians = artifact['medians']

st.title("Прогнозирование стоимости автомобилей")

st.write(
    "Приложение для анализа характеристик автомобилей "
    "и прогнозирования их стоимости с помощью Ridge-регрессии."
)

tab1, tab2, tab3 = st.tabs([
    "Анализ данных",
    "Прогноз стоимости",
    "Коэффициенты модели"
])

with tab1:

    st.header("Исследовательский анализ данных")

    col1, col2, col3 = st.columns(3)

    col1.metric("Количество автомобилей", len(df))
    col2.metric("Средняя стоимость", f"{df['selling_price'].mean():,.0f}")
    col3.metric("Медианная стоимость", f"{df['selling_price'].median():,.0f}")

    st.subheader("Пример исходных данных")
    st.dataframe(df.head(10))

    left, right = st.columns(2)

    # Гистограмма стоимости
    with left:
        st.subheader("Распределение стоимости")

        fig, ax = plt.subplots(figsize=(7, 5))

        sns.histplot(
            data=df,
            x='selling_price',
            bins=50,
            ax=ax
        )

        ax.set_xlabel("Стоимость автомобиля")
        ax.set_ylabel("Количество автомобилей")

        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.write(
            "Большинство автомобилей находится в нижнем "
            "и среднем ценовых диапазонах."
        )

    # Зависимость цены от мощности
    with right:
        st.subheader("Зависимость стоимости от мощности")

        fig, ax = plt.subplots(figsize=(7, 5))

        sns.scatterplot(
            data=df,
            x='max_power',
            y='selling_price',
            alpha=0.4,
            ax=ax
        )

        ax.set_xlabel("Мощность двигателя")
        ax.set_ylabel("Стоимость автомобиля")

        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.write(
            "Между мощностью двигателя и стоимостью "
            "наблюдается положительная зависимость."
        )

    left, right = st.columns(2)

    # Boxplot по типу топлива
    with left:
        st.subheader("Стоимость по типу топлива")

        fig, ax = plt.subplots(figsize=(7, 5))

        sns.boxplot(
            data=df,
            x='fuel',
            y='selling_price',
            ax=ax
        )

        ax.set_yscale('log')
        ax.set_xlabel("Тип топлива")
        ax.set_ylabel("Стоимость (логарифмическая шкала)")

        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.write(
            "Тип топлива может быть информативным "
            "признаком для прогнозирования стоимости."
        )

    # Корреляционная матрица
    with right:
        st.subheader("Корреляционная матрица")

        fig, ax = plt.subplots(figsize=(8, 6))

        sns.heatmap(
            df.corr(numeric_only=True),
            annot=True,
            fmt='.2f',
            cmap='coolwarm',
            vmin=-1,
            vmax=1,
            ax=ax
        )

        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

with tab2:

    st.header("Прогноз стоимости автомобиля")

    st.write("Укажите характеристики автомобиля.")

    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        with col1:

            year = st.number_input(
                "Год выпуска",
                min_value=1980,
                max_value=2026,
                value=2018,
                step=1
            )

            km_driven = st.number_input(
                "Пробег, км",
                min_value=0,
                value=50000,
                step=1000
            )

            mileage = st.number_input(
                "Топливная экономичность, км/л или км/кг",
                min_value=0.0,
                value=20.0,
                step=0.1
            )

            engine = st.number_input(
                "Объём двигателя, см³",
                min_value=1,
                value=1500,
                step=100
            )

            max_power = st.number_input(
                "Мощность двигателя, л.с.",
                min_value=0.0,
                value=100.0,
                step=5.0
            )

        with col2:

            seats = st.selectbox(
                "Количество посадочных мест",
                sorted(df['seats'].unique())
            )

            fuel = st.selectbox(
                "Тип топлива",
                sorted(df['fuel'].unique())
            )

            seller_type = st.selectbox(
                "Тип продавца",
                sorted(df['seller_type'].unique())
            )

            transmission = st.selectbox(
                "Коробка передач",
                sorted(df['transmission'].unique())
            )

            owner = st.selectbox(
                "Категория владельца",
                sorted(df['owner'].unique())
            )

        submitted = st.form_submit_button(
            "Рассчитать стоимость"
        )

    if submitted:

        new_car = pd.DataFrame({
            'year': [year],
            'km_driven': [km_driven],
            'mileage': [mileage],
            'engine': [engine],
            'max_power': [max_power],
            'seats': [seats],
            'fuel': [fuel],
            'seller_type': [seller_type],
            'transmission': [transmission],
            'owner': [owner]
        })

        # Предобработка
        new_car = new_car.fillna(medians)
        new_car_encoded = encoder.transform(new_car)

        # Получение прогноза
        prediction = model.predict(new_car_encoded)[0]

        st.subheader("Результат прогнозирования")

        st.metric(
            "Предсказанная стоимость",
            f"{prediction:,.0f}"
        )

        if prediction < 0:
            st.warning(
                "Модель предсказала отрицательную стоимость. "
                "Проверьте введённые характеристики."
            )

        st.write("Введённые характеристики:")
        st.dataframe(new_car)

        st.info(
            "Предсказание является ориентировочной оценкой. "
            "На тестовой выборке 26,9% прогнозов "
            "имели погрешность не более 10%."
        )

with tab3:

    st.header("Коэффициенты обученной модели")

    # Получаем модель Ridge из Pipeline
    ridge = model.named_steps['ridge']

    # Получаем названия признаков
    feature_names = encoder.get_feature_names_out()

    # Формируем таблицу коэффициентов
    coefficients = pd.Series(
        ridge.coef_,
        index=feature_names,
        name='coefficient'
    )

    coefficients = coefficients.sort_values()

    # Построение графика
    fig, ax = plt.subplots(figsize=(10, 8))

    colors = [
        'steelblue' if value >= 0 else 'indianred'
        for value in coefficients
    ]

    coefficients.plot(
        kind='barh',
        color=colors,
        ax=ax
    )

    ax.axvline(0, color='black')
    ax.set_xlabel("Значение коэффициента")
    ax.set_ylabel("Признак")

    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.write(
        "Синим цветом обозначены положительные коэффициенты, "
        "красным — отрицательные."
    )

    st.write(
        "Положительный коэффициент соответствует увеличению "
        "прогнозируемой стоимости при увеличении значения "
        "признака, отрицательный — уменьшению при прочих "
        "равных условиях."
    )

    st.subheader("Таблица коэффициентов")

    st.dataframe(
        coefficients.sort_values(
            key=abs,
            ascending=False
        ).to_frame()
    )

    st.write("Коэффициент регуляризации alpha:", ridge.alpha)

