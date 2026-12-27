import streamlit as st
import numpy as np
import pandas as pd
import joblib

# Настройка страницы
st.set_page_config(
    page_title="Оценка стоимости недвижимости США", 
    page_icon="🏠", layout="centered"
)

# Функция генерации доменных признаков 
# (идентична функции при обучении пайплайна)
def domain_features(df, zip_sqft_map, global_sqft_median, current_year=2022):
    """Генерирует доменные признаки; идентично функции при обучении пайплайна.
    Для land обнуляет жилые параметры и производные признаки.
    """
    data = df.copy()
    is_land = data['propertyType_clean'] == 'land'
    
    data['is_land'] = is_land.astype(int)
    data['is_remodeled'] = data['Remodeled year'].notna().astype(int)
    
    data.loc[is_land, ['sqft', 'beds', 'baths', 'stories']] = 0
    data['parking_spaces'] = data['parking_spaces'].fillna(0)
    data['Remodeled year'] = data['Remodeled year'].fillna(data['Year built'])
    
    data['house_age'] = (current_year - data['Year built']).clip(lower=0)
    data['years_since_remodel'] = (
        current_year - data['Remodeled year']).clip(lower=0)
    data.loc[is_land, ['house_age', 'years_since_remodel']] = 0
    
    data['total_rooms'] = data['beds'] + data['baths']
    data['avg_room_sqft'] = data['sqft'] / (data['total_rooms'] + 1)
    data['lot_to_sqft_ratio'] = (data['lotsize'] * 43560) / (data['sqft'] + 1)
    data.loc[is_land, ['avg_room_sqft', 'lot_to_sqft_ratio']] = 0
    
    data['comfort_score'] = data['has_PrivatePool'] + data['has_fireplace']
    data['school_rat_diff'] = data['school_rat_max'] - data['school_rat_mean']
    data['school_quality_index'] = (
        data['school_rat_mean'] / (data['school_dist_min'] + 0.1)
    )
    zip_med = data['zipcode'].map(zip_sqft_map).fillna(global_sqft_median)
    data['sqft_to_zip_ratio'] = data['sqft'] / (zip_med + 1)
    data.loc[is_land, 'sqft_to_zip_ratio'] = 0
    
    return data.drop(columns=['Year built', 'Remodeled year'])

# Кэшируем загрузку пайплайна, чтобы интерфейс работал мгновенно
@st.cache_resource
def load_model_components():
    return joblib.load('data/realty_price_pipeline.joblib')

components = load_model_components()
pipeline = components['pipeline']
zip_sqft_map = components['zip_sqft_map']
global_sqft_median = components['global_sqft_median']
defaults = components['default_features']
top_locations = components['top_locations']

# Заголовок приложения
st.title("🏠 Калькулятор рыночной стоимости недвижимости США")
st.write(
    "Введите характеристики объекта недвижимости для расчёта "
    "прогнозной рыночной стоимости на базе модели **XGBoost**.")

# Форма ввода параметров
with st.form("prediction_form"):
    st.subheader("1. Локация и тип объекта")
    col1, col2 = st.columns(2)
    
    with col1:
        # Удобный выбор из топ-200 популярных локаций датасета
        loc_options = [f"{s} | {c} | {z}" for s, c, z in top_locations]
        selected_loc = st.selectbox(
            "Локация (Штат | Город | Zipcode)", loc_options
        )
        state, city, zipcode = selected_loc.split(" | ")
        
    with col2:
        prop_type = st.selectbox(
            "Тип недвижимости",
            ['single_family', 'condo', 'townhouse', 'multi_family', 
             'land', 'mobile', 'other']
        )

    st.subheader("2. Габариты и параметры строения")
    col3, col4, col5 = st.columns(3)
    with col3:
        sqft = st.number_input(
            "Жилая площадь (кв. футы)", min_value=0, 
            max_value=30000, value=2000, step=100
        )
        beds = st.number_input(
            "Количество спален", min_value=0, max_value=15, value=3, step=1
        )
    with col4:
        lotsize = st.number_input(
            "Площадь участка (акры)", min_value=0.0, max_value=100.0, 
            value=0.25, step=0.05
        )
        baths = st.number_input(
            "Количество ванных", min_value=0.0, max_value=15.0, 
            value=2.0, step=0.5
        )
    with col5:
        year_built = st.number_input(
            "Год постройки", min_value=1800, max_value=2022, 
            value=2005, step=1
        )
        stories = st.number_input(
            "Этажность", min_value=0.0, max_value=10.0, value=2.0, step=0.5
        )

    st.subheader("3. Удобства и инженерные системы")
    col6, col7 = st.columns(2)
    with col6:
        has_pool = st.checkbox("Наличие собственного бассейна")
        has_fireplace = st.checkbox("Наличие камина")
    with col7:
        remodeled = st.checkbox("Проводился капитальный ремонт")
        remodel_year = st.number_input(
            "Год ремонта (если был)", min_value=1800, max_value=2022, 
            value=2015, step=1
        )

    submitted = st.form_submit_button(
        "Рассчитать стоимость", use_container_width=True
    )

# Расчёт и вывод результата
if submitted:
    # Собираем строку данных со значениями по умолчанию для фоновых 
    # признаков (школы, статус и т.д.)
    input_data = defaults.copy()
    input_data.update({
        'state': state,
        'city': city,
        'zipcode': zipcode,
        'propertyType_clean': prop_type,
        'status_clean': 'for_sale',
        'Cooling_clean': 'central',
        'Heating_clean': 'forced_air',
        'Parking_clean': 'garage',
        'sqft': 0 if prop_type == 'land' else sqft,
        'lotsize': lotsize,
        'beds': 0 if prop_type == 'land' else beds,
        'baths': 0 if prop_type == 'land' else baths,
        'stories': 0 if prop_type == 'land' else stories,
        'Year built': year_built,
        'Remodeled year': remodel_year if remodeled else np.nan,
        'has_PrivatePool': int(has_pool),
        'has_fireplace': int(has_fireplace)
    })
    
    input_df = pd.DataFrame([input_data])
    input_fe = domain_features(input_df, zip_sqft_map, global_sqft_median)
    
    pred_log = pipeline.predict(input_fe)[0]
    pred_usd = np.expm1(np.clip(pred_log, 0, 17))
    
    st.success(f"### Оценочная рыночная стоимость: **${pred_usd:,.0f}**")
    st.caption(
        f"Диапазон с учётом средней погрешности модели (±27.7% MAPE): "
        f"от **\\${pred_usd * 0.723:,.0f}** до **\\${pred_usd * 1.277:,.0f}**"
    )