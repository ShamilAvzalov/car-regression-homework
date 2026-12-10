import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent
with open(ROOT / 'model.pickle', 'rb') as f:
    saved = pickle.load(f)

st.title('Предсказание стоимости автомобиля')
st.write('Цена — в индийских рупиях. mileage — kmpl или km/kg по типу топлива, engine — CC, max_power — bhp.')
with st.form('car'):
    values = {}
    for col in saved['numeric_features']:
        default = float(saved['medians'][col])
        if col in ['year', 'engine', 'seats']:
            values[col] = st.number_input(col, min_value=1, value=int(default), step=1)
        else:
            values[col] = st.number_input(col, min_value=0.0, value=default)
    for col in saved['categorical_features']:
        values[col] = st.selectbox(col, saved['categories'][col])
    submitted = st.form_submit_button('Предсказать цену')
if submitted:
    data = pd.DataFrame([values])[saved['features']]
    price = saved['model'].predict(data)[0]
    st.success(f'Предсказанная цена: {price:,.0f} рупий')

st.header('EDA')
train = pd.read_csv(
    'https://raw.githubusercontent.com/Murcha1990/MLDS_ML_2022/main/Hometasks/HT1/cars_train.csv'
)
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].hist(train['selling_price'], bins=40)
axes[0].set(xlabel='Цена, рупии', ylabel='Число автомобилей', title='Распределение цен')
axes[1].scatter(train['year'], train['selling_price'], s=8, alpha=0.3)
axes[1].set(xlabel='Год выпуска', ylabel='Цена, рупии', title='Цена и год выпуска')
fig.tight_layout()
st.pyplot(fig)
plt.close(fig)

st.header('Коэффициенты модели')
model = saved['model']
weights = pd.Series(model.named_steps['model'].coef_, index=model.named_steps['preprocessor'].get_feature_names_out())
weights = weights.loc[weights.abs().sort_values().index]
fig, ax = plt.subplots(figsize=(9, max(4, len(weights) * 0.25)))
weights.plot.barh(ax=ax)
ax.set_xlabel('Коэффициент')
st.pyplot(fig)
plt.close(fig)
