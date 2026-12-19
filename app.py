"""Сравнение предсказаний на двух выборках."""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st


def read_predictions(file):
    frame = pd.read_csv(file)
    column = next(
        (name for name in ("predicted_price", "prediction", "y_pred") if name in frame),
        None,
    )
    if column is None:
        raise ValueError("Добавьте столбец predicted_price, prediction или y_pred.")
    values = pd.to_numeric(frame[column], errors="coerce")
    valid = values[np.isfinite(values)]
    if valid.empty:
        raise ValueError("В столбце предсказаний нет конечных чисел.")
    return valid, len(values) - len(valid)


def summarize(series):
    return {
        "Объектов": len(series),
        "Среднее": series.mean(),
        "Медиана": series.median(),
        "10-й перцентиль": series.quantile(0.1),
        "90-й перцентиль": series.quantile(0.9),
    }


def main():
    st.title("Цены аренды в Лондоне")
    base_file = st.file_uploader("Базовая выборка", type="csv", key="base")
    new_file = st.file_uploader("Новая выборка", type="csv", key="new")
    if base_file is None or new_file is None:
        st.info("Загрузите два CSV со столбцом predicted_price.")
        return

    try:
        base, omitted_base = read_predictions(base_file)
        new, omitted_new = read_predictions(new_file)
    except (ValueError, UnicodeError) as error:
        st.error(str(error))
        return
    if omitted_base or omitted_new:
        st.warning(f"Пропущено строк. Базовая выборка — {omitted_base}, новая — {omitted_new}.")

    samples = {"Базовая": base, "Новая": new}
    st.dataframe(pd.DataFrame({name: summarize(values) for name, values in samples.items()}).T)
    st.metric("Изменение медианы", f"{new.median() - base.median():+.2f}")

    edges = np.histogram_bin_edges(pd.concat([base, new]), bins=24)
    histogram = []
    for name, values in samples.items():
        counts, _ = np.histogram(values, bins=edges)
        histogram.append(pd.DataFrame({
            "Начало": edges[:-1], "Конец": edges[1:],
            "Доля": counts / len(values), "Выборка": name,
        }))
    st.altair_chart(
        alt.Chart(pd.concat(histogram)).mark_bar(opacity=0.45).encode(
            x=alt.X("Начало:Q", title="Прогноз цены", bin="binned"),
            x2="Конец:Q",
            y=alt.Y("Доля:Q", stack=None, axis=alt.Axis(format="%")),
            color="Выборка:N",
        ).properties(title="Распределение прогнозов")
    )
    quantiles = np.linspace(0, 1, 101)
    curves = pd.concat([
        pd.DataFrame({"Процентиль": quantiles, "Цена": values.quantile(quantiles).to_numpy(),
                      "Выборка": name})
        for name, values in samples.items()
    ])
    st.altair_chart(
        alt.Chart(curves).mark_line().encode(
            x=alt.X("Процентиль:Q", axis=alt.Axis(format="%")),
            y="Цена:Q", color="Выборка:N",
        ).properties(title="Прогноз цены по процентилям")
    )


if __name__ == "__main__":
    main()
