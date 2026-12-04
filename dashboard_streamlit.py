"""Interaktywny dashboard (Streamlit) czytający dane z bazy SQLite.

Uruchomienie:  pip install streamlit plotly pandas scikit-learn joblib
               streamlit run dashboard_streamlit.py
Wymaga w tym samym katalogu: ogloszenia.db (z notebooka / baza_danych.py)
oraz opcjonalnie model_ceny_random_forest.joblib (zakładka „Wycena auta").
"""
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

DB_PATH = Path(__file__).with_name("ogloszenia.db")
MODEL_PATH = Path(__file__).with_name("model_ceny_random_forest.joblib")

st.set_page_config(page_title="Rynek aut używanych", layout="wide")


@st.cache_resource
def polacz():
    return sqlite3.connect(DB_PATH, check_same_thread=False)


@st.cache_data(show_spinner=False)
def sql(zapytanie, params=()):
    return pd.read_sql(zapytanie, polacz(), params=params)


if not DB_PATH.exists():
    st.error(f"Brak pliku bazy: {DB_PATH.name}. Uruchom najpierw notebook lub `python baza_danych.py`.")
    st.stop()

st.title("Rynek ogłoszeń samochodowych – analiza i wycena")
st.caption("Dane: ogłoszenia z Polski (PLN, centralne 98% cen), baza SQLite. Ceny ofertowe, nie transakcyjne.")

# ---------- filtry (sidebar) ----------
zakres = sql("SELECT MIN(Production_year) a, MAX(Production_year) b, MIN(Price) c, MAX(Price) d FROM v_rynek WHERE core_98=1").iloc[0]
marki = sql("SELECT Vehicle_brand m, COUNT(*) n FROM v_rynek WHERE core_98=1 AND Vehicle_brand IS NOT NULL "
            "GROUP BY m HAVING n>=100 ORDER BY n DESC")["m"].tolist()
paliwa = sql("SELECT DISTINCT Fuel_type f FROM v_rynek WHERE core_98=1 AND Fuel_type IS NOT NULL ORDER BY f")["f"].tolist()
woj = sql("SELECT DISTINCT Voivodeship w FROM v_rynek WHERE core_98=1 AND Voivodeship IS NOT NULL ORDER BY w")["w"].tolist()

st.sidebar.header("Filtry")
f_marki = st.sidebar.multiselect("Marka", marki, default=[])
f_lata = st.sidebar.slider("Rocznik", int(max(zakres.a, 2011)), int(zakres.b), (2011, int(zakres.b)))
f_stan = st.sidebar.selectbox("Stan", ["Używane", "Nowe", "Wszystkie"])
f_cena = st.sidebar.slider("Cena (PLN)", int(zakres.c), int(zakres.d), (int(zakres.c), int(zakres.d)), step=1000)
f_paliwa = st.sidebar.multiselect("Rodzaj paliwa", paliwa, default=[])
f_woj = st.sidebar.multiselect("Województwo", woj, default=[])


def where():
    cond = ["core_98=1", "Production_year BETWEEN ? AND ?", "Price BETWEEN ? AND ?"]
    p = [f_lata[0], f_lata[1], f_cena[0], f_cena[1]]
    if f_stan != "Wszystkie":
        cond.append("Condition = ?")
        p.append("Used" if f_stan == "Używane" else "New")
    for kol, wart in [("Vehicle_brand", f_marki), ("Fuel_type", f_paliwa), ("Voivodeship", f_woj)]:
        if wart:
            cond.append(f"{kol} IN ({','.join('?' * len(wart))})")
            p += list(wart)
    return " AND ".join(cond), tuple(p)


W, P = where()
kpi = sql(f"SELECT COUNT(*) n, AVG(Price) sr, AVG(Mileage_km) pr FROM v_rynek WHERE {W}", P).iloc[0]
med = sql(f"SELECT Price FROM v_rynek WHERE {W}", P)["Price"].median() if kpi.n else np.nan
if not kpi.n:
    st.warning("Brak ogłoszeń dla wybranych filtrów.")
    st.stop()

k1, k2, k3, k4 = st.columns(4)
k1.metric("Liczba ogłoszeń", f"{int(kpi.n):,}".replace(",", " "))
k2.metric("Mediana ceny", f"{med:,.0f} PLN".replace(",", " "))
k3.metric("Średnia cena", f"{kpi.sr:,.0f} PLN".replace(",", " "))
k4.metric("Średni przebieg", f"{kpi.pr:,.0f} km".replace(",", " "))

tab1, tab2, tab3, tab4 = st.tabs(["Przegląd rynku", "Ceny i zależności", "Jakość modelu", "Wycena auta"])

with tab1:
    c1, c2 = st.columns(2)
    d = sql(f"SELECT Vehicle_brand b, COUNT(*) n, AVG(Price) sr FROM v_rynek WHERE {W} GROUP BY b ORDER BY n DESC LIMIT 15", P)
    c1.plotly_chart(px.bar(d.sort_values("n"), x="n", y="b", orientation="h", title="15 najczęstszych marek",
                           labels={"n": "Liczba ogłoszeń", "b": "Marka"}), use_container_width=True)
    d = sql(f"SELECT Voivodeship w, COUNT(*) n FROM v_rynek WHERE {W} AND w IS NOT NULL GROUP BY w ORDER BY n", P)
    c2.plotly_chart(px.bar(d, x="n", y="w", orientation="h", title="Ogłoszenia według województwa",
                           labels={"n": "Liczba ogłoszeń", "w": "Województwo"}), use_container_width=True)
    c3, c4 = st.columns(2)
    d = sql(f"SELECT Fuel_type f, COUNT(*) n FROM v_rynek WHERE {W} AND f IS NOT NULL GROUP BY f", P)
    c3.plotly_chart(px.pie(d, names="f", values="n", hole=0.5, title="Struktura według paliwa"), use_container_width=True)
    d = sql(f"SELECT Production_year r, COUNT(*) n FROM v_rynek WHERE {W} GROUP BY r ORDER BY r", P)
    c4.plotly_chart(px.bar(d, x="r", y="n", title="Ogłoszenia według rocznika",
                           labels={"r": "Rocznik", "n": "Liczba ogłoszeń"}), use_container_width=True)

with tab2:
    zm = st.selectbox("Mediana ceny według:", ["Vehicle_brand", "Production_year", "Fuel_type", "Type", "Transmission", "Drive", "Voivodeship"],
                      format_func=lambda x: {"Vehicle_brand": "marki", "Production_year": "rocznika", "Fuel_type": "paliwa", "Type": "nadwozia",
                                             "Transmission": "skrzyni biegów", "Drive": "napędu", "Voivodeship": "województwa"}[x])
    d = sql(f"SELECT {zm} g, Price p FROM v_rynek WHERE {W} AND {zm} IS NOT NULL", P)
    d = d.groupby("g")["p"].agg(mediana="median", n="size").query("n >= 20").reset_index()
    if zm == "Production_year":
        st.plotly_chart(px.line(d.sort_values("g"), x="g", y="mediana", markers=True, labels={"g": "Rocznik", "mediana": "Mediana ceny (PLN)"}), use_container_width=True)
    else:
        st.plotly_chart(px.bar(d.sort_values("mediana").tail(20), x="mediana", y="g", orientation="h",
                               labels={"g": "", "mediana": "Mediana ceny (PLN)"}), use_container_width=True)
    st.subheader("Cena a przebieg")
    pr = sql(f"SELECT Mileage_km km, Price p, Vehicle_brand b FROM v_rynek WHERE {W} AND Mileage_km BETWEEN 0 AND 1000000 "
             f"ORDER BY RANDOM() LIMIT 4000", P)
    st.plotly_chart(px.scatter(pr, x="km", y="p", color="b", opacity=0.45, labels={"km": "Przebieg (km)", "p": "Cena (PLN)", "b": "Marka"}),
                    use_container_width=True)

with tab3:
    met = sql("SELECT model, mae, rmse, r2 FROM metryki_modeli ORDER BY mae")
    if met.empty:
        st.info("Tabele z wynikami modelu są puste – uruchom w notebooku komórkę zapisującą wyniki do bazy.")
    else:
        st.subheader("Porównanie modeli (zbiór testowy)")
        st.dataframe(met.rename(columns={"model": "Model", "mae": "MAE (PLN)", "rmse": "RMSE (PLN)", "r2": "R²"}).round(3), use_container_width=True)
        c1, c2 = st.columns(2)
        imp = sql("SELECT cecha, waznosc FROM waznosc_cech ORDER BY waznosc DESC LIMIT 15")
        c1.plotly_chart(px.bar(imp.sort_values("waznosc"), x="waznosc", y="cecha", orientation="h", title="Ważność cech (Random Forest)"),
                        use_container_width=True)
        pr = sql("SELECT p.cena_rzeczywista r, p.cena_predykowana pr, ma.nazwa b FROM predykcje p "
                 "JOIN ogloszenia o ON o.ogloszenie_id=p.ogloszenie_id JOIN modele mo ON mo.model_id=o.model_id "
                 "JOIN marki ma ON ma.marka_id=mo.marka_id")
        wybrane = st.multiselect("Marki na wykresie predykcji", sorted(pr["b"].unique()), default=[])
        if wybrane:
            pr = pr[pr["b"].isin(wybrane)]
        fig = px.scatter(pr, x="r", y="pr", opacity=0.35, labels={"r": "Cena rzeczywista (PLN)", "pr": "Cena przewidywana (PLN)"},
                         title="Rzeczywista a przewidywana cena")
        mx = float(max(pr["r"].max(), pr["pr"].max()))
        fig.add_shape(type="line", x0=0, y0=0, x1=mx, y1=mx, line=dict(dash="dash", color="#d95d39"))
        c2.plotly_chart(fig, use_container_width=True)
        st.caption(f"Predykcje: {len(pr):,} ogłoszeń testowych; MAE tego podzbioru: {(pr['r']-pr['pr']).abs().mean():,.0f} PLN.".replace(",", " "))

with tab4:
    st.subheader("Oszacuj cenę wybranego auta")
    if not MODEL_PATH.exists():
        st.info("Brak pliku model_ceny_random_forest.joblib obok aplikacji.")
    else:
        from joblib import load

        @st.cache_resource
        def model():
            return load(MODEL_PATH)

        a, b, c = st.columns(3)
        marka = a.selectbox("Marka", marki, index=marki.index("Volkswagen") if "Volkswagen" in marki else 0)
        mod = sql("SELECT DISTINCT Vehicle_model m FROM v_rynek WHERE Vehicle_brand=? AND core_98=1 AND m IS NOT NULL ORDER BY m", (marka,))["m"].tolist()
        model_auta = b.selectbox("Model", mod)
        rok = c.slider("Rocznik", 1990, 2021, 2015)
        d1, d2, d3 = st.columns(3)
        przebieg = d1.number_input("Przebieg (km)", 0, 1_000_000, 150_000, step=5_000)
        moc = d2.number_input("Moc (KM)", 30, 1000, 120, step=5)
        poj = d3.number_input("Pojemność (cm³)", 600, 8000, 1600, step=100)
        e1, e2, e3 = st.columns(3)
        paliwo = e1.selectbox("Paliwo", paliwa, index=paliwa.index("Gasoline") if "Gasoline" in paliwa else 0)
        skrzynia = e2.selectbox("Skrzynia", ["Manual", "Automatic"])
        stan = e3.selectbox("Stan", ["Used", "New"])
        wiek = max(2021 - rok, 0)
        x = pd.DataFrame([{
            "Production_year": rok, "Vehicle_age": wiek, "Mileage_km": przebieg, "Km_per_year": przebieg / max(wiek, 1),
            "Power_HP": moc, "Displacement_cm3": poj, "Doors_number": np.nan, "CO2_emissions": np.nan,
            "Vehicle_brand": marka, "Vehicle_model": model_auta, "Vehicle_generation": np.nan, "Fuel_type": paliwo,
            "Transmission": skrzynia, "Condition": stan, "Drive": np.nan, "Type": np.nan, "Colour": np.nan, "First_owner": np.nan,
        }])
        wynik = float(model().predict(x)[0])
        mae = sql("SELECT mae FROM metryki_modeli ORDER BY mae LIMIT 1")
        st.metric("Szacowana cena ofertowa", f"{wynik:,.0f} PLN".replace(",", " "))
        if not mae.empty:
            st.caption(f"Typowy błąd modelu na zbiorze testowym (MAE): ok. {mae.iloc[0, 0]:,.0f} PLN. To szacunek ceny ofertowej, nie wycena rzeczoznawcy.".replace(",", " "))
        podobne = sql("SELECT COUNT(*) n, AVG(Price) sr FROM v_rynek WHERE core_98=1 AND Vehicle_brand=? AND Vehicle_model=? AND Production_year BETWEEN ? AND ?",
                      (marka, model_auta, rok - 1, rok + 1)).iloc[0]
        if podobne.n:
            st.write(f"Dla porównania: {int(podobne.n)} ogłoszeń tego modelu z lat {rok-1}–{rok+1}, średnia cena {podobne.sr:,.0f} PLN.".replace(",", " "))