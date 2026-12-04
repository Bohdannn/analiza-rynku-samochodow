from __future__ import annotations

import json
import re
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


warnings.filterwarnings("ignore", category=FutureWarning)
ROOT = Path(__file__).resolve().parent.parent
OUTPUT = Path(__file__).resolve().parent
SOURCE = ROOT / "Car_sale_ads.csv"
START_YEAR = 2011
END_YEAR = 2021
RANDOM_STATE = 42
SAMPLE_SIZE = 30_000
MIN_GROUP_SIZE = 100

if not SOURCE.exists():
    raise FileNotFoundError(f"Nie znaleziono pliku źródłowego: {SOURCE}")

started = time.time()
data = pd.read_csv(SOURCE, encoding="utf-8-sig", low_memory=False)
data.columns = data.columns.str.strip()
duplicates_removed = int(data.duplicated().sum())
data = data.drop_duplicates().reset_index(drop=True)

for column in [
    "Price",
    "Production_year",
    "Mileage_km",
    "Power_HP",
    "Displacement_cm3",
    "Doors_number",
    "CO2_emissions",
]:
    if column in data:
        data[column] = pd.to_numeric(data[column], errors="coerce")

for column in ["Offer_publication_date", "First_registration_date"]:
    if column in data:
        data[column] = pd.to_datetime(
            data[column], format="%d/%m/%Y", errors="coerce"
        )

for column in data.columns[data.dtypes.eq("object")]:
    data[column] = (
        data[column]
        .astype("string")
        .str.strip()
        .replace({"": pd.NA, "nan": pd.NA, "None": pd.NA})
    )

if "Offer_publication_date" in data and data["Offer_publication_date"].notna().any():
    reference_year = int(data["Offer_publication_date"].dt.year.mode().iloc[0])
else:
    raise ValueError("Brak poprawnych dat publikacji ofert; nie można ustalić wieku aut.")

quality = data.isna().sum().rename("braki").to_frame()
quality["braki_%"] = (quality["braki"] / len(data) * 100).round(2)
quality.sort_values("braki_%", ascending=False).to_csv(
    OUTPUT / "jakosc_danych.csv", encoding="utf-8-sig"
)

if "Currency" not in data:
    raise ValueError("W danych brakuje kolumny Currency.")
market_all = data.loc[
    data["Currency"].eq("PLN")
    & data["Price"].gt(0)
    & data["Production_year"].between(START_YEAR, END_YEAR)
].copy()
used = market_all.loc[market_all["Condition"].eq("Used")].copy()
if used.empty:
    raise ValueError("Brak używanych aut w PLN z roczników 2011–2021.")

used["Vehicle_age"] = reference_year - used["Production_year"]
for column, low, high in [
    ("Mileage_km", 0, 1_000_000),
    ("Power_HP", 1, 2_000),
    ("Displacement_cm3", 100, 10_000),
]:
    if column in used:
        used.loc[~used[column].between(low, high), column] = np.nan

price_q01, price_q99 = used["Price"].quantile([0.01, 0.99]).tolist()
core = used.loc[used["Price"].between(price_q01, price_q99)].copy()

age_summary = (
    core.groupby(["Production_year", "Vehicle_age"], as_index=False)
    .agg(
        liczba_ofert=("Price", "size"),
        mediana_ceny_PLN=("Price", "median"),
        kwartyl_25_PLN=("Price", lambda values: values.quantile(0.25)),
        kwartyl_75_PLN=("Price", lambda values: values.quantile(0.75)),
        mediana_przebiegu_km=("Mileage_km", "median"),
    )
    .sort_values("Vehicle_age")
)
age_zero = age_summary.loc[age_summary["Vehicle_age"].eq(0), "mediana_ceny_PLN"]
reference_price = float(age_zero.iloc[0]) if not age_zero.empty else np.nan
age_summary["indeks_ceny_wiek_0_100"] = (
    age_summary["mediana_ceny_PLN"] / reference_price * 100
    if np.isfinite(reference_price) and reference_price > 0
    else np.nan
)
age_for_fit = age_summary.loc[
    age_summary["liczba_ofert"].ge(MIN_GROUP_SIZE)
    & age_summary["mediana_ceny_PLN"].gt(0)
]
if len(age_for_fit) < 3:
    raise ValueError("Za mało roczników z 100 ofertami do oszacowania krzywej deprecjacji.")
slope, intercept = np.polyfit(
    age_for_fit["Vehicle_age"], np.log(age_for_fit["mediana_ceny_PLN"]), 1
)
age_summary["krzywa_wykładnicza_PLN"] = np.exp(
    intercept + slope * age_summary["Vehicle_age"]
)
age_summary.to_csv(OUTPUT / "01_deprecjacja_roczniki.csv", index=False, encoding="utf-8-sig")
annual_depreciation = float((1 - np.exp(slope)) * 100)
log_r2 = float(
    r2_score(
        np.log(age_for_fit["mediana_ceny_PLN"]),
        intercept + slope * age_for_fit["Vehicle_age"],
    )
)

volume_year = (
    used.groupby("Production_year", as_index=False)
    .agg(liczba_ofert=("Price", "size"), mediana_ceny_PLN=("Price", "median"))
    .sort_values("Production_year")
)
volume_year["udzial_%"] = volume_year["liczba_ofert"] / len(used) * 100
volume_year.to_csv(OUTPUT / "04_wolumen_rocznik.csv", index=False, encoding="utf-8-sig")

volume_brand = (
    used.groupby("Vehicle_brand", dropna=False, as_index=False)
    .agg(liczba_ofert=("Price", "size"), mediana_ceny_PLN=("Price", "median"))
    .sort_values("liczba_ofert", ascending=False)
)
volume_brand["udzial_%"] = volume_brand["liczba_ofert"] / len(used) * 100
volume_brand.to_csv(OUTPUT / "04_wolumen_marka.csv", index=False, encoding="utf-8-sig")

volume_fuel = (
    used.groupby("Fuel_type", dropna=False, as_index=False)
    .agg(liczba_ofert=("Price", "size"), mediana_ceny_PLN=("Price", "median"))
    .sort_values("liczba_ofert", ascending=False)
)
volume_fuel["udzial_%"] = volume_fuel["liczba_ofert"] / len(used) * 100
volume_fuel.to_csv(OUTPUT / "04_wolumen_paliwo.csv", index=False, encoding="utf-8-sig")

provinces = [
    "Dolnośląskie",
    "Kujawsko-Pomorskie",
    "Lubelskie",
    "Lubuskie",
    "Łódzkie",
    "Małopolskie",
    "Mazowieckie",
    "Opolskie",
    "Podkarpackie",
    "Podlaskie",
    "Pomorskie",
    "Śląskie",
    "Świętokrzyskie",
    "Warmińsko-Mazurskie",
    "Wielkopolskie",
    "Zachodniopomorskie",
]
province_pattern = re.compile(
    r"\b(" + "|".join(re.escape(province) for province in provinces) + r")\b",
    re.IGNORECASE,
)


def extract_province(location: object) -> str:
    if pd.isna(location):
        return "Brak danych"
    match = province_pattern.search(str(location))
    if not match:
        return "Brak danych"
    return next(
        province for province in provinces if province.casefold() == match.group(1).casefold()
    )


used["Województwo"] = used["Offer_location"].map(extract_province)
volume_province = (
    used.groupby("Województwo", as_index=False)
    .agg(liczba_ofert=("Price", "size"), mediana_ceny_PLN=("Price", "median"))
    .sort_values("liczba_ofert", ascending=False)
)
volume_province["udzial_%"] = volume_province["liczba_ofert"] / len(used) * 100
volume_province.to_csv(
    OUTPUT / "04_wolumen_wojewodztwo.csv", index=False, encoding="utf-8-sig"
)

numeric_features = ["Vehicle_age", "Mileage_km", "Power_HP", "Displacement_cm3"]
categorical_features = ["Vehicle_brand", "Fuel_type", "Transmission", "Drive", "Type"]
for column in categorical_features:
    if column not in core:
        core[column] = pd.NA
    core[column] = core[column].fillna("Brak danych").astype(str)

sample = core.sample(n=min(SAMPLE_SIZE, len(core)), random_state=RANDOM_STATE)
train, test = train_test_split(sample, test_size=0.2, random_state=RANDOM_STATE)
train_q01, train_q99 = train["Price"].quantile([0.01, 0.99]).tolist()
train = train.loc[train["Price"].between(train_q01, train_q99)].copy()


def make_preprocessor(numeric: list[str], categorical: list[str] | None = None):
    transformers = [
        ("numeric", SimpleImputer(strategy="median"), numeric),
    ]
    if categorical:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="constant", fill_value="Brak danych")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=20)),
                    ]
                ),
                categorical,
            )
        )
    return ColumnTransformer(transformers, remainder="drop")


def make_model(numeric: list[str], categorical: list[str] | None = None):
    return Pipeline(
        [
            ("preprocessor", make_preprocessor(numeric, categorical)),
            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=100,
                    max_depth=22,
                    min_samples_leaf=3,
                    max_features=0.8,
                    n_jobs=-1,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


all_features = numeric_features + categorical_features
price_model = make_model(numeric_features, categorical_features)
numeric_model = make_model(numeric_features)
price_model.fit(train[all_features], train["Price"])
numeric_model.fit(train[numeric_features], train["Price"])
test = test.copy()
test["cena_model_PLN"] = price_model.predict(test[all_features])
test["cena_benchmark_numeryczny_PLN"] = numeric_model.predict(test[numeric_features])
test["blad_wzgledny_pct"] = (
    (test["Price"] - test["cena_model_PLN"]) / test["cena_model_PLN"] * 100
)
test["log_relacja_cena_do_benchmarku"] = np.log(
    test["Price"] / test["cena_benchmark_numeryczny_PLN"].clip(lower=1)
)

evaluation = test.loc[test["Price"].between(price_q01, price_q99)]
metrics = {
    "liczba_wierszy_uczacych": int(len(train)),
    "liczba_wierszy_testowych": int(len(test)),
    "MAE_PLN": float(mean_absolute_error(evaluation["Price"], evaluation["cena_model_PLN"])),
    "RMSE_PLN": float(
        np.sqrt(mean_squared_error(evaluation["Price"], evaluation["cena_model_PLN"]))
    ),
    "R2": float(r2_score(evaluation["Price"], evaluation["cena_model_PLN"])),
    "MAE_benchmark_numeryczny_PLN": float(
        mean_absolute_error(
            evaluation["Price"], evaluation["cena_benchmark_numeryczny_PLN"]
        )
    ),
    "R2_benchmark_numeryczny": float(
        r2_score(evaluation["Price"], evaluation["cena_benchmark_numeryczny_PLN"])
    ),
    "rocznikowy_spadek_mediany_%_rocznie": annual_depreciation,
    "R2_log_krzywej_rocznikowej": log_r2,
}
pd.DataFrame([metrics]).to_csv(
    OUTPUT / "03_jakosc_modelu.csv", index=False, encoding="utf-8-sig"
)

preprocessor = price_model.named_steps["preprocessor"]
feature_names = preprocessor.get_feature_names_out()
importances = price_model.named_steps["regressor"].feature_importances_
importance = pd.DataFrame({"cecha_modelu": feature_names, "waznosc": importances})
importance["obszar"] = importance["cecha_modelu"].str.split("__").str[0]
importance = (
    importance.groupby("obszar", as_index=False)["waznosc"]
    .sum()
    .sort_values("waznosc", ascending=False)
)
importance.to_csv(OUTPUT / "02_waznosc_obszarow.csv", index=False, encoding="utf-8-sig")

premium_rows = []
premium_base = evaluation.copy()
premium_base["log_residuum_numeryczne"] = np.log(
    premium_base["Price"] / premium_base["cena_benchmark_numeryczny_PLN"].clip(lower=1)
)
for column, segment_name in [
    ("Vehicle_brand", "Marka"),
    ("Fuel_type", "Paliwo"),
    ("Transmission", "Skrzynia biegów"),
    ("Drive", "Napęd"),
    ("Type", "Typ nadwozia"),
]:
    groups = premium_base.groupby(column, dropna=False)
    for category, group in groups:
        if len(group) < MIN_GROUP_SIZE:
            continue
        residual = group["log_residuum_numeryczne"]
        premium_rows.append(
            {
                "obszar": segment_name,
                "kategoria": "Brak danych" if pd.isna(category) else str(category),
                "liczba_testowa": int(len(group)),
                "mediana_ceny_PLN": float(group["Price"].median()),
                "premia_skorygowana_mediana_%": float((np.exp(residual.median()) - 1) * 100),
                "premia_skorygowana_p25_%": float((np.exp(residual.quantile(0.25)) - 1) * 100),
                "premia_skorygowana_p75_%": float((np.exp(residual.quantile(0.75)) - 1) * 100),
            }
        )
premiums = pd.DataFrame(premium_rows).sort_values(
    ["obszar", "premia_skorygowana_mediana_%"], ascending=[True, False]
)
premiums.to_csv(OUTPUT / "02_premie_rynkowe.csv", index=False, encoding="utf-8-sig")

central_test = test.loc[test["Price"].between(price_q01, price_q99)]
low_threshold = min(
    float(central_test["log_relacja_cena_do_benchmarku"].quantile(0.02)),
    float(np.log(0.70)),
)
high_threshold = max(
    float(central_test["log_relacja_cena_do_benchmarku"].quantile(0.98)),
    float(np.log(1.60)),
)
anomalies = test.loc[
    test["cena_model_PLN"].ge(5_000)
    & (
        test["log_relacja_cena_do_benchmarku"].le(low_threshold)
        | test["log_relacja_cena_do_benchmarku"].ge(high_threshold)
    )
].copy()
anomalies["typ_odchylenia"] = np.where(
    anomalies["log_relacja_cena_do_benchmarku"].le(low_threshold),
    "Potencjalna okazja — cena znacznie poniżej benchmarku",
    "Cena znacznie powyżej benchmarku — do weryfikacji",
)
anomaly_columns = [
    column
    for column in [
        "Index",
        "Vehicle_brand",
        "Vehicle_model",
        "Production_year",
        "Vehicle_age",
        "Price",
        "cena_model_PLN",
        "cena_benchmark_numeryczny_PLN",
        "blad_wzgledny_pct",
        "Mileage_km",
        "Power_HP",
        "Fuel_type",
        "Transmission",
        "Drive",
        "Type",
        "Offer_publication_date",
        "typ_odchylenia",
    ]
    if column in anomalies
]
anomalies = anomalies[anomaly_columns].sort_values(
    "blad_wzgledny_pct", ascending=True
)
anomalies.to_csv(OUTPUT / "03_okazje_i_anomalie.csv", index=False, encoding="utf-8-sig")

publication_dates = data["Offer_publication_date"].dropna()
currency_counts = data["Currency"].value_counts(dropna=False)
top_brand = str(volume_brand.iloc[0]["Vehicle_brand"])
top_fuel = str(volume_fuel.iloc[0]["Fuel_type"])
top_province = volume_province.loc[
    volume_province["Województwo"].ne("Brak danych")
].iloc[0]
summary = {
    "zrodlo": SOURCE.name,
    "zakres_ofert": {
        "data_od": publication_dates.min().strftime("%Y-%m-%d"),
        "data_do": publication_dates.max().strftime("%Y-%m-%d"),
        "lata_publikacji": sorted(
            int(year) for year in publication_dates.dt.year.dropna().unique()
        ),
    },
    "liczba_wierszy_po_usunieciu_duplikatow": int(len(data)),
    "duplikaty_usuniete": duplicates_removed,
    "waluty": {str(key): int(value) for key, value in currency_counts.items()},
    "zakres_analizy": {
        "waluta": "PLN",
        "warunek": "ogłoszenia używanych aut, roczniki 2011–2021, cena > 0",
        "liczba_ofert": int(len(used)),
        "mediana_ceny_PLN": float(used["Price"].median()),
        "mediana_przebiegu_km": float(used["Mileage_km"].median()),
        "roczniki": {str(int(year)): int(count) for year, count in volume_year.set_index("Production_year")["liczba_ofert"].items()},
        "najczestsza_marka": top_brand,
        "najczestsze_paliwo": top_fuel,
        "najwiekszy_rozpoznany_wolumen_wojewodztwo": str(top_province["Województwo"]),
        "odsetek_bez_rozpoznanego_wojewodztwa": float(
            volume_province.loc[
                volume_province["Województwo"].eq("Brak danych"), "udzial_%"
            ].sum()
        ),
        "centralny_zakres_cen_PLN": [float(price_q01), float(price_q99)],
    },
    "model": metrics,
    "anomalie": {
        "liczba_flagowanych": int(len(anomalies)),
        "prog_log_relacji_okazji": low_threshold,
        "prog_log_relacji_ceny_wysokiej": high_threshold,
        "zasada": "dolne/górne 2% reszt benchmarku numerycznego z ograniczeniem odpowiednio <=70% i >=160% benchmarku",
    },
    "ograniczenie_historyczne": (
        "Wszystkie ogłoszenia opublikowano w 2021 r. Zbiór nie zawiera historycznych "
        "cen transakcyjnych ani ofert z lat 2011–2020. Roczniki 2011–2021 są analizowane "
        "przekrojowo jako wiek samochodu w ofertach z 2021 r."
    ),
}
(OUTPUT / "04_podsumowanie_rynku.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
)

fig = make_subplots(
    rows=2,
    cols=2,
    subplot_titles=(
        "Mediana ceny używanego auta według wieku",
        "Skorygowane premie względem benchmarku numerycznego",
        "Wolumen ogłoszeń według rocznika",
        "Cena oferty i cena przewidywana",
    ),
    vertical_spacing=0.15,
    horizontal_spacing=0.12,
)
fig.add_trace(
    go.Scatter(
        x=age_summary["Vehicle_age"],
        y=age_summary["mediana_ceny_PLN"],
        mode="lines+markers",
        name="Mediana",
        customdata=age_summary["liczba_ofert"],
        hovertemplate="Wiek: %{x} lat<br>Mediana: %{y:,.0f} PLN<br>Oferty: %{customdata}<extra></extra>",
        line={"color": "#197278", "width": 3},
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=age_summary["Vehicle_age"],
        y=age_summary["krzywa_wykładnicza_PLN"],
        mode="lines",
        name="Krzywa wykładnicza",
        line={"color": "#d95d39", "dash": "dash"},
    ),
    row=1,
    col=1,
)
brand_premiums = premiums.loc[premiums["obszar"].eq("Marka")].sort_values(
    "premia_skorygowana_mediana_%"
)
if not brand_premiums.empty:
    selected_premiums = pd.concat([brand_premiums.head(8), brand_premiums.tail(8)])
    fig.add_trace(
        go.Bar(
            x=selected_premiums["premia_skorygowana_mediana_%"],
            y=selected_premiums["kategoria"],
            orientation="h",
            marker_color=[
                "#d95d39" if value < 0 else "#197278"
                for value in selected_premiums["premia_skorygowana_mediana_%"]
            ],
            name="Premia marki",
            hovertemplate="%{y}<br>Premia: %{x:.1f}%<extra></extra>",
        ),
        row=1,
        col=2,
    )
fig.add_trace(
    go.Bar(
        x=volume_year["Production_year"],
        y=volume_year["liczba_ofert"],
        marker_color="#386cb0",
        name="Liczba ogłoszeń",
    ),
    row=2,
    col=1,
)
sample_plot = test.sample(n=min(2500, len(test)), random_state=RANDOM_STATE)
fig.add_trace(
    go.Scattergl(
        x=sample_plot["cena_model_PLN"],
        y=sample_plot["Price"],
        mode="markers",
        marker={"size": 5, "opacity": 0.35, "color": "#386cb0"},
        name="Oferta testowa",
        hovertemplate="Model: %{x:,.0f} PLN<br>Oferta: %{y:,.0f} PLN<extra></extra>",
    ),
    row=2,
    col=2,
)
axis_limit = float(
    np.nanquantile(
        np.concatenate(
            [
                sample_plot["cena_model_PLN"].to_numpy(),
                sample_plot["Price"].to_numpy(),
            ]
        ),
        0.99,
    )
)
fig.add_trace(
    go.Scatter(
        x=[0, axis_limit],
        y=[0, axis_limit],
        mode="lines",
        line={"color": "#777", "dash": "dash"},
        name="Idealna zgodność",
    ),
    row=2,
    col=2,
)
fig.update_xaxes(title_text="Wiek (lata)", row=1, col=1)
fig.update_yaxes(title_text="Cena (PLN)", row=1, col=1)
fig.update_xaxes(title_text="Różnica względem benchmarku (%)", row=1, col=2)
fig.update_xaxes(title_text="Rok produkcji", row=2, col=1)
fig.update_yaxes(title_text="Liczba ofert", row=2, col=1)
fig.update_xaxes(title_text="Cena przewidywana (PLN)", row=2, col=2, range=[0, axis_limit])
fig.update_yaxes(title_text="Cena ofertowa (PLN)", row=2, col=2, range=[0, axis_limit])
fig.update_layout(
    title=(
        "Polski rynek używanych samochodów | oferty 2021 | "
        f"roczniki {START_YEAR}–{END_YEAR}"
    ),
    template="plotly_white",
    height=1000,
    showlegend=False,
    margin={"t": 100, "l": 70, "r": 30, "b": 60},
)

dashboard = f"""<!doctype html>
<html lang="pl"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Analiza rynku aut używanych 2011–2021</title>
<style>
body{{max-width:1450px;margin:25px auto;padding:0 20px;font:16px Segoe UI,Arial,sans-serif;color:#202b2c}}
.notice{{padding:14px;background:#fff2d5;border-left:5px solid #d99500}}
.kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px}}
.kpi{{padding:16px;background:#e8f1f2;border-left:5px solid #197278}}
.kpi strong{{display:block;font-size:23px;margin-top:8px}}
</style></head><body>
<h1>Analiza rynku używanych samochodów</h1>
<p>Polska | oferty z okresu {publication_dates.min():%d.%m.%Y}–{publication_dates.max():%d.%m.%Y}</p>
<div class="notice"><b>Interpretacja okresu:</b> baza zawiera ogłoszenia z 2021 r.
Lata 2011–2021 oznaczają roczniki aut, nie historyczne ceny dla każdego roku.</div>
<div class="kpis">
<div class="kpi">Oferty używanych aut w PLN<strong>{len(used):,}</strong></div>
<div class="kpi">Mediana ceny<strong>{used['Price'].median():,.0f} PLN</strong></div>
<div class="kpi">Rocznikowy spadek mediany<strong>{annual_depreciation:.1f}% / rok</strong></div>
<div class="kpi">MAE modelu testowego<strong>{metrics['MAE_PLN']:,.0f} PLN</strong></div>
</div>
{fig.to_html(full_html=False, include_plotlyjs="cdn")}
<h2>Dashboardy szczegółowe</h2>
<ul>
<li><a href="01_dashboard_deprecjacja.html">Model deprecjacji</a></li>
<li><a href="02_dashboard_premie.html">Premie rynkowe</a></li>
<li><a href="03_dashboard_okazje.html">Okazje i anomalie</a></li>
<li><a href="04_dashboard_profil.html">Profil wolumenowy rynku</a></li>
</ul>
<p>Premie są różnicami median reszt logarytmicznych po benchmarku wieku i parametrów
technicznych; nie są dowodem przyczynowości. Kandydatów na okazje należy zweryfikować
pod kątem stanu, historii i kompletności ogłoszenia.</p>
</body></html>"""
(OUTPUT / "00_dashboard_rynku.html").write_text(dashboard, encoding="utf-8")

def write_dashboard(
    filename: str,
    title: str,
    subtitle: str,
    kpis: list[tuple[str, str]],
    charts: list[tuple[str, go.Figure]],
    notes: str,
) -> None:
    kpi_cards = "".join(
        f'<div class="kpi">{label}<strong>{value}</strong></div>'
        for label, value in kpis
    )
    chart_sections = []
    for index, (heading, chart) in enumerate(charts):
        chart_sections.append(
            f"<section><h2>{heading}</h2>"
            f"{chart.to_html(full_html=False, include_plotlyjs='cdn' if index == 0 else False)}"
            "</section>"
        )
    html = f"""<!doctype html>
<html lang="pl"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
body{{max-width:1450px;margin:25px auto;padding:0 20px;font:16px Segoe UI,Arial,sans-serif;color:#202b2c}}
.notice{{padding:14px;background:#fff2d5;border-left:5px solid #d99500}}
.kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px}}
.kpi{{padding:16px;background:#e8f1f2;border-left:5px solid #197278}}
.kpi strong{{display:block;font-size:23px;margin-top:8px}}
.links{{line-height:2}}
.dataframe{{border-collapse:collapse;width:100%;font-size:14px}}
.dataframe th,.dataframe td{{padding:8px;border-bottom:1px solid #ddd;text-align:left}}
</style></head><body>
<nav class="links"><a href="00_dashboard_rynku.html">Wszystkie dashboardy</a> |
<a href="01_dashboard_deprecjacja.html">Deprecjacja</a> |
<a href="02_dashboard_premie.html">Premie</a> |
<a href="03_dashboard_okazje.html">Okazje i anomalie</a> |
<a href="04_dashboard_profil.html">Profil rynku</a></nav>
<h1>{title}</h1><p>{subtitle}</p>
<div class="notice">{notes}</div>
<div class="kpis">{kpi_cards}</div>
{"".join(chart_sections)}
</body></html>"""
    (OUTPUT / filename).write_text(html, encoding="utf-8")

age_curve = go.Figure()
age_curve.add_trace(
    go.Scatter(
        x=age_summary["Vehicle_age"],
        y=age_summary["mediana_ceny_PLN"],
        mode="lines+markers",
        name="Mediana ofert",
        customdata=np.column_stack(
            [
                age_summary["Production_year"],
                age_summary["liczba_ofert"],
                age_summary["kwartyl_25_PLN"],
                age_summary["kwartyl_75_PLN"],
            ]
        ),
        error_y={
            "type": "data",
            "symmetric": False,
            "array": age_summary["kwartyl_75_PLN"] - age_summary["mediana_ceny_PLN"],
            "arrayminus": age_summary["mediana_ceny_PLN"] - age_summary["kwartyl_25_PLN"],
            "visible": True,
        },
        hovertemplate=(
            "Wiek: %{x} lat<br>Rocznik: %{customdata[0]:.0f}"
            "<br>Mediana: %{y:,.0f} PLN<br>Oferty po filtrze cen: %{customdata[1]:.0f}"
            "<br>Przedział Q1–Q3: %{customdata[2]:,.0f}–%{customdata[3]:,.0f} PLN"
            "<extra></extra>"
        ),
        line={"color": "#197278", "width": 3},
    )
)
age_curve.add_trace(
    go.Scatter(
        x=age_summary["Vehicle_age"],
        y=age_summary["krzywa_wykładnicza_PLN"],
        mode="lines",
        name="Dopasowana krzywa wykładnicza",
        line={"color": "#d95d39", "dash": "dash"},
    )
)
age_curve.update_layout(
    template="plotly_white",
    height=520,
    xaxis_title="Wiek samochodu w 2021 r. (lata)",
    yaxis_title="Cena ofertowa (PLN)",
    legend={"orientation": "h", "y": 1.12},
)

age_index_chart = go.Figure(
    go.Bar(
        x=age_summary["Production_year"],
        y=age_summary["indeks_ceny_wiek_0_100"],
        marker_color="#386cb0",
        customdata=age_summary[["Vehicle_age", "liczba_ofert"]],
        hovertemplate=(
            "Rocznik: %{x}<br>Indeks względem rocznika 2021: %{y:.1f}"
            "<br>Wiek: %{customdata[0]} lat<br>Oferty: %{customdata[1]}"
            "<extra></extra>"
        ),
    )
)
age_index_chart.update_layout(
    template="plotly_white",
    height=420,
    xaxis_title="Rocznik",
    yaxis_title="Indeks mediany ceny (2021 = 100)",
)

mileage_age_chart = go.Figure(
    go.Scatter(
        x=age_summary["Vehicle_age"],
        y=age_summary["mediana_przebiegu_km"],
        mode="lines+markers",
        marker={"color": "#6a994e", "size": 10},
        customdata=age_summary[["Production_year", "liczba_ofert"]],
        hovertemplate=(
            "Wiek: %{x} lat<br>Rocznik: %{customdata[0]:.0f}"
            "<br>Mediana przebiegu: %{y:,.0f} km"
            "<br>Oferty: %{customdata[1]:.0f}<extra></extra>"
        ),
    )
)
mileage_age_chart.update_layout(
    template="plotly_white",
    height=420,
    xaxis_title="Wiek samochodu w 2021 r. (lata)",
    yaxis_title="Mediana przebiegu (km)",
)
write_dashboard(
    "01_dashboard_deprecjacja.html",
    "Model deprecjacji — ceny według wieku auta",
    "Przekrojowe porównanie roczników aut w ogłoszeniach opublikowanych w 2021 r.",
    [
        ("Szacowany spadek mediany / rok wieku", f"{annual_depreciation:.1f}%"),
        ("R² dopasowania w skali log", f"{log_r2:.3f}"),
        ("Liczba analizowanych ofert", f"{len(used):,}"),
    ],
    [
        ("Mediana ceny i krzywa wykładnicza", age_curve),
        ("Indeks mediany ceny według rocznika", age_index_chart),
        ("Przebieg a wiek auta", mileage_age_chart),
    ],
    "Wszystkie oferty pochodzą z 2021 r.; wykres nie przedstawia historycznej zmiany ceny "
    "tego samego samochodu. Przedziały na wykresie median oznaczają kwartyle cen. "
    "Różnice między rocznikami współwystępują z różnicami przebiegu, stanu i wyposażenia.",
)

premium_areas = [
    ("Marka", "Premia marki względem benchmarku"),
    ("Paliwo", "Premia według rodzaju paliwa"),
    ("Typ nadwozia", "Premia według typu nadwozia"),
    ("Skrzynia biegów", "Premia według skrzyni biegów"),
    ("Napęd", "Premia według rodzaju napędu"),
]
premium_fig = make_subplots(
    rows=len(premium_areas),
    cols=1,
    subplot_titles=[title for _, title in premium_areas],
    vertical_spacing=0.075,
)
for row, (area, _) in enumerate(premium_areas, start=1):
    area_data = premiums.loc[premiums["obszar"].eq(area)].sort_values(
        "premia_skorygowana_mediana_%"
    )
    premium_fig.add_trace(
        go.Bar(
            x=area_data["premia_skorygowana_mediana_%"],
            y=area_data["kategoria"],
            orientation="h",
            marker_color=[
                "#d95d39" if value < 0 else "#197278"
                for value in area_data["premia_skorygowana_mediana_%"]
            ],
            customdata=area_data[["liczba_testowa", "premia_skorygowana_p25_%", "premia_skorygowana_p75_%"]],
            hovertemplate=(
                "%{y}<br>Premia mediany: %{x:+.1f}%"
                "<br>Oferty testowe: %{customdata[0]}"
                "<br>Przedział Q1–Q3 premii: %{customdata[1]:+.1f}%–%{customdata[2]:+.1f}%"
                "<extra></extra>"
            ),
            showlegend=False,
        ),
        row=row,
        col=1,
    )
    premium_fig.add_vline(x=0, line_color="#555", line_width=1, row=row, col=1)
    premium_fig.update_xaxes(title_text="Premia mediany względem benchmarku (%)", row=row, col=1)
premium_fig.update_layout(
    template="plotly_white",
    height=300 * len(premium_areas),
    margin={"l": 140, "r": 30, "t": 80, "b": 50},
)

importance_fig = go.Figure(
    go.Bar(
        x=importance["waznosc"] * 100,
        y=importance["obszar"],
        orientation="h",
        marker_color="#386cb0",
        text=(importance["waznosc"] * 100).map(lambda value: f"{value:.1f}%"),
        textposition="outside",
        hovertemplate="%{y}<br>Udział ważności: %{x:.2f}%<extra></extra>",
    )
)
importance_fig.update_layout(
    template="plotly_white",
    height=400,
    xaxis_title="Suma ważności w modelu Random Forest (%)",
    yaxis_title="Obszar cech",
)
top_premiums = premiums.loc[premiums["obszar"].eq("Marka")]
write_dashboard(
    "02_dashboard_premie.html",
    "Premie rynkowe — co wiąże się z wyższą ceną?",
    "Premie obliczone na danych testowych jako różnice median reszt po benchmarku wieku i parametrów technicznych.",
    [
        ("Segmenty z minimalną liczebnością", f"{len(premiums):,}"),
        ("Najwyższa premia marki", f"{top_premiums.iloc[0]['premia_skorygowana_mediana_%']:+.1f}%"),
        ("Najniższa premia marki", f"{top_premiums.iloc[-1]['premia_skorygowana_mediana_%']:+.1f}%"),
    ],
    [
        ("Premie według marki, paliwa, nadwozia, skrzyni i napędu", premium_fig),
        ("Ważność obszarów w predykcji ceny", importance_fig),
    ],
    "Wartość dodatnia oznacza, że mediana ceny segmentu przewyższa benchmark numeryczny "
    "(wiek, przebieg, moc i pojemność); wartość ujemna oznacza cenę poniżej benchmarku. "
    "To zależności obserwacyjne, a nie dowód przyczynowości.",
)

central_evaluation = test.loc[test["Price"].between(price_q01, price_q99)].copy()
scatter_limit = float(
    np.nanquantile(
        np.concatenate(
            [
                central_evaluation["cena_benchmark_numeryczny_PLN"].to_numpy(),
                central_evaluation["Price"].to_numpy(),
            ]
        ),
        0.99,
    )
)
scatter_sample = central_evaluation.sample(
    n=min(2500, len(central_evaluation)), random_state=RANDOM_STATE
)
anomaly_scatter = go.Figure()
anomaly_scatter.add_trace(
    go.Scattergl(
        x=scatter_sample["cena_benchmark_numeryczny_PLN"],
        y=scatter_sample["Price"],
        mode="markers",
        name="Pozostałe oferty testowe",
        marker={"size": 5, "color": "#9aa6a6", "opacity": 0.35},
        hovertemplate="Benchmark: %{x:,.0f} PLN<br>Cena: %{y:,.0f} PLN<extra></extra>",
    )
)
for kind, color in [
    ("Potencjalna okazja — cena znacznie poniżej benchmarku", "#d95d39"),
    ("Cena znacznie powyżej benchmarku — do weryfikacji", "#7b4397"),
]:
    subset = anomalies.loc[anomalies["typ_odchylenia"].eq(kind)]
    if not subset.empty:
        anomaly_scatter.add_trace(
            go.Scatter(
                x=subset["cena_benchmark_numeryczny_PLN"],
                y=subset["Price"],
                mode="markers",
                name=kind,
                marker={"size": 9, "color": color, "symbol": "diamond"},
                text=subset["Vehicle_brand"].astype(str) + " " + subset["Vehicle_model"].astype(str),
                hovertemplate=(
                    "%{text}<br>Benchmark: %{x:,.0f} PLN"
                    "<br>Cena: %{y:,.0f} PLN<extra></extra>"
                ),
            )
        )
anomaly_scatter.add_trace(
    go.Scatter(
        x=[0, scatter_limit],
        y=[0, scatter_limit],
        mode="lines",
        name="Cena równa benchmarkowi",
        line={"color": "#222", "dash": "dash"},
    )
)
anomaly_scatter.update_layout(
    template="plotly_white",
    height=560,
    xaxis={"title": "Benchmark ceny (wiek i parametry techniczne, PLN)", "range": [0, scatter_limit]},
    yaxis={"title": "Cena ofertowa (PLN)", "range": [0, scatter_limit]},
    legend={"orientation": "h", "y": -0.25},
)

hist_data = test["log_relacja_cena_do_benchmarku"] * 100
hist_chart = go.Figure(
    go.Histogram(
        x=hist_data.clip(-100, 300),
        nbinsx=60,
        marker_color="#386cb0",
        name="Testowe oferty",
        hovertemplate="Odchylenie: %{x:.1f}%<br>Liczba ofert: %{y}<extra></extra>",
    )
)
hist_chart.add_vline(
    x=(np.exp(low_threshold) - 1) * 100,
    line_color="#d95d39",
    annotation_text="Próg potencjalnej okazji",
)
hist_chart.add_vline(
    x=(np.exp(high_threshold) - 1) * 100,
    line_color="#7b4397",
    annotation_text="Próg ceny wysokiej",
)
hist_chart.update_layout(
    template="plotly_white",
    height=420,
    xaxis_title="Cena względem benchmarku numerycznego (%) — oś ograniczona do −100%…+300%",
    yaxis_title="Liczba ofert testowych",
)
top_opportunities = anomalies.loc[
    anomalies["typ_odchylenia"].str.startswith("Potencjalna okazja")
].nsmallest(20, "blad_wzgledny_pct")
table_columns = [
    "Vehicle_brand",
    "Vehicle_model",
    "Production_year",
    "Price",
    "cena_benchmark_numeryczny_PLN",
    "blad_wzgledny_pct",
]
opportunity_table = top_opportunities[table_columns].rename(
    columns={
        "Vehicle_brand": "Marka",
        "Vehicle_model": "Model",
        "Production_year": "Rocznik",
        "Price": "Cena (PLN)",
        "cena_benchmark_numeryczny_PLN": "Benchmark (PLN)",
        "blad_wzgledny_pct": "Odchylenie od modelu (%)",
    }
)
opportunity_table["Cena (PLN)"] = opportunity_table["Cena (PLN)"].round(0).astype(int)
opportunity_table["Benchmark (PLN)"] = opportunity_table["Benchmark (PLN)"].round(0).astype(int)
opportunity_table["Odchylenie od modelu (%)"] = opportunity_table["Odchylenie od modelu (%)"].round(1)
table_html = opportunity_table.to_html(index=False, border=0, classes="dataframe")
anomaly_counts = anomalies["typ_odchylenia"].value_counts().to_dict()
write_dashboard(
    "03_dashboard_okazje.html",
    "Okazje rynkowe i anomalie cenowe",
    "Testowe oferty porównane z modelem ceny oraz numerycznym benchmarkiem wieku i parametrów technicznych.",
    [
        ("Flagowane oferty", f"{len(anomalies):,}"),
        ("Potencjalne okazje", f"{anomaly_counts.get('Potencjalna okazja — cena znacznie poniżej benchmarku', 0):,}"),
        ("Ceny znacznie powyżej benchmarku", f"{anomaly_counts.get('Cena znacznie powyżej benchmarku — do weryfikacji', 0):,}"),
        ("MAE modelu na zbiorze testowym", f"{metrics['MAE_PLN']:,.0f} PLN"),
    ],
    [
        ("Cena oferty a benchmark — oznaczone odstające ogłoszenia", anomaly_scatter),
        ("Rozkład odchyleń od benchmarku", hist_chart),
    ],
    "Wykres rozrzutu pokazuje próbę ofert w zakresie cen 1.–99. percentyla oraz flagowane "
    "odstające oferty. Tabela poniżej zestawia 20 ofert o największym ujemnym odchyleniu. "
    "Każdy kandydat wymaga ręcznej weryfikacji stanu, historii i poprawności ogłoszenia.",
)
(OUTPUT / "03_dashboard_okazje.html").write_text(
    (OUTPUT / "03_dashboard_okazje.html").read_text(encoding="utf-8").replace(
        "</body>", f"<section><h2>Największe odchylenia cenowe — kandydaci do weryfikacji</h2>{table_html}</section></body>"
    ),
    encoding="utf-8",
)

brand_chart_data = volume_brand.head(15).sort_values("liczba_ofert")
brand_volume_fig = go.Figure(
    go.Bar(
        x=brand_chart_data["liczba_ofert"],
        y=brand_chart_data["Vehicle_brand"],
        orientation="h",
        marker_color="#197278",
        customdata=brand_chart_data[["udzial_%", "mediana_ceny_PLN"]],
        hovertemplate=(
            "%{y}<br>Oferty: %{x:,}<br>Udział: %{customdata[0]:.1f}%"
            "<br>Mediana ceny: %{customdata[1]:,.0f} PLN<extra></extra>"
        ),
    )
)
brand_volume_fig.update_layout(
    template="plotly_white",
    height=600,
    xaxis_title="Liczba ogłoszeń",
    yaxis_title="Marka",
)

fuel_volume_fig = go.Figure(
    go.Pie(
        labels=volume_fuel["Fuel_type"].fillna("Brak danych"),
        values=volume_fuel["liczba_ofert"],
        hole=0.45,
        sort=False,
        customdata=volume_fuel[["udzial_%", "mediana_ceny_PLN"]],
        hovertemplate=(
            "%{label}<br>Oferty: %{value:,}<br>Udział: %{customdata[0]:.1f}%"
            "<br>Mediana ceny: %{customdata[1]:,.0f} PLN<extra></extra>"
        ),
    )
)
fuel_volume_fig.update_layout(template="plotly_white", height=500)

province_chart_data = volume_province.loc[
    volume_province["Województwo"].ne("Brak danych")
].sort_values("liczba_ofert")
province_chart = go.Figure(
    go.Bar(
        x=province_chart_data["liczba_ofert"],
        y=province_chart_data["Województwo"],
        orientation="h",
        marker_color="#6a994e",
        customdata=province_chart_data["udzial_%"],
        hovertemplate="%{y}<br>Oferty: %{x:,}<br>Udział: %{customdata:.1f}%<extra></extra>",
    )
)
province_chart.update_layout(
    template="plotly_white",
    height=650,
    xaxis_title="Liczba ogłoszeń z rozpoznanym województwem",
    yaxis_title="Województwo",
)

year_volume_fig = go.Figure(
    go.Bar(
        x=volume_year["Production_year"],
        y=volume_year["liczba_ofert"],
        marker_color="#386cb0",
        customdata=volume_year[["udzial_%", "mediana_ceny_PLN"]],
        hovertemplate=(
            "Rocznik: %{x}<br>Oferty: %{y:,}<br>Udział: %{customdata[0]:.1f}%"
            "<br>Mediana ceny: %{customdata[1]:,.0f} PLN<extra></extra>"
        ),
    )
)
year_volume_fig.update_layout(
    template="plotly_white",
    height=420,
    xaxis_title="Rocznik samochodu",
    yaxis_title="Liczba ogłoszeń",
)
write_dashboard(
    "04_dashboard_profil.html",
    "Profil wolumenowy polskiego rynku wtórnego",
    "Rozkład ogłoszeń używanych samochodów w PLN, roczniki 2011–2021, publikowanych w 2021 r.",
    [
        ("Ogłoszenia w analizie", f"{len(used):,}"),
        ("Mediana ceny", f"{used['Price'].median():,.0f} PLN"),
        ("Mediana przebiegu", f"{used['Mileage_km'].median():,.0f} km"),
        ("Najczęstsza marka", top_brand),
        ("Najczęstsze paliwo", top_fuel),
        ("Lokalizacja bez rozpoznanego województwa", f"{summary['zakres_analizy']['odsetek_bez_rozpoznanego_wojewodztwa']:.1f}%"),
    ],
    [
        ("Ogłoszenia według rocznika", year_volume_fig),
        ("15 najczęstszych marek", brand_volume_fig),
        ("Struktura według paliwa", fuel_volume_fig),
        ("Ogłoszenia według województwa", province_chart),
    ],
    "Wolumen oznacza liczbę ogłoszeń w zbiorze, nie liczbę sprzedanych samochodów. "
    "Województwo rozpoznano na podstawie tekstowej lokalizacji; wpisy bez rozpoznania "
    "pokazano w KPI, a pominięto na wykresie województw.",
)

top_premiums = premiums.loc[premiums["obszar"].eq("Marka")]
top_expensive = top_premiums.head(5)
top_discounted = top_premiums.tail(5).sort_values("premia_skorygowana_mediana_%")
top_volume = volume_brand.head(5)
anomaly_counts = anomalies["typ_odchylenia"].value_counts().to_dict()
report = f"""# Analiza rynku i cen używanych samochodów w Polsce, roczniki 2011–2021

## Zakres i interpretacja danych

Źródło: `{SOURCE.name}`. Po usunięciu {duplicates_removed:,} duplikatów baza zawiera
{len(data):,} wierszy. Ogłoszenia opublikowano od {publication_dates.min():%d.%m.%Y}
do {publication_dates.max():%d.%m.%Y}; wszystkie pochodzą z 2021 r. Analiza dotyczy
{len(used):,} ogłoszeń używanych aut z ceną dodatnią w PLN i rocznikiem 2011–2021.
Mediana ceny wynosi {used['Price'].median():,.0f} PLN, a mediana przebiegu
{used['Mileage_km'].median():,.0f} km.

**Ważne ograniczenie:** dane nie zawierają historycznych cen ofert ani transakcji
z lat 2011–2020. Wnioski o deprecjacji są przekrojowym porównaniem różnych roczników
w ogłoszeniach z 2021 r., a nie zmianą wartości tego samego auta w czasie. Ceny są
ofertowe, waluta EUR została pominięta, a obserwacje nie są cenami transakcyjnymi.

## 1. Model deprecjacji

Mediany cen dla roczników 2011–2021 znajdują się w `01_deprecjacja_roczniki.csv`.
Przy wyznaczaniu median odcięto skrajny 1% cen z każdego końca rozkładu badanego
segmentu; kolumna `liczba_ofert` w tym pliku podaje liczebność po tym odcięciu.
Pełne wolumeny roczników znajdują się w `04_wolumen_rocznik.csv`. Na logarytmach
median cen roczników z co najmniej {MIN_GROUP_SIZE} ofertami dopasowano prostą
krzywą wykładniczą. Oszacowany przekrojowy spadek mediany wynosi
**{annual_depreciation:.1f}% na dodatkowy rok wieku** (R² w skali logarytmicznej:
{log_r2:.3f}). Jest to zależność opisowa; nie uwzględnia pełnej historii serwisowej,
stanu, wersji wyposażenia ani inflacji.

## 2. Premie rynkowe

Plik `02_premie_rynkowe.csv` pokazuje mediany reszt cen po benchmarku opartym na wieku,
przebiegu, mocy i pojemności. Premia oznacza różnicę ceny segmentu względem przewidywanej
ceny z cech numerycznych; porównanie nie jest eksperymentem przyczynowym. Segmenty
zawierają co najmniej {MIN_GROUP_SIZE} obserwacji testowych.

Najwyższe skorygowane mediany marek:
{chr(10).join(f"- {row['kategoria']}: {row['premia_skorygowana_mediana_%']:+.1f}%" for _, row in top_expensive.iterrows()) or "- Brak segmentów spełniających próg liczebności."}

Najniższe skorygowane mediany marek:
{chr(10).join(f"- {row['kategoria']}: {row['premia_skorygowana_mediana_%']:+.1f}%" for _, row in top_discounted.iterrows()) or "- Brak segmentów spełniających próg liczebności."}

Model uwzględnia też markę, paliwo, typ nadwozia, napęd i skrzynię biegów.
Udziały ważności obszarów w predykcji znajdują się w `02_waznosc_obszarow.csv`.

## 3. Okazje rynkowe i anomalie

Model Random Forest dopasowano na losowej próbie {len(sample):,} rekordów (podział
trening/test 80/20). Testowy MAE to {metrics['MAE_PLN']:,.0f} PLN, RMSE
{metrics['RMSE_PLN']:,.0f} PLN, R² {metrics['R2']:.3f}; szczegóły i benchmark
numeryczny są w `03_jakosc_modelu.csv`.
Metryki błędu liczone są na centralnym zakresie cen (1.–99. percentyl); odstające
oferty oceniano osobno.

Plik `03_okazje_i_anomalie.csv` zawiera testowe oferty w skrajnych 2% reszt, które
równocześnie są co najmniej 30% tańsze lub 60% droższe od benchmarku wieku i parametrów
technicznych. Oznaczenie „potencjalna okazja” jest wskazówką do sprawdzenia ogłoszenia,
nie rekomendacją zakupu. Liczby flag: {json.dumps(anomaly_counts, ensure_ascii=False)}.
Model jest ogólnorynkowy i nie zastępuje porównania identycznych wersji wyposażenia.

## 4. Profil wolumenowy rynku

Najliczniejsze marki w badanym zbiorze:
{chr(10).join(f"- {row['Vehicle_brand']}: {int(row['liczba_ofert']):,} ofert ({row['udzial_%']:.1f}%)" for _, row in top_volume.iterrows())}

Najliczniejsze paliwo: **{top_fuel}**. Największy rozpoznany wolumen wojewódzki:
**{top_province['Województwo']}** ({int(top_province['liczba_ofert']):,} ofert).
Rozkłady roczników, marek, paliw i województw są w plikach `04_wolumen_*.csv`.
Lokalizacje, których nie udało się rozpoznać po nazwie województwa, oznaczono
„Brak danych”.

## Pliki wynikowe

- `00_dashboard_rynku.html` — interaktywny dashboard.
- `01_dashboard_deprecjacja.html` — dashboard krzywej wartości i przebiegu względem wieku.
- `02_dashboard_premie.html` — dashboard premii segmentów i ważności cech.
- `03_dashboard_okazje.html` — dashboard anomalii, odchyleń i kandydatów do weryfikacji.
- `04_dashboard_profil.html` — dashboard wolumenu według rocznika, marki, paliwa i województwa.
- `01_deprecjacja_roczniki.csv` — mediany cen i dopasowana krzywa względem wieku.
- `02_premie_rynkowe.csv`, `02_waznosc_obszarow.csv` — premie i ważność cech.
- `03_okazje_i_anomalie.csv`, `03_jakosc_modelu.csv` — odstające oferty i metryki.
- `04_wolumen_*.csv`, `04_podsumowanie_rynku.json` — profil wolumenowy i podsumowanie.
- `jakosc_danych.csv` — braki danych.
- `analiza_rynku.py` — skrypt odtwarzający wyniki; wymagane biblioteki: pandas, numpy,
  scikit-learn, plotly i joblib.

Analiza użyła {metrics['liczba_wierszy_uczacych']:,} rekordów treningowych i
{metrics['liczba_wierszy_testowych']:,} testowych. Czas wykonania: {time.time() - started:.1f} s.
"""
(OUTPUT / "raport_analizy.md").write_text(report, encoding="utf-8")
joblib.dump(price_model, OUTPUT / "model_ceny_random_forest.joblib")

print(f"Analiza zakończona. Oferty w analizie: {len(used):,}")
print(f"Deklarowany spadek mediany rocznikowej: {annual_depreciation:.2f}% / rok")
print(
    f"Model testowy: MAE={metrics['MAE_PLN']:.0f} PLN, "
    f"RMSE={metrics['RMSE_PLN']:.0f} PLN, R2={metrics['R2']:.3f}"
)
print(f"Flagowane oferty: {len(anomalies):,}; wyniki: {OUTPUT}")
