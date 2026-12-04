"""Baza SQLite dla projektu: analiza ogłoszeń samochodowych.

Schemat (znormalizowany, 3NF):
    marki(marka_id PK, nazwa UNIQUE)
    modele(model_id PK, marka_id FK -> marki, nazwa, UNIQUE(marka_id, nazwa))
    ogloszenia(ogloszenie_id PK, model_id FK -> modele, cena, waluta, ... , rdzen_98)
    metryki_modeli(model PK, mae, rmse, r2)
    waznosc_cech(cecha PK, waznosc)
    predykcje(ogloszenie_id PK FK -> ogloszenia, cena_rzeczywista, cena_predykowana, blad_bezwzgledny)
    v_rynek -- widok z oryginalnymi nazwami kolumn (Price, Vehicle_brand, ...) dla notebooka i dashboardu

Użycie z linii poleceń:  python baza_danych.py Car_sale_ads.csv ogloszenia.db
"""
import re
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

WOJEWODZTWA = [
    "Dolnośląskie", "Kujawsko-Pomorskie", "Lubelskie", "Lubuskie", "Łódzkie", "Małopolskie",
    "Mazowieckie", "Opolskie", "Podkarpackie", "Podlaskie", "Pomorskie", "Śląskie",
    "Świętokrzyskie", "Warmińsko-Mazurskie", "Wielkopolskie", "Zachodniopomorskie",
]
_WOJ_RE = re.compile("|".join(re.escape(w) for w in WOJEWODZTWA), re.IGNORECASE)
_WOJ_CANON = {w.lower(): w for w in WOJEWODZTWA}

SCHEMA = """
PRAGMA foreign_keys = ON;
DROP VIEW  IF EXISTS v_rynek;
DROP TABLE IF EXISTS predykcje;
DROP TABLE IF EXISTS waznosc_cech;
DROP TABLE IF EXISTS metryki_modeli;
DROP TABLE IF EXISTS ogloszenia;
DROP TABLE IF EXISTS modele;
DROP TABLE IF EXISTS marki;

CREATE TABLE marki (
    marka_id INTEGER PRIMARY KEY,
    nazwa    TEXT NOT NULL UNIQUE
);
CREATE TABLE modele (
    model_id INTEGER PRIMARY KEY,
    marka_id INTEGER NOT NULL REFERENCES marki(marka_id),
    nazwa    TEXT NOT NULL,
    UNIQUE (marka_id, nazwa)
);
CREATE TABLE ogloszenia (
    ogloszenie_id        INTEGER PRIMARY KEY,
    model_id             INTEGER REFERENCES modele(model_id),
    cena                 REAL,
    waluta               TEXT,
    stan                 TEXT,
    wersja               TEXT,
    generacja            TEXT,
    rok_produkcji        INTEGER,
    wiek_auta            REAL,
    przebieg_km          REAL,
    moc_km               REAL,
    pojemnosc_cm3        REAL,
    paliwo               TEXT,
    emisja_co2           REAL,
    naped                TEXT,
    skrzynia             TEXT,
    nadwozie             TEXT,
    liczba_drzwi         REAL,
    kolor                TEXT,
    kraj_pochodzenia     TEXT,
    pierwszy_wlasciciel  TEXT,
    data_pierwszej_rej   TEXT,
    data_publikacji      TEXT,
    lokalizacja          TEXT,
    wojewodztwo          TEXT,
    rdzen_98             INTEGER NOT NULL DEFAULT 0   -- 1 = PLN, cena > 0, w centralnych 98% cen
);
CREATE INDEX idx_ogl_model   ON ogloszenia(model_id);
CREATE INDEX idx_ogl_rok     ON ogloszenia(rok_produkcji);
CREATE INDEX idx_ogl_paliwo  ON ogloszenia(paliwo);
CREATE INDEX idx_ogl_woj     ON ogloszenia(wojewodztwo);
CREATE INDEX idx_ogl_rdzen   ON ogloszenia(rdzen_98);

CREATE TABLE metryki_modeli (
    model TEXT PRIMARY KEY,
    mae REAL, rmse REAL, r2 REAL
);
CREATE TABLE waznosc_cech (
    cecha TEXT PRIMARY KEY,
    waznosc REAL
);
CREATE TABLE predykcje (
    ogloszenie_id     INTEGER PRIMARY KEY REFERENCES ogloszenia(ogloszenie_id),
    cena_rzeczywista  REAL,
    cena_predykowana  REAL,
    blad_bezwzgledny  REAL
);

CREATE VIEW v_rynek AS
SELECT  o.ogloszenie_id AS ogloszenie_id,
        o.cena AS Price, o.waluta AS Currency, o.stan AS Condition,
        ma.nazwa AS Vehicle_brand, mo.nazwa AS Vehicle_model,
        o.wersja AS Vehicle_version, o.generacja AS Vehicle_generation,
        o.rok_produkcji AS Production_year, o.wiek_auta AS Vehicle_age,
        o.przebieg_km AS Mileage_km, o.moc_km AS Power_HP,
        o.pojemnosc_cm3 AS Displacement_cm3, o.paliwo AS Fuel_type,
        o.emisja_co2 AS CO2_emissions, o.naped AS Drive, o.skrzynia AS Transmission,
        o.nadwozie AS Type, o.liczba_drzwi AS Doors_number, o.kolor AS Colour,
        o.kraj_pochodzenia AS Origin_country, o.pierwszy_wlasciciel AS First_owner,
        o.data_publikacji AS Offer_publication_date, o.wojewodztwo AS Voivodeship,
        o.rdzen_98 AS core_98
FROM ogloszenia o
LEFT JOIN modele mo ON mo.model_id = o.model_id
LEFT JOIN marki  ma ON ma.marka_id = mo.marka_id;
"""


def wojewodztwo(tekst):
    if not isinstance(tekst, str):
        return None
    znalezione = _WOJ_RE.findall(tekst)
    return _WOJ_CANON[znalezione[-1].lower()] if znalezione else None


def oczysc_csv(sciezka_csv):
    """Te same kroki czyszczenia co w notebooku (typy, spacje, braki, duplikaty, wiek auta)."""
    df = pd.read_csv(sciezka_csv, encoding="utf-8-sig", low_memory=False)
    df.columns = df.columns.str.strip()
    for c in ["Price", "Production_year", "Mileage_km", "Power_HP", "Displacement_cm3", "Doors_number", "CO2_emissions"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in ["First_registration_date", "Offer_publication_date"]:
        df[c] = pd.to_datetime(df[c], format="%d/%m/%Y", errors="coerce")
    for c in df.select_dtypes(include="object").columns:
        df[c] = df[c].astype("string").str.strip().replace({"": pd.NA, "nan": pd.NA, "None": pd.NA})
    df = df.drop_duplicates().reset_index(drop=True)
    rok_ref = int(df["Offer_publication_date"].dt.year.mode().iloc[0])
    df["Vehicle_age"] = (rok_ref - df["Production_year"]).clip(lower=0)
    return df


def zbuduj_baze(df, sciezka_db):
    """Zapisuje oczyszczony DataFrame (oryginalne nazwy kolumn) do znormalizowanej bazy SQLite."""
    sciezka_db = Path(sciezka_db)
    df = df.copy()

    # flaga "centralne 98% cen" liczona jak w notebooku: PLN, cena > 0, kwantyle 1%-99%
    pln = df[(df["Currency"] == "PLN") & (df["Price"] > 0)]
    q01, q99 = pln["Price"].quantile([0.01, 0.99])
    df["rdzen_98"] = ((df["Currency"] == "PLN") & df["Price"].between(q01, q99) & (df["Price"] > 0)).astype(int)
    df["Voivodeship"] = df["Offer_location"].map(wojewodztwo)

    # słowniki marka -> model
    marki = (df["Vehicle_brand"].dropna().astype(str).drop_duplicates().sort_values()
             .reset_index(drop=True).rename("nazwa").to_frame())
    marki.insert(0, "marka_id", np.arange(1, len(marki) + 1))
    modele = (df[["Vehicle_brand", "Vehicle_model"]].dropna().astype(str).drop_duplicates()
              .sort_values(["Vehicle_brand", "Vehicle_model"]).reset_index(drop=True))
    modele = modele.merge(marki, left_on="Vehicle_brand", right_on="nazwa")[["marka_id", "Vehicle_model"]]
    modele = modele.rename(columns={"Vehicle_model": "nazwa"})
    modele.insert(0, "model_id", np.arange(1, len(modele) + 1))

    df = df.merge(marki.rename(columns={"nazwa": "Vehicle_brand"}), on="Vehicle_brand", how="left")
    df = df.merge(modele.rename(columns={"nazwa": "Vehicle_model"}), on=["marka_id", "Vehicle_model"], how="left")

    def txt(c):
        return df[c].astype(object).where(df[c].notna(), None)

    ogl = pd.DataFrame({
        "ogloszenie_id": df["Index"].astype("int64"),
        "model_id": df["model_id"].astype("Int64"),
        "cena": df["Price"], "waluta": txt("Currency"), "stan": txt("Condition"),
        "wersja": txt("Vehicle_version"), "generacja": txt("Vehicle_generation"),
        "rok_produkcji": df["Production_year"].astype("Int64"), "wiek_auta": df["Vehicle_age"],
        "przebieg_km": df["Mileage_km"], "moc_km": df["Power_HP"], "pojemnosc_cm3": df["Displacement_cm3"],
        "paliwo": txt("Fuel_type"), "emisja_co2": df["CO2_emissions"], "naped": txt("Drive"),
        "skrzynia": txt("Transmission"), "nadwozie": txt("Type"), "liczba_drzwi": df["Doors_number"],
        "kolor": txt("Colour"), "kraj_pochodzenia": txt("Origin_country"),
        "pierwszy_wlasciciel": txt("First_owner"),
        "data_pierwszej_rej": df["First_registration_date"].dt.strftime("%Y-%m-%d"),
        "data_publikacji": df["Offer_publication_date"].dt.strftime("%Y-%m-%d"),
        "lokalizacja": txt("Offer_location"), "wojewodztwo": txt("Voivodeship"),
        "rdzen_98": df["rdzen_98"],
    })
    assert ogl["ogloszenie_id"].is_unique, "Kolumna Index musi być unikalna"

    with sqlite3.connect(sciezka_db) as con:
        con.executescript(SCHEMA)
        marki.to_sql("marki", con, if_exists="append", index=False)
        modele.to_sql("modele", con, if_exists="append", index=False)
        ogl.to_sql("ogloszenia", con, if_exists="append", index=False, chunksize=20000)
        con.commit()
        print({t: con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in ["marki", "modele", "ogloszenia"]})
    return sciezka_db


def zapisz_wyniki_modelu(sciezka_db, metryki, waznosc, predykcje):
    """metryki: DataFrame(model, MAE, RMSE, R2); waznosc: DataFrame(cecha, waznosc);
    predykcje: DataFrame(ogloszenie_id, cena_rzeczywista, cena_predykowana, blad_bezwzgledny)."""
    with sqlite3.connect(sciezka_db) as con:
        con.execute("PRAGMA foreign_keys = ON")
        for t in ["predykcje", "waznosc_cech", "metryki_modeli"]:
            con.execute(f"DELETE FROM {t}")
        metryki.rename(columns={"MAE": "mae", "RMSE": "rmse", "R2": "r2"}).to_sql("metryki_modeli", con, if_exists="append", index=False)
        waznosc.to_sql("waznosc_cech", con, if_exists="append", index=False)
        predykcje.to_sql("predykcje", con, if_exists="append", index=False)
        con.commit()


if __name__ == "__main__":
    csv_path = sys.argv[1] if len(sys.argv) > 1 else "Car_sale_ads.csv"
    db_path = sys.argv[2] if len(sys.argv) > 2 else "ogloszenia.db"
    zbuduj_baze(oczysc_csv(csv_path), db_path)
    print("Gotowe:", db_path)
