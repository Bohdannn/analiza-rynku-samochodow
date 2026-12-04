# Analiza rynku ogłoszeń samochodowych i model wyceny ceny

Projekt analizy danych na zbiorze 208 304 ogłoszeń sprzedaży samochodów z Polski (2021). Obejmuje kontrolę jakości danych, relacyjną bazę SQLite, eksplorację rynku, model predykcji ceny ofertowej oraz interaktywne dashboardy.

**Wynik:** model Random Forest przewiduje cenę ofertową z błędem MAE ok. 9 500 PLN i R² = 0,906 na zbiorze testowym, czyli o 77% dokładniej niż predykcja medianą.

> *EN: End-to-end data analysis of 208k Polish used-car listings: data quality checks, SQLite database, market exploration, price prediction (Random Forest, R² = 0.906, MAE ≈ 9.5k PLN) and interactive dashboards (Plotly, Streamlit).*

**Dashboardy online:**
- [Dashboard rynku](https://bohdannn.github.io/analiza-rynku-samochodow/wyniki/dashboard_rynku.html)
- [Diagnostyka modelu](https://bohdannn.github.io/analiza-rynku-samochodow/wyniki/diagnostyka_modelu.html)
- [Analiza aut używanych 2011–2021: deprecjacja, premie, anomalie](https://bohdannn.github.io/analiza-rynku-samochodow/analiza_rynku_2011_2021/00_dashboard_rynku.html)

Projekt ma dwie części:
1. **Analiza całego rynku z bazą SQLite** (`X1_baza.ipynb`): jakość danych, baza relacyjna, eksploracja i model ceny.
2. **Analiza aut używanych z roczników 2011–2021** (`analiza_rynku_2011_2021/`): krzywa utraty wartości, premie cenowe marek i wykrywanie ofert odstających od benchmarku.

## Przebieg projektu

```
Car_sale_ads.csv → kontrola jakości → baza SQLite → eksploracja i dashboard → modele ceny → diagnostyka i raport
```

1. **Kontrola jakości danych.** Konwersja typów, czyszczenie tekstu, sprawdzenie duplikatów (0), braków i walut. Analiza obejmuje tylko ogłoszenia w PLN (208 034 rekordy; 270 ogłoszeń w EUR pominięto). Do dashboardu i modelu użyto centralnych 98% cen (odcięcie 1. i 99. percentyla).
2. **Baza danych SQLite** (`X1_baza.ipynb`). Oczyszczone dane trafiają do relacyjnej bazy `ogloszenia.db`: tabele `marki` (108), `modele` (1 310) i `ogloszenia` (208 304) z kluczami obcymi oraz widok `v_rynek`. Dalsza analiza czyta dane z bazy zapytaniami SQL. Wyniki modelu (metryki, ważność cech, 6 000 predykcji testowych) są zapisywane z powrotem do bazy.
3. **Eksploracja rynku.** Mediany cen według marki, rocznika i paliwa oraz zależność ceny od przebiegu.
4. **Modele predykcji ceny.** Losowa próba 30 000 rekordów, podział 80/20 (24 000 treningowych / 6 000 testowych). Pipeline scikit-learn: imputacja braków, one-hot encoding cech kategorycznych, wartości ewidentnie błędne (np. przebieg > 1 mln km) zamieniane na braki.
5. **Diagnostyka.** Wykres ceny rzeczywistej względem przewidywanej, rozkład błędów, analiza błędu według marek (zapytanie SQL z JOIN).

## Wyniki modeli (zbiór testowy, 6 000 ogłoszeń)

| Model | MAE (PLN) | RMSE (PLN) | R² |
|---|---|---|---|
| Random Forest – cechy numeryczne i kategoryczne | 9 536 | 19 623 | 0,906 |
| HistGradientBoosting – tylko cechy numeryczne | 11 930 | 22 330 | 0,878 |
| Baseline – mediana ceny | 41 167 | 68 328 | –0,144 |

Najważniejsze cechy modelu Random Forest: moc silnika (33%), rok produkcji (26%), wiek auta (22%), napęd na przednie koła (3%), przebieg (3%).

## Część 2: auta używane, roczniki 2011–2021

Skrypt `analiza_rynku_2011_2021/analiza_rynku.py` analizuje 100 896 ofert używanych aut w PLN z roczników 2011–2021 (mediana ceny 50 000 PLN, mediana przebiegu 110 000 km).

- **Deprecjacja:** mediana ceny spada średnio o 15,1% na każdy rok wieku auta (krzywa wykładnicza, R² = 0,985 w skali logarytmicznej). To porównanie przekrojowe roczników w ofertach z 2021 r., a nie zmiana ceny tego samego auta w czasie.
- **Premie cenowe:** po uwzględnieniu wieku, przebiegu, mocy i pojemności najwyższą medianę względem benchmarku ma Mercedes-Benz (+11,6%), a najniższą Citroën (−10,4%).
- **Wykrywanie anomalii:** 218 ofert testowych odstaje od benchmarku. 120 z nich jest co najmniej 30% tańszych (potencjalne okazje lub błędy w ogłoszeniu), a 98 co najmniej 60% droższych. Lista do ręcznej weryfikacji: `03_okazje_i_anomalie.csv`.
- **Model ceny** w tej części (próba 30 000 ofert, 23 562 treningowe / 6 000 testowe): MAE 11 545 PLN, R² = 0,850. Wynik różni się od części 1, bo dotyczy innego zakresu danych (tylko auta używane z roczników 2011–2021).

Uruchomienie: `python analiza_rynku_2011_2021/analiza_rynku.py` (plik `Car_sale_ads.csv` w katalogu głównym repozytorium). Wyniki zapisują się w folderze skryptu.

## Jakość danych

Największe braki: pierwszy właściciel (68,8%), data pierwszej rejestracji (58,5%), emisja CO₂ (54,9%), kraj pochodzenia (43,2%). Kolumny cena, marka, model, rocznik i paliwo są kompletne. Pełne zestawienie: `wyniki/jakosc_danych.csv`.

## Ograniczenia

- Dane to **ceny ofertowe**, nie transakcyjne, z jednego okresu (marzec–maj 2021).
- Ważność cech pokazuje zależności, a nie przyczynowość.
- Losowy podział trening/test może zawyżać jakość modelu, bo podobne oferty trafiają do obu zbiorów. Przed użyciem produkcyjnym należałoby zastosować walidację z podziałem po marce i modelu albo podział czasowy.
- Model nie zastępuje wyceny rzeczoznawcy.

## Struktura repozytorium

```
X1.ipynb                 analiza na danych z CSV
X1_baza.ipynb            wersja z bazą SQLite (wersja końcowa)
baza_danych.py           budowa bazy i zapis wyników modelu
dashboard_streamlit.py   interaktywny dashboard czytający dane z bazy
data/                    spakowane dane wejściowe (Car_sale_ads.zip)
wyniki/                  dashboardy HTML, metryki, ważność cech, predykcje, raport jakości danych
analiza_rynku_2011_2021/ skrypt części 2, pięć dashboardów HTML, tabele wynikowe CSV i raport
```

## Uruchomienie

1. Rozpakuj `data/Car_sale_ads.zip` do katalogu głównego projektu (powstanie plik `Car_sale_ads.csv`, 158 MB). W repozytorium dane są spakowane, bo GitHub nie przyjmuje plików powyżej 100 MB.
2. Zainstaluj zależności: `pip install -r requirements.txt`
3. Uruchom `X1_baza.ipynb` po kolei. Notebook utworzy bazę `ogloszenia.db`, model `wyniki/model_ceny_random_forest.joblib` i pliki wynikowe.
4. Dashboard Streamlit (wymaga `ogloszenia.db`; model kopiujesz obok skryptu, jeśli chcesz używać zakładki „Wycena auta”):
   ```
   streamlit run dashboard_streamlit.py
   ```

## Technologie

Python (Pandas, NumPy, scikit-learn, Plotly, Streamlit, joblib), SQL (SQLite), Jupyter Notebook.

## Autorzy

Projekt realizowany na AGH w Krakowie, kierunek Technologia Przemysłu 4.0.

- Bohdan Horkavyi
