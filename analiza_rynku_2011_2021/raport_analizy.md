# Analiza rynku i cen używanych samochodów w Polsce, roczniki 2011–2021

## Zakres i interpretacja danych

Źródło: `Car_sale_ads.csv`. Po usunięciu 0 duplikatów baza zawiera
208,304 wierszy. Ogłoszenia opublikowano od 26.03.2021
do 05.05.2021; wszystkie pochodzą z 2021 r. Analiza dotyczy
100,896 ogłoszeń używanych aut z ceną dodatnią w PLN i rocznikiem 2011–2021.
Mediana ceny wynosi 50,000 PLN, a mediana przebiegu
110,000 km.

**Ważne ograniczenie:** dane nie zawierają historycznych cen ofert ani transakcji
z lat 2011–2020. Wnioski o deprecjacji są przekrojowym porównaniem różnych roczników
w ogłoszeniach z 2021 r., a nie zmianą wartości tego samego auta w czasie. Ceny są
ofertowe, waluta EUR została pominięta, a obserwacje nie są cenami transakcyjnymi.

## 1. Model deprecjacji

Mediany cen dla roczników 2011–2021 znajdują się w `01_deprecjacja_roczniki.csv`.
Przy wyznaczaniu median odcięto skrajny 1% cen z każdego końca rozkładu badanego
segmentu; kolumna `liczba_ofert` w tym pliku podaje liczebność po tym odcięciu.
Pełne wolumeny roczników znajdują się w `04_wolumen_rocznik.csv`. Na logarytmach
median cen roczników z co najmniej 100 ofertami dopasowano prostą
krzywą wykładniczą. Oszacowany przekrojowy spadek mediany wynosi
**15.1% na dodatkowy rok wieku** (R² w skali logarytmicznej:
0.985). Jest to zależność opisowa; nie uwzględnia pełnej historii serwisowej,
stanu, wersji wyposażenia ani inflacji.

## 2. Premie rynkowe

Plik `02_premie_rynkowe.csv` pokazuje mediany reszt cen po benchmarku opartym na wieku,
przebiegu, mocy i pojemności. Premia oznacza różnicę ceny segmentu względem przewidywanej
ceny z cech numerycznych; porównanie nie jest eksperymentem przyczynowym. Segmenty
zawierają co najmniej 100 obserwacji testowych.

Najwyższe skorygowane mediany marek:
- Mercedes-Benz: +11.6%
- Audi: +7.5%
- BMW: +3.1%
- Nissan: +2.3%
- Volkswagen: +1.9%

Najniższe skorygowane mediany marek:
- Citroën: -10.4%
- Opel: -7.2%
- Seat: -6.7%
- Peugeot: -6.2%
- Renault: -5.8%

Model uwzględnia też markę, paliwo, typ nadwozia, napęd i skrzynię biegów.
Udziały ważności obszarów w predykcji znajdują się w `02_waznosc_obszarow.csv`.

## 3. Okazje rynkowe i anomalie

Model Random Forest dopasowano na losowej próbie 30,000 rekordów (podział
trening/test 80/20). Testowy MAE to 11,545 PLN, RMSE
21,704 PLN, R² 0.850; szczegóły i benchmark
numeryczny są w `03_jakosc_modelu.csv`.
Metryki błędu liczone są na centralnym zakresie cen (1.–99. percentyl); odstające
oferty oceniano osobno.

Plik `03_okazje_i_anomalie.csv` zawiera testowe oferty w skrajnych 2% reszt, które
równocześnie są co najmniej 30% tańsze lub 60% droższe od benchmarku wieku i parametrów
technicznych. Oznaczenie „potencjalna okazja” jest wskazówką do sprawdzenia ogłoszenia,
nie rekomendacją zakupu. Liczby flag: {"Potencjalna okazja — cena znacznie poniżej benchmarku": 120, "Cena znacznie powyżej benchmarku — do weryfikacji": 98}.
Model jest ogólnorynkowy i nie zastępuje porównania identycznych wersji wyposażenia.

## 4. Profil wolumenowy rynku

Najliczniejsze marki w badanym zbiorze:
- BMW: 8,554 ofert (8.5%)
- Ford: 8,410 ofert (8.3%)
- Opel: 7,983 ofert (7.9%)
- Volkswagen: 7,954 ofert (7.9%)
- Audi: 7,392 ofert (7.3%)

Najliczniejsze paliwo: **Diesel**. Największy rozpoznany wolumen wojewódzki:
**Mazowieckie** (14,465 ofert).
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

Analiza użyła 23,562 rekordów treningowych i
6,000 testowych. Czas wykonania: 12.8 s.
