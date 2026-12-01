"""Przygotowanie cech i zapis wyników dla skryptów klasyfikatorów."""

from importlib import import_module
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Font
from scipy.sparse import csr_matrix, hstack
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

eksperyment_05 = import_module("05_cechy_leksykalne_tfidf")
SEED = eksperyment_05.SEED
CECHY = eksperyment_05.CECHY
SKOROSZYT = Path(__file__).resolve().with_name("wyniki1.xlsx")
METRYKI = ("Accuracy", "Precision", "Recall", "F1-score", "FP", "FN")


def przygotuj_cechy(train, test):
    # Identyczne ustawienia jak w 04 i 05. Oba słowniki uczymy na treningu.
    parametry = dict(analyzer="char", ngram_range=(3, 5), lowercase=True, sublinear_tf=True)
    domena = TfidfVectorizer(**parametry)
    sciezka = TfidfVectorizer(**parametry)
    domena_train = domena.fit_transform(train["Domain"].astype(str))
    domena_test = domena.transform(test["Domain"].astype(str))
    sciezka_train = sciezka.fit_transform(train["URL"].map(eksperyment_05.sciezka_parametry))
    sciezka_test = sciezka.transform(test["URL"].map(eksperyment_05.sciezka_parametry))
    tekst_train = hstack([domena_train, sciezka_train], format="csr")
    tekst_test = hstack([domena_test, sciezka_test], format="csr")

    # Zachowujemy standaryzację 19 cech ze skryptu 05.
    scaler = StandardScaler()
    liczby_train = scaler.fit_transform(train[CECHY].apply(pd.to_numeric, errors="raise"))
    liczby_test = scaler.transform(test[CECHY].apply(pd.to_numeric, errors="raise"))
    pelne_train = hstack([tekst_train, csr_matrix(liczby_train)], format="csr")
    pelne_test = hstack([tekst_test, csr_matrix(liczby_test)], format="csr")

    return (
        ("TFIDF_domena_sciezka_parametry", tekst_train, tekst_test),
        ("TFIDF_plus_wszystkie_19_cech", pelne_train, pelne_test),
    )


def zapisz_wyniki(plik, zakladka, wyniki):
    # Równoległe uruchomienie nie może nadpisać zapisu innego skryptu.
    katalog_roboczy = plik.with_name(f".{plik.name}.lock")
    try:
        katalog_roboczy.mkdir()
    except FileExistsError as blad:
        raise RuntimeError(f"Zapis pliku {plik.name} jest zajęty. Ponów uruchomienie.") from blad

    kopia = katalog_roboczy / plik.name
    try:
        skoroszyt = load_workbook(plik)
        try:
            if zakladka in skoroszyt.sheetnames:
                arkusz = skoroszyt[zakladka]
            else:
                arkusz = skoroszyt.create_sheet(zakladka)

            for nr_kolumny, naglowek in enumerate(("Eksperyment", *METRYKI), start=1):
                arkusz.cell(1, nr_kolumny, naglowek).font = Font(bold=True)
            arkusz.column_dimensions["A"].width = 40
            for nr_wiersza, wynik in enumerate(wyniki, start=2):
                arkusz.cell(nr_wiersza, 1, wynik["Eksperyment"])
                for nr_kolumny, metryka in enumerate(METRYKI, start=2):
                    procent = nr_kolumny <= 5
                    wartosc = wynik[metryka] / 100 if procent else wynik[metryka]
                    arkusz.cell(nr_wiersza, nr_kolumny, wartosc).number_format = "0.00%" if procent else "0"
            skoroszyt.save(kopia)
        finally:
            skoroszyt.close()

        # Podmieniamy plik dopiero po zapisaniu całego skoroszytu.
        kopia.replace(plik)
    finally:
        kopia.unlink(missing_ok=True)
        katalog_roboczy.rmdir()


def uruchom_eksperyment(model, zakladka):
    train = pd.read_csv(eksperyment_05.TRAIN_FILE)
    test = pd.read_csv(eksperyment_05.TEST_FILE)
    wymagane = {"URL", "Domain", "label", *CECHY}
    for nazwa, dane in [("train", train), ("test", test)]:
        brakujace = wymagane - set(dane.columns)
        if brakujace:
            raise ValueError(f"Brak kolumn w {nazwa}: {sorted(brakujace)}")
        if dane[list(wymagane)].isna().any().any():
            raise ValueError(f"Brak wartości w wymaganych kolumnach w {nazwa}.")
        if set(dane["label"]) != {0, 1}:
            raise ValueError(f"Zbiór {nazwa} musi zawierać obie etykiety, 0 i 1.")

    if eksperyment_05.normalizuj_domeny(train) & eksperyment_05.normalizuj_domeny(test):
        raise ValueError("Wspólne domeny w treningu i teście.")

    # Oryginalna etykieta 0 oznacza phishing, czyli klasę pozytywną w metrykach.
    y_train = (train["label"] == 0).astype(int)
    y_test = (test["label"] == 0).astype(int)
    wyniki = []
    print(f"{zakladka} | trening: {len(train)} | test: {len(test)}", flush=True)
    for nazwa, X_train, X_test in przygotuj_cechy(train, test):
        print(f"Uczenie: {nazwa}", flush=True)
        klasyfikator = clone(model)
        klasyfikator.fit(X_train, y_train)
        wynik = eksperyment_05.policz_metryki(y_test, klasyfikator.predict(X_test), nazwa)
        eksperyment_05.pokaz_tabele(wynik)
        wyniki.append(wynik)

    zapisz_wyniki(SKOROSZYT, zakladka, wyniki)
    print(f"Zapisano {SKOROSZYT.name}, zakładka {zakladka}", flush=True)
