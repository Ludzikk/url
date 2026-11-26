"""Podział PhiUSIIL 80/20 z równowagą klas 50/50 i bez wspólnych domen."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

BASE = Path(__file__).resolve().parent
INPUT = BASE / 'data' / 'phiusiil_10000.csv'
OUTPUT = BASE / 'split'
SEED = 42
TRAIN_TO_TEST_RATIO = 4

def main():
    df = pd.read_csv(INPUT)
    required = {'Domain', 'label'}
    if not required.issubset(df.columns):
        raise ValueError(f'Brakuje kolumn: {sorted(required - set(df.columns))}')
    if df[['Domain', 'label']].isna().any().any():
        raise ValueError('W kolumnie Domain lub label są braki danych.')
    if set(df['label']) != {0, 1}:
        raise ValueError('Kolumna label musi zawierać obie klasy: 0 i 1.')

    # Normalizacja służy TYLKO do wyznaczenia grup, nie modyfikuje oryginalnych danych.
    groups = df['Domain'].astype(str).str.strip().str.lower().str.rstrip('.')
    labels = df['label'].to_numpy(dtype=int)
    total_counts = np.bincount(labels, minlength=2)
    max_test_per_label = total_counts.min() // (TRAIN_TO_TEST_RATIO + 1)
    splitter = GroupShuffleSplit(
        n_splits=150, test_size=1 / (TRAIN_TO_TEST_RATIO + 1), random_state=SEED
    )

    # Wybieramy podział domen, który pozwala zachować jak najwięcej wierszy.
    test_per_label = 0
    for train_idx, test_idx in splitter.split(df, labels, groups):
        test_counts = np.bincount(labels[test_idx], minlength=2)
        train_counts = total_counts - test_counts
        candidate_size = min(test_counts.min(), train_counts.min() // TRAIN_TO_TEST_RATIO)
        if candidate_size > test_per_label:
            test_per_label = candidate_size
            best_train_idx, best_test_idx = train_idx, test_idx
            if test_per_label == max_test_per_label:
                break

    if test_per_label == 0:
        raise ValueError('Nie znaleziono podziału 80/20 z obiema klasami w obu zbiorach.')

    train = df.iloc[best_train_idx].groupby('label').sample(
        n=int(TRAIN_TO_TEST_RATIO * test_per_label), random_state=SEED
    ).sort_index()
    test = df.iloc[best_test_idx].groupby('label').sample(
        n=int(test_per_label), random_state=SEED
    ).sort_index()

    train_groups = set(groups.loc[train.index])
    test_groups = set(groups.loc[test.index])
    overlap = train_groups & test_groups
    if overlap:
        raise AssertionError(f'BŁĄD: {len(overlap)} domen występuje w obu zbiorach!')

    OUTPUT.mkdir(parents=True, exist_ok=True)
    train.to_csv(OUTPUT / 'train_80.csv', index=False, encoding='utf-8-sig')
    test.to_csv(OUTPUT / 'test_20.csv', index=False, encoding='utf-8-sig')
    print(f'Trening: {len(train)} rekordów | rozkład klas: {train.label.value_counts().to_dict()}')
    print(f'Test: {len(test)} rekordów | rozkład klas: {test.label.value_counts().to_dict()}')
    print(f'Wspólne domeny: {len(overlap)}')
    print(f'Zapisano: {OUTPUT / "train_80.csv"} oraz {OUTPUT / "test_20.csv"}')

if __name__ == '__main__':
    main()
