"""LightGBM dla dwóch wariantów cech ze skryptów 04 i 05."""

from lightgbm import LGBMClassifier

from eksperyment_klasyfikatorow import SEED, uruchom_eksperyment


if __name__ == "__main__":
    model = LGBMClassifier(n_estimators=100, random_state=SEED, n_jobs=4, verbosity=-1)
    uruchom_eksperyment(model, "LightGBM")
