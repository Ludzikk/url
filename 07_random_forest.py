"""Random Forest dla dwóch wariantów cech ze skryptów 04 i 05."""

from sklearn.ensemble import RandomForestClassifier

from eksperyment_klasyfikatorow import SEED, uruchom_eksperyment


if __name__ == "__main__":
    model = RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=4)
    uruchom_eksperyment(model, "Random Forest")
