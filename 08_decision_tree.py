"""Decision Tree dla dwóch wariantów cech ze skryptów 04 i 05."""

from sklearn.tree import DecisionTreeClassifier

from eksperyment_klasyfikatorow import SEED, uruchom_eksperyment


if __name__ == "__main__":
    model = DecisionTreeClassifier(random_state=SEED)
    uruchom_eksperyment(model, "Decision Tree")
