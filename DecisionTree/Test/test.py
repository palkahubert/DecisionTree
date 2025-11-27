import pytest
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from DecisionTree_WineData import decision_tree_calc   # import Twojej funkcji


@pytest.fixture
def data():
    wine = load_wine()
    X_train, X_test, y_train, y_test = train_test_split(
        wine.data, wine.target, test_size=0.2,
        random_state=2024, stratify=wine.target
    )
    return X_train, X_test, y_train, y_test


def test_auc_and_accuracy_match_sklearn(data):

    X_train, X_test, y_train, y_test = data

    # Model z biblioteki sklearn
    model_lib = DecisionTreeClassifier(max_depth=5, random_state=2024)
    model_lib.fit(X_train, y_train)

    y_pred = model_lib.predict(X_test)
    y_pred_proba = model_lib.predict_proba(X_test)

    auc_lib = round(roc_auc_score(y_test, y_pred_proba, multi_class='ovr'), 3)
    acc_lib = round(accuracy_score(y_test, y_pred), 3)

    # Wynik z Twojej funkcji
    auc_func, acc_func, _ = decision_tree_calc(5)

    assert auc_func == auc_lib, "AUC from function does not match sklearn"
    assert acc_func == acc_lib, "Accuracy from function does not match sklearn"

