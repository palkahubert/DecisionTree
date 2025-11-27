import matplotlib
matplotlib.use('Agg')

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import roc_auc_score, accuracy_score
import matplotlib.pyplot as plt

wine = load_wine()
X = wine.data
y = wine.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=2024, stratify=y
)

model = DecisionTreeClassifier(random_state=2024)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
y_pred_proba = model.predict_proba(X_test)

auc = round(roc_auc_score(y_test, y_pred_proba, multi_class='ovr'), 3)
acc = round(accuracy_score(y_test, y_pred), 3)

print(f"Base model: Max_depth = {model.tree_.max_depth}; AUC = {auc}; ACC = {acc}")


def decision_tree_calc(max_depth=None):
    model = DecisionTreeClassifier(random_state=2024, max_depth=max_depth)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)

    auc = round(roc_auc_score(y_test, y_pred_proba, multi_class='ovr'), 3)
    acc = round(accuracy_score(y_test, y_pred), 3)

    print(f"Max_depth={model.tree_.max_depth}; AUC={auc}; ACC={acc}")

    return auc, acc, model


depth_dict = {}
for max_depth in range(1, 11):
    auc, acc, _ = decision_tree_calc(max_depth)
    depth_dict[max_depth] = auc


keys = list(depth_dict.keys())
values = list(depth_dict.values())

plt.figure(figsize=(10, 5))
colors = ['gray' if v != max(values) else 'crimson' for v in values]
bars = plt.bar(keys, values, color=colors)

plt.title("Values of AUC based on decision tree depth (Wine dataset)")
plt.xlabel("Max depth")
plt.ylabel("AUC on test (OVR)")
plt.xticks(keys)

for bar, value in zip(bars, values):
    plt.text(bar.get_x() + bar.get_width()/2,
             bar.get_height() + 0.005,
             f'{value:.3f}',
             ha='center')

plt.savefig("auc_plot.png")
plt.clf()

plt.figure(figsize=(20, 10))
plot_tree(model,
          feature_names=wine.feature_names,
          class_names=wine.target_names,
          filled=True,
          rounded=True,
          fontsize=8)
plt.title("Decision Tree for Wine Dataset")
plt.savefig("tree.png")



if __name__ == "__main__":

    print("\n TESTS")

    from sklearn.tree import DecisionTreeClassifier
    from sklearn.metrics import roc_auc_score, accuracy_score

    depth_to_test = 5

    lib_model = DecisionTreeClassifier(max_depth=depth_to_test, random_state=2024)
    lib_model.fit(X_train, y_train)
    y_pred = lib_model.predict(X_test)
    y_pred_proba = lib_model.predict_proba(X_test)

    auc_lib = round(roc_auc_score(y_test, y_pred_proba, multi_class='ovr'), 3)
    acc_lib = round(accuracy_score(y_test, y_pred), 3)

    auc_fun, acc_fun, _ = decision_tree_calc(depth_to_test)

    print(f"Sklearn AUC={auc_lib}, Funkcja AUC={auc_fun}")
    print(f"Sklearn ACC={acc_lib}, Funkcja ACC={acc_fun}")

    assert auc_fun == auc_lib, "Error: AUC != AUC sklearn!"
    assert acc_fun == acc_lib, "Error: ACC != ACC sklearn!"

    print(">>> Test OK!")

