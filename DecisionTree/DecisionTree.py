from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import roc_auc_score
import matplotlib.pyplot as plt

X, y = make_classification(n_samples=1000,
                           n_features=10,
                           n_classes=2,
                           weights=[0.5,0.5],
                           random_state=2024)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=2024)

model = DecisionTreeClassifier(random_state=2024)

model.get_params()

model.fit(X_train, y_train)

y_pred_proba = model.predict_proba(X_test)[:,1]
auc = round(roc_auc_score(y_test,y_pred_proba),3)
print(f"Max_depth={model.tree_.max_depth}; AUC:{auc}")

def decision_tree_calc(max_depth=None):
    model = DecisionTreeClassifier(random_state=2024,
                                   max_depth=max_depth)
    model.fit(X_train, y_train)

    y_pred_proba = model.predict_proba(X_test)[:,1]
    auc = round(roc_auc_score(y_test,y_pred_proba),3)
    print(f"Max_depth={model.tree_.max_depth};Auc: {auc}")

    return auc, model
depth_dict = {}
for max_depth in range(1,11):
    auc,model = decision_tree_calc(max_depth=max_depth)
    depth_dict[max_depth] = auc

keys = list(depth_dict.keys())
values = list(depth_dict.values())

plt.figure(figsize=(10,5))

colors = ['gray' if v != max(values) else 'crimson' for v in values]

bars = plt.bar(keys,values,color=colors)

for bar, value in zip(bars,values):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height()+0.005, f'{value:.3f}', ha='center', va='bottom')

plt.title("Values of AUC based on decision tree depth")
plt.xlabel("Max depth")
plt.ylabel("AUC on test")

plt.xticks(keys)

plt.show()