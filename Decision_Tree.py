import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

iris = load_iris()
X = pd.DataFrame(iris.data, columns=iris.feature_names)
y = iris.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

tree = DecisionTreeClassifier(max_depth=3, random_state=42)
tree.fit(X_train, y_train)
y_pred_tree = tree.predict(X_test)
acc_tree = accuracy_score(y_test, y_pred_tree)

plt.figure(figsize=(12,8))
plot_tree(tree, feature_names=iris.feature_names, class_names=iris.target_names, filled=True, rounded=True)
plt.title("Decision Tree - Iris Dataset")
plt.show()

param_grid = {
    'max_depth': [3,5,7,10,None],
    'min_samples_split': [2,5,10],
    'min_samples_leaf': [1,2,4]
}

grid = GridSearchCV(DecisionTreeClassifier(random_state=42), param_grid, cv=5, scoring='accuracy', n_jobs=-1)
grid.fit(X_train, y_train)
best_tree = grid.best_estimator_
best_pred = best_tree.predict(X_test)
best_acc = accuracy_score(y_test, best_pred)

rf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)
acc_rf = accuracy_score(y_test, y_pred_rf)

feature_importance_tree = pd.DataFrame({
    'feature': iris.feature_names,
    'importance': tree.feature_importances_
}).sort_values('importance', ascending=False)

feature_importance_rf = pd.DataFrame({
    'feature': iris.feature_names,
    'importance': rf.feature_importances_
}).sort_values('importance', ascending=False)

models = {'Decision Tree': acc_tree, 'Best Tree (GridSearchCV)': best_acc, 'Random Forest': acc_rf}
for m, a in models.items():
    print(f"{m}: {a:.3f}")

plt.figure(figsize=(10,4))
plt.subplot(1,2,1)
sns.barplot(x='importance', y='feature', data=feature_importance_tree)
plt.title("Decision Tree Feature Importance")
plt.subplot(1,2,2)
sns.barplot(x='importance', y='feature', data=feature_importance_rf)
plt.title("Random Forest Feature Importance")
plt.tight_layout()
plt.show()

print("Classification Report - Decision Tree")
print(classification_report(y_test, y_pred_tree, target_names=iris.target_names))
print("Classification Report - Random Forest")
print(classification_report(y_test, y_pred_rf, target_names=iris.target_names))
