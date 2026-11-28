import os
import itertools
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

cache_dir = "cache"

names = ["Daisy","Sunflower","Tulip"]


X_train = np.load(os.path.join(cache_dir, "X_train_fpca.npy"))
y_train = np.load(os.path.join(cache_dir, "y_train_fpca.npy"))

X_valid = np.load(os.path.join(cache_dir, "X_valid_fpca.npy"))
y_valid = np.load(os.path.join(cache_dir, "y_valid_fpca.npy"))

results = []


for selected_classes in itertools.combinations(range(5), 3):

    
    train_mask = np.isin(y_train, selected_classes)
    valid_mask = np.isin(y_valid, selected_classes)

    Xtr = X_train[train_mask]
    ytr_original = y_train[train_mask]

    Xva = X_valid[valid_mask]
    yva_original = y_valid[valid_mask]

    
    label_mapping = {original_label: new_label for new_label, original_label in enumerate(selected_classes)}

    ytr = np.array([label_mapping[x] for x in ytr_original])
    yva = np.array([label_mapping[x] for x in yva_original])

    
    model = LogisticRegression(C=0.01,class_weight="balanced",max_iter=3000,random_state=42)

    model.fit(Xtr, ytr)

    predictions = model.predict(Xva)

    accuracy = accuracy_score(yva, predictions)

    macro_f1 = f1_score(
        yva,
        predictions,
        average="macro",
        zero_division=0
    )

    selected_names = [names[i] for i in selected_classes]

    results.append({
        "Classes": " + ".join(selected_names),
        "Accuracy": accuracy,
        "Macro F1": macro_f1,
        "Train Images": len(ytr),
        "Validation Images": len(yva)
    })


df = pd.DataFrame(results)

df = df.sort_values(
    by=["Macro F1", "Accuracy"],
    ascending=False
)

print("\n=ALL 3-CLASS COMBINATIONS: ")
print(df.to_string(index=False))

df.to_csv(
    os.path.join(cache_dir, "class_combinations_results.csv"),
    index=False
)

print("\nResults saved successfully!")