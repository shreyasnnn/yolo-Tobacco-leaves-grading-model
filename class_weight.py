from sklearn.utils.class_weight import compute_class_weight
import numpy as np

def get_class_weights():
    class_names = ["ChengShu-biaozhu", "JiaShu-biaozhu", "QianShu-biaozhu", "ShangShu-biaozhu"]
    class_indices = {name: i for i, name in enumerate(class_names)}

    # Training image counts
    labels = (
        [class_indices["ChengShu-biaozhu"]] * 41 +
        [class_indices["JiaShu-biaozhu"]] * 54 +
        [class_indices["QianShu-biaozhu"]] * 78 +
        [class_indices["ShangShu-biaozhu"]] * 52
    )

    class_weights = compute_class_weight(class_weight='balanced', classes=np.unique(labels), y=labels)
    return {i: w for i, w in enumerate(class_weights)}