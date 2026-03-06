from sklearn.metrics import confusion_matrix


def confusion_matrix_metric(prediction, label):
    assert len(prediction) == len(label)
    cm = confusion_matrix([1 if l == 1 else 0 for l in label], [1 if p == 1 else 0 for p in prediction])
    tn, fp, fn, tp = cm.ravel()

    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0

    return fpr, recall, precision
