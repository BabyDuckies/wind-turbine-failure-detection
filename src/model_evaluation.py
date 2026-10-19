"""Shared binary-classification metrics and confusion matrices for the working notebooks."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import accuracy_score, recall_score, precision_score, f1_score, confusion_matrix

def model_performance_classification(model, predictors, target):
    """Return accuracy, recall, precision, and F1 for a binary classifier."""
    if isinstance(model, tf.keras.Model):
        pred_raw = np.asarray(model.predict(predictors, verbose=0))
    else:
        pred_raw = np.asarray(model.predict(predictors))

    if np.issubdtype(pred_raw.dtype, np.floating) and not np.all(np.isin(pred_raw, [0.0, 1.0])):
        pred = (pred_raw > 0.5).astype(int)
    else:
        pred = pred_raw
    pred = np.asarray(pred).flatten()
    return pd.DataFrame({
        'Accuracy': [accuracy_score(target, pred)],
        'Recall': [recall_score(target, pred, zero_division=0)],
        'Precision': [precision_score(target, pred, zero_division=0)],
        'F1': [f1_score(target, pred, zero_division=0)],
    })


def plot_confusion_matrix(model, predictors, target, title='Confusion Matrix'):
    """Plot counts and percentages of all observations, including absent classes."""
    if isinstance(model, tf.keras.Model):
        pred_raw = np.asarray(model.predict(predictors, verbose=0))
    else:
        pred_raw = np.asarray(model.predict(predictors))
    if np.issubdtype(pred_raw.dtype, np.floating) and np.any((pred_raw > 0) & (pred_raw < 1)):
        pred = (pred_raw > 0.5).astype(int)
    else:
        pred = pred_raw
    pred = np.asarray(pred).flatten()
    cm = confusion_matrix(target, pred, labels=[0, 1])
    labels = np.asarray([f'{value:.0f}\n{value / cm.sum():.2%}' for value in cm.flatten()]).reshape(2, 2)
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=labels, fmt='', cmap='Blues',
                xticklabels=['0', '1'], yticklabels=['0', '1'])
    plt.title(title)
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.tight_layout()
    plt.show()
