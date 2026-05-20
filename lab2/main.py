from sklearn.metrics import roc_curve, roc_auc_score
import numpy as np
from perceptron import Perceptron
import matplotlib.pyplot as plt

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split


# Создаем данные

X, y = make_classification(
    n_samples=500,
    n_features=2,
    n_redundant=0,
    n_informative=2,
    n_clusters_per_class=1,
    random_state=42
)

print(X.shape)
print(y.shape)


# Делим данные:
# 70% train
# 30% test

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=42,
    stratify=y
)

print(X_train.shape)
print(X_test.shape)



# Среднее значение признаков
mean = X_train.mean(axis=0)

# Стандартное отклонение
std = X_train.std(axis=0)

X_train = (X_train - mean) / std
X_test = (X_test - mean) / std

plt.figure(figsize=(8, 6))

# Точки класса 0
plt.scatter(
    X_train[y_train == 0][:, 0],
    X_train[y_train == 0][:, 1],
    label='Class 0'
)

# Точки класса 1
plt.scatter(
    X_train[y_train == 1][:, 0],
    X_train[y_train == 1][:, 1],
    label='Class 1'
)

plt.xlabel("Feature 1")
plt.ylabel("Feature 2")

plt.title("Training Data")

plt.legend()
plt.grid(True)

plt.show()


# Создаем модель
model = Perceptron(input_size=2)

# Обучаем модель
losses = model.fit(
    X_train,
    y_train,
    epochs=100,
    lr=0.1
)

# Выводим финальный loss
print("Final loss:", losses[-1])

# График loss

plt.plot(losses)

plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.title("Loss during training")

plt.grid(True)

plt.show()

# Предсказания на train
train_predictions = model.predict(X_train)

# Предсказания на test
test_predictions = model.predict(X_test)

# Accuracy на train
train_accuracy = np.mean(train_predictions == y_train)

# Accuracy на test
test_accuracy = np.mean(test_predictions == y_test)

print("Train accuracy:", train_accuracy)
print("Test accuracy:", test_accuracy)

# =========================
# РАЗДЕЛЯЮЩАЯ ПРЯМАЯ
# =========================

plt.figure(figsize=(8, 6))

# Точки класса 0
plt.scatter(
    X_train[y_train == 0][:, 0],
    X_train[y_train == 0][:, 1],
    label='Class 0'
)

# Точки класса 1
plt.scatter(
    X_train[y_train == 1][:, 0],
    X_train[y_train == 1][:, 1],
    label='Class 1'
)

# Берем минимальный и максимальный x
x_values = np.array([
    X_train[:, 0].min(),
    X_train[:, 0].max()
])

# Формула прямой
y_values = -(model.w[0] * x_values + model.b) / model.w[1]

# Рисуем прямую
plt.plot(x_values, y_values, color='red', label='Decision Boundary')

plt.xlabel("Feature 1")
plt.ylabel("Feature 2")

plt.title("Decision Boundary")

plt.legend()
plt.grid(True)

plt.show()

# Вероятности модели
y_scores = model.forward(X_test)

# ROC данные
fpr, tpr, thresholds = roc_curve(y_test, y_scores)

# ROC-AUC
auc = roc_auc_score(y_test, y_scores)

print("ROC-AUC:", auc)

# График ROC
plt.figure(figsize=(8, 6))

plt.plot(fpr, tpr, label=f'AUC = {auc:.2f}')

# Диагональ случайной модели
plt.plot([0, 1], [0, 1], linestyle='--')

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")

plt.title("ROC Curve")

plt.legend()
plt.grid(True)

plt.show()

# XOR данные
X_xor = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])

y_xor = np.array([0, 1, 1, 0])


# Создаем модель
xor_model = Perceptron(input_size=2)

# Обучение
xor_losses = xor_model.fit(
    X_xor,
    y_xor,
    epochs=1000,
    lr=0.1
)

# Предсказания
xor_predictions = xor_model.predict(X_xor)

# Accuracy
xor_accuracy = np.mean(xor_predictions == y_xor)

print("XOR accuracy:", xor_accuracy)