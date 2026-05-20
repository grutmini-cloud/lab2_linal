import numpy as np


class Perceptron:

    # Конструктор
    def __init__(self, input_size):

        # Случайные веса
        self.w = np.random.randn(input_size) * 0.01

        # Смещение
        self.b = 0


    # Функция sigmoid
    def sigmoid(self, z):

        return 1 / (1 + np.exp(-z))


    # Forward propagation
    def forward(self, X):

        z = np.dot(X, self.w) + self.b

        y_pred = self.sigmoid(z)

        return y_pred

    # Функция ошибки
    def compute_loss(self, y_true, y_pred):

        # Защита от log(0)
        epsilon = 1e-15

        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)

        loss = -np.mean(
            y_true * np.log(y_pred) +
            (1 - y_true) * np.log(1 - y_pred)
        )

        return loss

    # Обучение модели
    def fit(self, X, y, epochs=100, lr=0.1):

        # Сохраняем loss
        losses = []

        # Количество объектов
        n = len(X)

        for epoch in range(epochs):

            # Предсказания
            y_pred = self.forward(X)

            # Ошибка
            loss = self.compute_loss(y, y_pred)

            losses.append(loss)

            # Градиенты
            dw = (1 / n) * np.dot(X.T, (y_pred - y))

            db = (1 / n) * np.sum(y_pred - y)

            # Обновление весов
            self.w = self.w - lr * dw

            self.b = self.b - lr * db

        return losses

    # Предсказание классов
    def predict(self, X):

        # Вероятности
        y_pred = self.forward(X)

        # Если > 0.5 -> 1, иначе 0
        classes = (y_pred >= 0.5).astype(int)

        return classes