import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import joblib

#Шаг 1
digits = load_digits()

#Задание 1
img = digits.images[8]
label = digits.target[8]
print(f'Форма: {img.shape}, метка: {label}')
print(img)
print('Число признаков:', img.ravel().size)

fig, axes = plt.subplots(1, 2, figsize=(8, 4))
for ax, a, title in zip(axes, [img, img], ['Original', 'Copy']):
    ax.imshow(a, cmap='gray', vmin=0, vmax=16)
    ax.set_title(title)
    ax.axis('off')
fig.savefig('pixels_8.png', dpi=150)
plt.close(fig)

#Шаг 2
blur = img.copy()
for row in range(1, 7):
    for col in range(1, 7):
        patch = img[row-1:row+2, col-1:col+2]
        blur[row, col] = patch.mean()

fig, axes = plt.subplots(1, 2, figsize=(8, 4))
for ax, a, title in zip(axes, [img, blur], ['Original', 'Blur']):
    ax.imshow(a, cmap='gray', vmin=0, vmax=16)
    ax.set_title(title)
    ax.axis('off')
fig.savefig('pixels_blur.png', dpi=150)
plt.close(fig)

#Шаг 3
X_train, X_test, y_train, y_test = train_test_split(
    digits.data / 16, digits.target, test_size=0.25,
    stratify=digits.target, random_state=42)
model = MLPClassifier(hidden_layer_sizes=(32,), max_iter=300,
                      random_state=42, early_stopping=True)
model.fit(X_train, y_train)
pred = model.predict(X_test)
print(f'Accuracy: {round(accuracy_score(y_test, pred), 3)}')
print('Матрица:', confusion_matrix(y_test, pred))
joblib.dump(model, 'digits_model.joblib')
restored = joblib.load('digits_model.joblib')
print('Первая цифра:', restored.predict(X_test[:1])[0])

#Задание 2

pred_orig = model.predict((img / 16).reshape(1, -1))[0]

pred_blur = model.predict((blur / 16).reshape(1, -1))[0]
print(f'Прогноз для оригинала: {pred_orig} (истина: {label})')
print(f'Прогноз для размытого: {pred_blur} (истина: {label})')

#Задание 3
wrong = np.flatnonzero(pred != y_test)
fig, axes = plt.subplots(2, 2, figsize=(8, 8))
axes = axes.ravel()
for i in range(4):
    if i < len(wrong):
        idx = wrong[i]
        axes[i].imshow(X_test[idx].reshape(8, 8), cmap='gray', vmin=0, vmax=1)
        axes[i].set_title(f'True: {y_test[idx]}, Pred: {pred[idx]}')
    else:
        axes[i].axis('off')
fig.savefig('errors.png', dpi=150)
plt.close(fig)