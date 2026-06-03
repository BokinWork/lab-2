# -*- coding: utf-8 -*-
"""
Лабораторная работа №2. Метод итераций. Метод Ньютона. Вариант 1.
Решение системы линейных уравнений методом простой итерации
и системы нелинейных уравнений методом Ньютона.
"""
import numpy as np
import matplotlib.pyplot as plt

# ============ Задача 1. Метод простой итерации для СЛАУ ============
# Исходная система (вариант 1)
A = np.array([
    [0.68, 0.23, -0.41, 0.06],
    [0.18, 0.12, -1.33, 0.00],
    [0.12, 0.32, -1.05, 0.67],
    [0.05, -0.11, 0.09, -1.12],
])
b = np.array([0.67, 0.88, 0.18, -1.44])

# Исходная матрица не обладает диагональным преобладанием,
# поэтому строим эквивалентную систему линейными комбинациями уравнений.
R1, R2, R3, R4 = A[0], A[1], A[2], A[3]
b1, b2, b3, b4 = b

# Уравнение для x1: исключаем x3 из R1 при помощи R2
k1 = R1[2] / R2[2]
E1, bE1 = R1 - k1 * R2, b1 - k1 * b2
# Уравнение для x3: берём R2 (преобладание по x3)
E3, bE3 = R2.copy(), b2
# Уравнение для x4: берём R4 (преобладание по x4)
E4, bE4 = R4.copy(), b4
# Уравнение для x2: из R3 исключаем x3 (через R2) и x4 (через R4)
m = R3[2] / R2[2]
T, bT = R3 - m * R2, b3 - m * b2
n = T[3] / R4[3]
E2, bE2 = T - n * R4, bT - n * b4

# Преобразованная система (с округлением коэффициентов до 4 знаков)
M = np.round(np.array([E1, E2, E3, E4]), 4)
bM = np.round(np.array([bE1, bE2, bE3, bE4]), 4)

n_eq = 4
# Приведение к виду x = B x + c
B = np.zeros((n_eq, n_eq))
c = np.zeros(n_eq)
for i in range(n_eq):
    for j in range(n_eq):
        if i != j:
            B[i, j] = -M[i, j] / M[i, i]
    c[i] = bM[i] / M[i, i]

norm_inf = np.abs(B).sum(axis=1).max()

# Итерационный процесс
eps = 1e-4
x = np.zeros(n_eq)
history = [x.copy()]
while True:
    x_new = B @ x + c
    if np.abs(x_new - x).max() < eps:
        x = x_new
        history.append(x.copy())
        break
    x = x_new
    history.append(x.copy())

print("Задача 1")
print("Преобразованная матрица M=\n", M)
print("Правая часть bM=", bM)
print("||B||_inf =", round(norm_inf, 4))
print("Число итераций:", len(history) - 1)
print("Решение СЛАУ:", np.round(x, 5))

# ============ Задача 2. Метод Ньютона для нелинейной системы ============
# sin(x) + 2y = 2
# x + cos(y - 1) = 0.7
def F(v):
    x, y = v
    return np.array([np.sin(x) + 2 * y - 2,
                     x + np.cos(y - 1) - 0.7])

def J(v):
    x, y = v
    return np.array([[np.cos(x), 2.0],
                     [1.0, -np.sin(y - 1)]])

eps2 = 1e-4
v = np.array([0.5, 0.7])     # начальное приближение из графика
newton_hist = [v.copy()]
while True:
    dv = np.linalg.solve(J(v), -F(v))
    v_new = v + dv
    newton_hist.append(v_new.copy())
    if np.abs(dv).max() < eps2:
        v = v_new
        break
    v = v_new

print("\nЗадача 2")
print("Число итераций:", len(newton_hist) - 1)
print("Решение системы: x=%.5f, y=%.5f" % (v[0], v[1]))
print("Невязка:", np.round(F(v), 8))

# ============ Графики ============
# График для метода Ньютона: линии уровня двух уравнений
xx = np.linspace(-1, 2.5, 400)
yy = np.linspace(-0.5, 2.0, 400)
X, Y = np.meshgrid(xx, yy)
plt.figure(figsize=(7, 5))
plt.contour(X, Y, np.sin(X) + 2 * Y - 2, levels=[0], colors='tab:blue')
plt.contour(X, Y, X + np.cos(Y - 1) - 0.7, levels=[0], colors='tab:orange')
plt.plot([], [], color='tab:blue', label=r'$\sin x + 2y - 2 = 0$')
plt.plot([], [], color='tab:orange', label=r'$x + \cos(y-1) - 0.7 = 0$')
plt.plot(v[0], v[1], 'ko', ms=6)
plt.annotate('(%.3f, %.3f)' % (v[0], v[1]), (v[0], v[1]),
             textcoords='offset points', xytext=(8, 8))
plt.xlabel('x'); plt.ylabel('y')
plt.title('Задача 2: графическое отделение корня')
plt.legend(); plt.grid(True)
plt.tight_layout()
plt.savefig('fig_newton.png', dpi=150)
plt.close()
print("\nГрафик сохранён: fig_newton.png")

# ---- печать таблиц итераций для отчёта ----
print("\n=== ТАБЛИЦА Задача1 (Jacobi) ===")
for i, xv in enumerate(history):
    print("%d | %s" % (i, " ".join("%9.5f" % t for t in xv)))
print("\n=== ТАБЛИЦА Задача2 (Newton) ===")
for i, vv in enumerate(newton_hist):
    print("%d | x=%9.6f y=%9.6f" % (i, vv[0], vv[1]))
