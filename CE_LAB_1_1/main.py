import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
import sympy as sp


# =========================================================
# 1. ОПРЕДЕЛЕНИЕ СИСТЕМЫ
# =========================================================

def rhs(t, X):
    x, y = X
    return np.array([y, -np.sin(x) + 0.5])


def find_equilibrium_points(x_min, x_max):
    x = sp.Symbol('x')
    equation = sp.sin(x) - 0.5

    solutions = sp.solve(equation, x)

    points = []
    for sol in solutions:
        base_val = float(sol.evalf())

        k_range = range(int(x_min / (2 * np.pi)) - 2,
                        int(x_max / (2 * np.pi)) + 2)

        for k in k_range:
            x_val = base_val + 2 * np.pi * k
            if x_min - 1.0 <= x_val <= x_max + 1.0:
                points.append([x_val, 0.0])

    points.sort(key=lambda p: p[0])
    return points


def analyze_equilibrium(point):
    x = point[0]

    # Матрица Якоби для нашей системы
    jacobian = np.array([[0, 1],
                         [-np.cos(x), 0]])

    eigenvalues, eigenvectors = np.linalg.eig(jacobian)

    real_parts = np.real(eigenvalues)

    # Определяем тип
    if np.all(np.abs(real_parts) < 1e-6):
        return 'центр', 'blue', 'o', eigenvalues, eigenvectors
    elif (real_parts[0] < -1e-6 and real_parts[1] > 1e-6) or \
            (real_parts[0] > 1e-6 and real_parts[1] < -1e-6):
        return 'седло', 'red', 'x', eigenvalues, eigenvectors
    else:
        return 'неопределено', 'gray', '.', eigenvalues, eigenvectors


# =========================================================
# 2. ОСНОВНАЯ ПРОГРАММА
# =========================================================

def main():
    x_view = (-2 * np.pi, 4 * np.pi)
    y_view = (-4, 4)

    equilibrium_points = find_equilibrium_points(x_view[0], x_view[1])

    centers = []
    saddles = []

    for point in equilibrium_points:
        stability, color, marker, eigenvalues, eigenvectors = analyze_equilibrium(point)

        point_data = {
            'coord': np.array(point),
            'type': stability,
            'color': color,
            'marker': marker,
            'eigenvalues': eigenvalues,
            'eigenvectors': eigenvectors
        }

        if stability == 'центр':
            centers.append(point_data)
        elif stability == 'седло':
            saddles.append(point_data)


    # Создаем фигуру с графиками
    fig = plt.figure(figsize=(20, 12))

    # =========================================================
    # ГРАФИК 1: ФАЗОВЫЙ ПОРТРЕТ
    # =========================================================
    ax1 = fig.add_subplot(2, 3, 1)
    ax1.set_title('Фазовый портрет системы')
    ax1.set_xlabel('x')
    ax1.set_ylabel('y')
    ax1.set_xlim(x_view)
    ax1.set_ylim(y_view)
    ax1.grid(True, alpha=0.3)

    # 1) Векторное поле
    nx, ny = 30, 25
    xs = np.linspace(x_view[0], x_view[1], nx)
    ys = np.linspace(y_view[0], y_view[1], ny)

    U_grid = np.zeros((ny, nx))
    V_grid = np.zeros((ny, nx))

    for i, y_val in enumerate(ys):
        for j, x_val in enumerate(xs):
            velocity = rhs(0, [x_val, y_val])
            U_grid[i, j] = velocity[0]
            V_grid[i, j] = velocity[1]

    ax1.quiver(xs, ys, U_grid, V_grid, color='gray', alpha=0.4, width=0.002)

    # 2) Отрисовка точек равновесия
    for point_data in centers + saddles:
        coord = point_data['coord']
        ax1.plot(coord[0], coord[1],
                 marker=point_data['marker'],
                 color=point_data['color'],
                 markersize=10, markeredgewidth=2, zorder=10)

    # 3) Сепаратрисы седел (красные пунктиры)
    for saddle in saddles:
        coord = saddle['coord']
        eigenvalues = saddle['eigenvalues']
        eigenvectors = saddle['eigenvectors']

        eps = 1e-4
        t_max = 20

        # Для каждого собственного направления
        for i in range(2):
            lam = np.real(eigenvalues[i])
            vec = eigenvectors[:, i]
            vec = vec / np.linalg.norm(vec)  # Нормируем

            # Направление интегрирования зависит от знака λ
            t_direction = 1 if lam > 0 else -1

            # Интегрируем в обе стороны вдоль вектора
            for sign in [-1, 1]:
                start = coord + sign * eps * vec
                sol = solve_ivp(rhs, [0, t_direction * t_max], start,
                                method='RK45', rtol=1e-10, max_step=0.05)

                ax1.plot(sol.y[0], sol.y[1], 'r--', linewidth=1.0)

    # 4) Финитные траектории
    for center in centers:
        center_x = center['coord'][0]

        for offset in [0.7, 1.2]:
            sol = solve_ivp(rhs, [0, 25], [center_x + offset, 0],
                            method='RK45', rtol=1e-10, max_step=0.05)
            ax1.plot(sol.y[0], sol.y[1], 'g-', linewidth=1.5)

    # 5) Инфинитные траектории
    initial_conditions = [
        [x_view[0] - 0.5, 1.4],
        [centers[1]['coord'][0] - 2.0, 0.6],
        [saddles[-2]['coord'][0] + 1.5, 0.0],
        [saddles[-1]['coord'][0] + 1.5, 0.4]
    ]

    for init in initial_conditions:
        # Интегрируем вперед и назад
        sol_forward = solve_ivp(rhs, [0, 15], init, method='RK45', rtol=1e-10, max_step=0.05)
        sol_backward = solve_ivp(rhs, [0, -15], init, method='RK45', rtol=1e-10, max_step=0.05)

        ax1.plot(sol_forward.y[0], sol_forward.y[1], 'orange', linewidth=1.5)
        ax1.plot(sol_backward.y[0], sol_backward.y[1], 'orange', linewidth=1.5)

    # =========================================================
    # ВРЕМЕННЫЕ РЕАЛИЗАЦИИ x(t)
    # =========================================================

    target_saddle = saddles[1]
    saddle_x = target_saddle['coord'][0]

    # ГРАФИК 2: Состояния равновесия
    ax2 = fig.add_subplot(2, 3, 2)
    ax2.set_title('x(t): Состояния равновесия')
    ax2.set_xlabel('t')
    ax2.grid(True, alpha=0.3)

    t_line = np.linspace(0, 10, 100)
    ax2.plot(t_line, [saddle_x] * 100, 'r--', label='Седло')
    ax2.plot(t_line, [centers[1]['coord'][0]] * 100, 'b-', label='Центр')
    ax2.legend()

    # ГРАФИК 3: Финитная траектория 1
    ax3 = fig.add_subplot(2, 3, 3)
    ax3.set_title('x(t): Финитная 1')
    ax3.set_xlabel('t')
    ax3.grid(True, alpha=0.3)

    sol = solve_ivp(rhs, [0, 25], [centers[1]['coord'][0] + 1.0, 0],
                    method='RK45', rtol=1e-10, max_step=0.05)
    ax3.plot(sol.t, sol.y[0], 'g-')

    # ГРАФИК 4: Финитная траектория 2
    ax4 = fig.add_subplot(2, 3, 4)
    ax4.set_title('x(t): Финитная 2')
    ax4.set_xlabel('t')
    ax4.grid(True, alpha=0.3)

    sol = solve_ivp(rhs, [0, 25], [centers[2]['coord'][0] + 1.0, 0],
                    method='RK45', rtol=1e-10, max_step=0.05)
    ax4.plot(sol.t, sol.y[0], 'g-')

    # ГРАФИК 5: Дважды инфинитная траектория
    ax5 = fig.add_subplot(2, 3, 5)
    ax5.set_title('x(t): Дважды инфинитная')
    ax5.set_xlabel('t')
    ax5.set_ylabel('x')
    ax5.grid(True, alpha=0.3)

    start_x = centers[1]['coord'][0] - 2.5

    # Интегрируем вперед и назад от начальной точки
    sol_forward = solve_ivp(rhs, [0, 12], [start_x, 0],
                            method='RK45', rtol=1e-10, max_step=0.05)
    sol_backward = solve_ivp(rhs, [0, -12], [start_x, 0],
                             method='RK45', rtol=1e-10, max_step=0.05)

    # Склеиваем траектории
    full_t = np.concatenate((sol_backward.t[::-1], sol_forward.t))
    full_x = np.concatenate((sol_backward.y[0][::-1], sol_forward.y[0]))

    ax5.plot(full_t, full_x, 'orange', linewidth=2)
    ax5.axhline(saddle_x, color='gray', linestyle='--', alpha=0.5)

    # ГРАФИК 6: Дважды лимитационная траектория
    ax6 = fig.add_subplot(2, 3, 6)
    ax6.set_title('x(t): Дважды лимитационная')
    ax6.set_xlabel('t')
    ax6.grid(True, alpha=0.3)

    coord = target_saddle['coord']
    eigenvalues = target_saddle['eigenvalues']
    eigenvectors = target_saddle['eigenvectors']

    # Находим неустойчивое направление (λ > 0)
    idx = np.argmax(np.real(eigenvalues))
    vec = eigenvectors[:, idx]

    if vec[0] > 0:
        vec = -vec

    start = coord + 1e-4 * vec
    sol = solve_ivp(rhs, [0, 30], start, method='RK45', rtol=1e-10, max_step=0.05)

    ax6.plot(sol.t, sol.y[0], 'black', linewidth=1.5)
    ax6.axhline(saddle_x, color='gray', linestyle='--')

    plt.tight_layout()
    plt.show()

    # Лимитационно-инфинитная траектория
    fig2 = plt.figure(figsize=(10, 6))
    ax7 = fig2.add_subplot(1, 1, 1)
    ax7.set_title('Лимитационно-инфинитная траектория')
    ax7.set_xlabel('t')
    ax7.set_ylabel('x')
    ax7.grid(True, alpha=0.3)

    ax7.axhline(saddle_x, color='black', linestyle='--', label='Уровень седла')

    # Выходящая траектория (вправо)
    vec_out = -vec
    start_out = coord + 1e-4 * vec_out
    sol_out = solve_ivp(rhs, [0, 10], start_out, method='RK45', rtol=1e-10, max_step=0.05)
    ax7.plot(sol_out.t, sol_out.y[0], 'k-', linewidth=1.5)

    # Входящая траектория (слева)
    idx_stable = np.argmin(np.real(eigenvalues))
    vec_in = eigenvectors[:, idx_stable]

    if vec_in[0] < 0:
        vec_in = -vec_in

    start_in = coord + 1e-4 * vec_in
    sol_in = solve_ivp(rhs, [0, -10], start_in, method='RK45', rtol=1e-10, max_step=0.05)
    ax7.plot(sol_in.t - 2, sol_in.y[0], 'k-', linewidth=1.5)


    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()