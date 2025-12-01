import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
import sympy as sp

# =========================================================
# 1. ОПРЕДЕЛЕНИЕ СИСТЕМЫ С ПАРАМЕТРОМ
# =========================================================

def rhs(t, X, a):
    x, y = X
    return np.array([y, -np.sin(x) + a / 2])


def find_equilibrium_points(x_min, x_max, a):
    x = sp.Symbol('x')
    equation = sp.sin(x) - a / 2

    general_solution = sp.solve(equation, x)

    points = []

    for sol in general_solution:
        base = float(sol.subs('k', 0).evalf())

        k_min = int((x_min - base) / (2 * np.pi)) - 1
        k_max = int((x_max - base) / (2 * np.pi)) + 1

        for k in range(k_min, k_max + 1):
            x_val = base + 2 * np.pi * k
            if x_min <= x_val <= x_max:
                points.append([x_val, 0.0])

    points.sort(key=lambda p: p[0])
    return points


def analyze_equilibrium(point, a):
    x = point[0]

    jacobian = np.array([[0, 1],
                         [-np.cos(x), 0]])

    eigenvalues, eigenvectors = np.linalg.eig(jacobian)
    real_parts = np.real(eigenvalues)

    if np.all(np.abs(real_parts) < 1e-6):
        return 'центр', 'blue', 'o', eigenvalues, eigenvectors
    elif (real_parts[0] < -1e-6 and real_parts[1] > 1e-6) or \
            (real_parts[0] > 1e-6 and real_parts[1] < -1e-6):
        return 'седло', 'red', 'x', eigenvalues, eigenvectors
    else:
        return 'неопределено', 'gray', '.', eigenvalues, eigenvectors


# =========================================================
# 2. ПОСТРОЕНИЕ ФАЗОВОГО ПОРТРЕТА ДЛЯ ЗАДАННОГО a
# =========================================================

def build_phase_portrait(a, x_view, y_view):
    equilibrium_points = find_equilibrium_points(x_view[0], x_view[1], a)

    if len(equilibrium_points) == 0:
        print(f"\nДля a = {a}: точек равновесия нет (|a/2| > 1)")
        return None, None

    centers = []
    saddles = []


    for point in equilibrium_points:
        stability, color, marker, eigenvalues, eigenvectors = analyze_equilibrium(point, a)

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


    # Создаем фигуру
    fig = plt.figure(figsize=(20, 12))
    fig.suptitle(f'Фазовый портрет и временные реализации для a = {a}', fontsize=16)

    # =========================================================
    # ГРАФИК 1: ФАЗОВЫЙ ПОРТРЕТ
    # =========================================================
    ax1 = fig.add_subplot(2, 3, 1)
    ax1.set_title(f'Фазовый портрет (a = {a})')
    ax1.set_xlabel('x')
    ax1.set_ylabel('y')
    ax1.set_xlim(x_view)
    ax1.set_ylim(y_view)
    ax1.grid(True, alpha=0.3)

    # Векторное поле
    nx, ny = 30, 25
    xs = np.linspace(x_view[0], x_view[1], nx)
    ys = np.linspace(y_view[0], y_view[1], ny)

    U_grid = np.zeros((ny, nx))
    V_grid = np.zeros((ny, nx))

    for i, y_val in enumerate(ys):
        for j, x_val in enumerate(xs):
            velocity = rhs(0, [x_val, y_val], a)
            U_grid[i, j] = velocity[0]
            V_grid[i, j] = velocity[1]

    ax1.quiver(xs, ys, U_grid, V_grid, color='gray', alpha=0.4, width=0.002)

    # Отрисовка точек равновесия
    for point_data in centers + saddles:
        coord = point_data['coord']
        ax1.plot(coord[0], coord[1],
                 marker=point_data['marker'],
                 color=point_data['color'],
                 markersize=10, markeredgewidth=2, zorder=10)

    # Сепаратрисы седел
    for saddle in saddles:
        coord = saddle['coord']
        eigenvalues = saddle['eigenvalues']
        eigenvectors = saddle['eigenvectors']

        eps = 1e-4
        t_max = 20

        for i in range(2):
            lam = np.real(eigenvalues[i])
            vec = eigenvectors[:, i]
            vec = vec / np.linalg.norm(vec)

            t_direction = 1 if lam > 0 else -1

            for sign in [-1, 1]:
                start = coord + sign * eps * vec
                sol = solve_ivp(lambda t, X: rhs(t, X, a),
                                [0, t_direction * t_max], start,
                                method='RK45', rtol=1e-10, max_step=0.05)
                ax1.plot(sol.y[0], sol.y[1], 'r--', linewidth=1.0)

    # Финитные траектории
    for center in centers:
        center_x = center['coord'][0]

        for offset in [0.7, 1.2]:
            sol = solve_ivp(lambda t, X: rhs(t, X, a),
                            [0, 25], [center_x + offset, 0],
                            method='RK45', rtol=1e-10, max_step=0.05)
            ax1.plot(sol.y[0], sol.y[1], 'g-', linewidth=1.5)

    # Инфинитные траектории
    if len(centers) > 1 and len(saddles) > 1:
        initial_conditions = [
            [x_view[0] - 0.5, 1.8],
            [centers[min(1, len(centers) - 1)]['coord'][0] - 2.0, 0.6],
        ]

        for init in initial_conditions:
            sol_forward = solve_ivp(lambda t, X: rhs(t, X, a),
                                    [0, 15], init, method='RK45', rtol=1e-10, max_step=0.05)
            sol_backward = solve_ivp(lambda t, X: rhs(t, X, a),
                                     [0, -15], init, method='RK45', rtol=1e-10, max_step=0.05)

            ax1.plot(sol_forward.y[0], sol_forward.y[1], 'orange', linewidth=1.5)
            ax1.plot(sol_backward.y[0], sol_backward.y[1], 'orange', linewidth=1.5)

    # =========================================================
    # ВРЕМЕННЫЕ РЕАЛИЗАЦИИ
    # =========================================================

    # ГРАФИК 2: Состояния равновесия
    ax2 = fig.add_subplot(2, 3, 2)
    ax2.set_title('x(t): Состояния равновесия')
    ax2.set_xlabel('t')
    ax2.set_ylabel('x')
    ax2.grid(True, alpha=0.3)

    t_line = np.linspace(0, 10, 100)
    for point_data in (saddles + centers)[:4]:  # Первые 4 точки
        coord = point_data['coord']
        color = point_data['color']
        style = '-' if point_data['type'] == 'центр' else '--'
        ax2.plot(t_line, [coord[0]] * 100, color=color, linestyle=style, linewidth=1.5)

    # ГРАФИК 3: Финитная траектория
    ax3 = fig.add_subplot(2, 3, 3)
    ax3.set_title('x(t): Финитная траектория')
    ax3.set_xlabel('t')
    ax3.set_ylabel('x')
    ax3.grid(True, alpha=0.3)

    if len(centers) > 0:
        sol = solve_ivp(lambda t, X: rhs(t, X, a),
                        [0, 25], [centers[0]['coord'][0] + 1.0, 0],
                        method='RK45', rtol=1e-10, max_step=0.05)
        ax3.plot(sol.t, sol.y[0], 'g-')

    # ГРАФИК 4: Финитная траектория 2
    ax4 = fig.add_subplot(2, 3, 4)
    ax4.set_title('x(t): Финитная траектория 2')
    ax4.set_xlabel('t')
    ax4.set_ylabel('x')
    ax4.grid(True, alpha=0.3)

    if len(centers) > 1:
        sol = solve_ivp(lambda t, X: rhs(t, X, a),
                        [0, 25], [centers[1]['coord'][0] + 1.0, 0],
                        method='RK45', rtol=1e-10, max_step=0.05)
        ax4.plot(sol.t, sol.y[0], 'g-')

    # ГРАФИК 5: Дважды инфинитная
    ax5 = fig.add_subplot(2, 3, 5)
    ax5.set_title('x(t): Дважды инфинитная')
    ax5.set_xlabel('t')
    ax5.set_ylabel('x')
    ax5.grid(True, alpha=0.3)

    if len(centers) > 0:
        start_x = centers[0]['coord'][0] - 2.5

        sol_forward = solve_ivp(lambda t, X: rhs(t, X, a),
                                [0, 12], [start_x, 0],
                                method='RK45', rtol=1e-10, max_step=0.05)
        sol_backward = solve_ivp(lambda t, X: rhs(t, X, a),
                                 [0, -12], [start_x, 0],
                                 method='RK45', rtol=1e-10, max_step=0.05)

        full_t = np.concatenate((sol_backward.t[::-1], sol_forward.t))
        full_x = np.concatenate((sol_backward.y[0][::-1], sol_forward.y[0]))

        ax5.plot(full_t, full_x, 'orange', linewidth=2)

    # ГРАФИК 6: Дважды лимитационная
    ax6 = fig.add_subplot(2, 3, 6)
    ax6.set_title('x(t): Дважды лимитационная')
    ax6.set_xlabel('t')
    ax6.set_ylabel('x')
    ax6.grid(True, alpha=0.3)

    if len(saddles) > 0:
        saddle = saddles[0]
        coord = saddle['coord']
        eigenvalues = saddle['eigenvalues']
        eigenvectors = saddle['eigenvectors']

        idx = np.argmax(np.real(eigenvalues))
        vec = eigenvectors[:, idx]

        if vec[0] > 0:
            vec = -vec

        start = coord + 1e-4 * vec
        sol = solve_ivp(lambda t, X: rhs(t, X, a),
                        [0, 30], start, method='RK45', rtol=1e-10, max_step=0.05)

        ax6.plot(sol.t, sol.y[0], 'purple', linewidth=1.5)
        ax6.axhline(coord[0], color='gray', linestyle='--')

    plt.tight_layout()

    return fig, (centers, saddles)


# =========================================================
# 3. ЛИМИТАЦИОННО-ИНФИНИТНАЯ ТРАЕКТОРИЯ
# =========================================================

def build_limit_infinite_plot(a, saddle_data):
    """Строит отдельный график лимитационно-инфинитной траектории"""
    if saddle_data is None or len(saddle_data) == 0:
        return None

    saddle = saddle_data[0]
    coord = saddle['coord']
    eigenvalues = saddle['eigenvalues']
    eigenvectors = saddle['eigenvectors']
    saddle_x = coord[0]

    fig = plt.figure(figsize=(10, 6))
    fig.suptitle(f'Лимитационно-инфинитная траектория (a = {a})', fontsize=14)

    ax = fig.add_subplot(1, 1, 1)
    ax.set_xlabel('t')
    ax.set_ylabel('x')
    ax.grid(True, alpha=0.3)

    ax.axhline(saddle_x, color='black', linestyle='--', label='Уровень седла')

    # Находим неустойчивое направление
    idx_unstable = np.argmax(np.real(eigenvalues))
    vec_out = eigenvectors[:, idx_unstable]

    if vec_out[0] > 0:
        vec_out = -vec_out

    vec_out2 = -vec_out

    # Выходящие траектории
    start_out = coord + 1e-4 * vec_out2
    sol_out = solve_ivp(lambda t, X: rhs(t, X, a),
                        [0, 10], start_out, method='RK45', rtol=1e-10, max_step=0.05)
    ax.plot(sol_out.t, sol_out.y[0], 'brown', linewidth=1.5, label='Выходящая')

    # Входящая траектория
    idx_stable = np.argmin(np.real(eigenvalues))
    vec_in = eigenvectors[:, idx_stable]

    if vec_in[0] < 0:
        vec_in = -vec_in

    start_in = coord + 1e-4 * vec_in
    sol_in = solve_ivp(lambda t, X: rhs(t, X, a),
                       [0, -10], start_in, method='RK45', rtol=1e-10, max_step=0.05)
    ax.plot(sol_in.t - 2, sol_in.y[0], 'brown', linestyle='--', linewidth=1.5, label='Входящая')

    ax.legend()
    plt.tight_layout()

    return fig


# =========================================================
# 4. ГЛАВНАЯ ФУНКЦИЯ
# =========================================================

def main():

    x_view = (-2 * np.pi, 4 * np.pi)
    y_view = (-4, 4)


    parameter_values = [0.5, 1.0, 1.5]

    all_figures = []

    for a in parameter_values:
        fig1, equilibria = build_phase_portrait(a, x_view, y_view)

        if fig1 is not None:
            all_figures.append(fig1)

            # Строим лимитационно-инфинитную траекторию
            if equilibria is not None:
                centers, saddles = equilibria
                if len(saddles) > 0:
                    fig2 = build_limit_infinite_plot(a, saddles)
                    if fig2 is not None:
                        all_figures.append(fig2)


    plt.show()


if __name__ == "__main__":
    main()