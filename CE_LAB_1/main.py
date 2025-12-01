import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp


def jacobian(delta, gamma):
    return np.array([[0, 1], [-gamma, -2 * delta]])


def stability_type(delta, gamma):
    J = jacobian(delta, gamma)
    eigvals, eigvecs = np.linalg.eig(J)
    l1, l2 = eigvals

    if np.iscomplex(l1):
        if np.real(l1) == 0:
            stype = "Центр"
            color = "green"
        elif np.real(l1) < 0:
            stype = "Устойчивый фокус"
            color = "blue"
        else:
            stype = "Неустойчивый фокус"
            color = "red"
    else:
        if l1 < 0 and l2 < 0:
            stype = "Устойчивый узел"
            color = "blue"
        elif l1 > 0 and l2 > 0:
            stype = "Неустойчивый узел"
            color = "red"
        elif l1 * l2 < 0:
            stype = "Седло"
            color = "red"
        else:
            stype = "Вырожденный случай"
            color = "green"

    return {
        "λ1": l1,
        "λ2": l2,
        "векторы": eigvecs,
        "тип": stype,
        "цвет": color
    }


def system(delta, gamma):
    def rhs(t, X):
        x, y = X
        return [y, -2 * delta * y - gamma * x]
    return rhs


def eq_quiver(rhs, limits, N=20):
    xlims, ylims = limits
    xs = np.linspace(xlims[0], xlims[1], N)
    ys = np.linspace(ylims[0], ylims[1], N)
    U, V = np.zeros((N, N)), np.zeros((N, N))

    for i, y in enumerate(ys):
        for j, x in enumerate(xs):
            dxdt, dydt = rhs(0, [x, y])
            U[i, j], V[i, j] = dxdt, dydt
    return xs, ys, U, V


def plot_phase(delta, gamma, limits=(-3, 3, -3, 3)):
    rhs = system(delta, gamma)
    xs, ys, U, V = eq_quiver(rhs, [(limits[0], limits[1]), (limits[2], limits[3])])

    info = stability_type(delta, gamma)

    plt.figure(figsize=(6, 6))
    plt.title(f"Фазовый портрет: δ={delta}, γ={gamma}\nТип: {info['тип']}")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.xlim(limits[0], limits[1])
    plt.ylim(limits[2], limits[3])
    plt.grid(True, alpha=0.3)

    plt.quiver(xs, ys, U, V, color="gray", alpha=0.6)

    is_node = "узел" in info["тип"].lower()
    is_saddle = "Седло" in info["тип"]

    if is_saddle:
        t_max = 8
        initial_conditions = [
            (1, 0.3), (0.3, 1), (-1, 0.3), (-0.3, 1),
            (1, -0.3), (0.3, -1), (-1, -0.3), (-0.3, -1)
        ]
    elif is_node:
        t_max = 200
        initial_conditions = [
            (1, 1), (-1, -1), (-1, 1), (1, -1),
            (2, 1), (-2, 1), (2, -1), (-2, -1)
        ]
    else:
        t_max = 50
        initial_conditions = [(1, 0), (0, 1), (1, 1), (-1, 0), (0, -1)]

    for (x0, y0) in initial_conditions:
        sol = solve_ivp(rhs, [0, t_max], [x0, y0], max_step=0.05, method='RK45')
        if len(sol.y[0]) > 5:
            plt.plot(sol.y[0], sol.y[1], "green", lw=1.5, alpha=0.8)

        sol = solve_ivp(rhs, [0, -t_max], [x0, y0], max_step=0.05, method='RK45')
        if len(sol.y[0]) > 5:
            plt.plot(sol.y[0], sol.y[1], "green", lw=1.5, alpha=0.8)

    plt.scatter(0, 0, color=info["цвет"], s=80, label=info["тип"], zorder=10)

    eigvecs = info["векторы"]
    eigvals = [info["λ1"], info["λ2"]]

    if is_saddle:
        arrow_length = 2.5
        for i in range(2):
            v = eigvecs[:, i]
            v_norm = v / np.linalg.norm(v)

            if np.real(eigvals[i]) < 0:
                color = 'blue'
                plt.plot([arrow_length * v_norm[0], 0], [arrow_length * v_norm[1], 0],
                         color=color, lw=1.5, zorder=5)
                plt.plot([-arrow_length * v_norm[0], 0], [-arrow_length * v_norm[1], 0],
                         color=color, lw=1.5, zorder=5)
                plt.arrow(arrow_length * v_norm[0] * 0.9, arrow_length * v_norm[1] * 0.9,
                          -arrow_length * v_norm[0] * 0.08, -arrow_length * v_norm[1] * 0.08,
                          head_width=0.2, head_length=0.15, fc=color, ec=color, lw=0, zorder=6)
                plt.arrow(-arrow_length * v_norm[0] * 0.9, -arrow_length * v_norm[1] * 0.9,
                          arrow_length * v_norm[0] * 0.08, arrow_length * v_norm[1] * 0.08,
                          head_width=0.2, head_length=0.15, fc=color, ec=color, lw=0, zorder=6)
            else:
                color = 'red'
                plt.plot([0, arrow_length * v_norm[0]], [0, arrow_length * v_norm[1]],
                         color=color, lw=1.5, zorder=5)
                plt.plot([0, -arrow_length * v_norm[0]], [0, -arrow_length * v_norm[1]],
                         color=color, lw=1.5, zorder=5)
                plt.arrow(arrow_length * v_norm[0] * 0.9, arrow_length * v_norm[1] * 0.9,
                          arrow_length * v_norm[0] * 0.08, arrow_length * v_norm[1] * 0.08,
                          head_width=0.2, head_length=0.15, fc=color, ec=color, lw=0, zorder=6)
                plt.arrow(-arrow_length * v_norm[0] * 0.9, -arrow_length * v_norm[1] * 0.9,
                          -arrow_length * v_norm[0] * 0.08, -arrow_length * v_norm[1] * 0.08,
                          head_width=0.2, head_length=0.15, fc=color, ec=color, lw=0, zorder=6)

    elif is_node:
        arrow_length = 3.0
        is_unstable = "Неустойчивый" in info["тип"]

        for i in range(2):
            v = eigvecs[:, i]
            v_norm = v / np.linalg.norm(v)

            if is_unstable:
                color = 'red'
                plt.plot([0, arrow_length * v_norm[0]], [0, arrow_length * v_norm[1]],
                         color=color, lw=1.5, zorder=5)
                plt.plot([0, -arrow_length * v_norm[0]], [0, -arrow_length * v_norm[1]],
                         color=color, lw=1.5, zorder=5)
                plt.arrow(arrow_length * v_norm[0] * 0.9, arrow_length * v_norm[1] * 0.9,
                          arrow_length * v_norm[0] * 0.08, arrow_length * v_norm[1] * 0.08,
                          head_width=0.2, head_length=0.15, fc=color, ec=color, lw=0, zorder=6)
                plt.arrow(-arrow_length * v_norm[0] * 0.9, -arrow_length * v_norm[1] * 0.9,
                          -arrow_length * v_norm[0] * 0.08, -arrow_length * v_norm[1] * 0.08,
                          head_width=0.2, head_length=0.15, fc=color, ec=color, lw=0, zorder=6)
            else:
                color = 'blue'
                plt.plot([arrow_length * v_norm[0], 0], [arrow_length * v_norm[1], 0],
                         color=color, lw=1.5, zorder=5)
                plt.plot([-arrow_length * v_norm[0], 0], [-arrow_length * v_norm[1], 0],
                         color=color, lw=1.5, zorder=5)
                plt.arrow(arrow_length * v_norm[0] * 0.9, arrow_length * v_norm[1] * 0.9,
                          -arrow_length * v_norm[0] * 0.08, -arrow_length * v_norm[1] * 0.08,
                          head_width=0.2, head_length=0.15, fc=color, ec=color, lw=0, zorder=6)
                plt.arrow(-arrow_length * v_norm[0] * 0.9, -arrow_length * v_norm[1] * 0.9,
                          arrow_length * v_norm[0] * 0.08, arrow_length * v_norm[1] * 0.08,
                          head_width=0.2, head_length=0.15, fc=color, ec=color, lw=0, zorder=6)

    plt.legend()
    plt.tight_layout()
    plt.show()


cases = [
    (0, 1),
    (0.3, 1),
    (-0.3, 1),
    (1.2, 1),
    (-1.2, 1),
    (0.0, -1.0),
]

for δ, γ in cases:
    plot_phase(δ, γ)