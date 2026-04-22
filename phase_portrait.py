#!/usr/bin/env python3
"""
Фазовый портрет динамической системы второго порядка

Система: dξ/dτ = η
         dη/dτ = φ₂(ξ, η, ρ)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 НАСТРОЙКА — меняйте только этот блок
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

# Правая часть φ₂ через переменные: xi, eta, rho
# Примеры вариантов:
#   Вариант 16:  "rho*eta + xi**2 + xi"
#   Вариант 13:  "rho*eta - xi**2 - xi"
#   Вариант 1:   "-sin(xi)"
#   Вариант 7:   "cos(xi)"
PHI2_EXPR = "rho*eta - xi**2 - xi"

# Значения параметра ρ (4 штуки: малое отриц., большое отриц., малое полож., большое полож.)
# Если ρ не входит в уравнение — оставьте как есть, они будут проигнорированы
RHO_VALS = [-0.5, -3.0, 0.5, 3.0]

# Имя выходного файла с графиком
OUTPUT_FILE = "phase_portrait.png"

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  Дальше ничего менять не нужно
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.integrate import solve_ivp
import sympy as sp
import warnings
warnings.filterwarnings('ignore')


def parse_phi2(expr_str):
    xi_s, eta_s, rho_s = sp.symbols('xi eta rho', real=True)
    phi2 = sp.sympify(expr_str, locals={
        'xi': xi_s, 'eta': eta_s, 'rho': rho_s,
        'sin': sp.sin, 'cos': sp.cos,
        'exp': sp.exp, 'sqrt': sp.sqrt,
        'tan': sp.tan, 'ln': sp.log, 'log': sp.log,
    })
    return phi2, xi_s, eta_s, rho_s


def analyze_symbolically(phi2, xi_s, eta_s, rho_s):
    lam = sp.Symbol('lambda')
    phi2_eta0 = phi2.subs(eta_s, 0)
    try:
        xi_roots = sp.solve(phi2_eta0, xi_s)
    except Exception:
        xi_roots = []

    J_sym = sp.Matrix([
        [0, 1],
        [sp.diff(phi2, xi_s), sp.diff(phi2, eta_s)]
    ])

    print("═" * 62)
    print("  АНАЛИТИЧЕСКИЙ АНАЛИЗ ОСОБЫХ ТОЧЕК")
    print("═" * 62)
    print(f"  φ₂(ξ,0,ρ) = {phi2_eta0} = 0")
    print(f"  Особые точки ξ₀: {xi_roots}\n")

    results = []
    for xi_val in xi_roots:
        J_pt = J_sym.subs([(xi_s, xi_val), (eta_s, 0)])
        char = J_pt.charpoly(lam)
        try:
            eigs = sp.solve(char, lam)
        except Exception:
            eigs = []
        print(f"  M({sp.simplify(xi_val)}, 0):")
        print(f"    A  = {J_pt}")
        print(f"    λ: {eigs}")
        results.append({'xi': xi_val, 'J': J_pt, 'eigs': eigs})

    print()
    return results, J_sym


def classify(eigvals_num):
    re_v = np.real(eigvals_num)
    im_v = np.imag(eigvals_num)
    has_imag = np.any(np.abs(im_v) > 1e-9)

    if has_imag:
        if np.all(re_v < -1e-9):
            return "устойчивый фокус",   True
        elif np.all(re_v > 1e-9):
            return "неустойчивый фокус", False
        else:
            return "центр",              None
    else:
        if re_v[0] * re_v[1] < 0:
            return "седло",              False
        elif np.all(re_v < -1e-9):
            return "устойчивый узел",    True
        elif np.all(re_v > 1e-9):
            return "неустойчивый узел",  False
        else:
            return "вырожденный",        None


def make_ics(xi_center, zone, pt_type):
    eps = 0.08 if zone == "близкие" else 0.45
    if "неустойч" in pt_type and zone == "близкие":
        eps = 0.03
    deltas = [(eps, 0), (-eps, 0), (0, eps), (eps*0.7, -eps*0.7)]
    return [(xi_center + dx, dy) for dx, dy in deltas]


def integrate(system_fn, ics, rho_val, pt_type):
    if "неустойч" in pt_type:
        t_end, max_h = 3.0,  0.005
    elif pt_type == "центр":
        t_end, max_h = 20.0, 0.01
    else:
        t_end, max_h = 15.0, 0.01

    trajs = []
    for xi0, eta0 in ics:
        try:
            sol = solve_ivp(
                system_fn, [0, t_end], [xi0, eta0],
                args=(rho_val,), max_step=max_h,
                rtol=1e-7, atol=1e-10, dense_output=False
            )
            xi_arr  = sol.y[0].copy()
            eta_arr = sol.y[1].copy()
            tau_arr = sol.t
            bad = (np.abs(xi_arr) > 30) | (np.abs(eta_arr) > 30)
            xi_arr[bad] = np.nan
            eta_arr[bad] = np.nan
            trajs.append((tau_arr, xi_arr, eta_arr))
        except Exception:
            pass
    return trajs


COLORS = ['#1f77b4','#d62728','#2ca02c','#ff7f0e',
          '#9467bd','#8c564b','#e377c2','#17becf']


def plot_cell(ax, trajs, xi_sings, title, xlabel, ylabel, mode):
    for i, (tau, xi, eta) in enumerate(trajs):
        c = COLORS[i % len(COLORS)]
        if mode == 'phase':
            ax.plot(xi, eta, color=c, lw=1.4)
        else:
            ax.plot(tau, xi, color=c, lw=1.4)

    if mode == 'phase':
        for xs in xi_sings:
            ax.plot(xs, 0, 'ks', ms=6, zorder=6)
        ax.axhline(0, color='k', lw=0.4, alpha=0.5)
        ax.axvline(0, color='k', lw=0.4, alpha=0.5)

    ax.set_title(title, fontsize=8, pad=3)
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.grid(True, alpha=0.25)
    ax.tick_params(labelsize=7)


def main():
    print(f"\n  φ₂ = {PHI2_EXPR}\n")
    phi2, xi_s, eta_s, rho_s = parse_phi2(PHI2_EXPR)

    sing_results, J_sym = analyze_symbolically(phi2, xi_s, eta_s, rho_s)

    xi_sings_num = []
    for r in sing_results:
        try:
            xi_sings_num.append(float(r['xi']))
        except Exception:
            pass

    has_rho = rho_s in phi2.free_symbols
    rho_vals = RHO_VALS if has_rho else [0.0, 0.0, 0.0, 0.0]

    if not has_rho:
        print("  (ρ не входит в уравнение — строим один портрет)\n")

    phi2_fn = sp.lambdify([xi_s, eta_s, rho_s], phi2, 'numpy')
    def system(t, state, rho):
        xi, eta = state
        return [eta, float(phi2_fn(xi, eta, rho))]

    dJ_dxi  = sp.lambdify([xi_s, eta_s, rho_s], sp.diff(phi2, xi_s),  'numpy')
    dJ_deta = sp.lambdify([xi_s, eta_s, rho_s], sp.diff(phi2, eta_s), 'numpy')

    def get_eigvals(xi_pt, rho_val):
        a21 = float(dJ_dxi (xi_pt, 0, rho_val))
        a22 = float(dJ_deta(xi_pt, 0, rho_val))
        return np.linalg.eigvals(np.array([[0., 1.], [a21, a22]]))

    xi_focus = xi_sings_num[0] if xi_sings_num else 0.0
    for xi_pt in xi_sings_num:
        try:
            pt_type_check, _ = classify(get_eigvals(xi_pt, rho_vals[0]))
            if "седло" not in pt_type_check:
                xi_focus = xi_pt
                break
        except Exception:
            pass

    print(f"  Анализируемая особая точка: M({xi_focus}, 0)\n")

    print("Построение графиков...")
    fig = plt.figure(figsize=(20, 22))
    fig.patch.set_facecolor('#f8f8f8')
    gs = gridspec.GridSpec(4, 4, figure=fig, hspace=0.55, wspace=0.38,
                           left=0.06, right=0.97, top=0.93, bottom=0.04)

    print(f"\n{'ρ':>6}  {'Тип M':25}  λ₁,₂")
    print("─" * 60)

    for row, rho_val in enumerate(rho_vals):
        eigvals  = get_eigvals(xi_focus, rho_val)
        pt_type, stable = classify(eigvals)
        print(f"{rho_val:>6.2f}  {pt_type:25}  {eigvals[0]:.3f}, {eigvals[1]:.3f}")

        color_title = '#1a5e1a' if stable else ('#8b0000' if stable is False else '#00008b')

        for col_pair, zone in enumerate(["близкие", "далёкие"]):
            ics = make_ics(xi_focus, zone, pt_type)
            trajs = integrate(system, ics, rho_val, pt_type)

            ax_ph = fig.add_subplot(gs[row, col_pair * 2])
            plot_cell(ax_ph, trajs, xi_sings_num,
                      f"ρ = {rho_val}  |  {pt_type}\nФаз. портрет  ({zone})",
                      "ξ", "η", 'phase')
            ax_ph.title.set_color(color_title)

            ax_tm = fig.add_subplot(gs[row, col_pair * 2 + 1])
            plot_cell(ax_tm, trajs, xi_sings_num,
                      f"ρ = {rho_val}  |  {pt_type}\nξ(τ)  ({zone})",
                      "τ", "ξ", 'time')
            ax_tm.title.set_color(color_title)

    fig.suptitle(
        f"Фазовый портрет\n"
        f"dξ/dτ = η,    dη/dτ = {phi2}",
        fontsize=12, fontweight='bold', y=0.97
    )

    plt.savefig(OUTPUT_FILE, dpi=150, bbox_inches='tight')
    print(f"\n{'═'*62}")
    print(f"  Готово! Сохранено: {OUTPUT_FILE}")
    print(f"{'═'*62}\n")
    plt.show()


if __name__ == "__main__":
    main()
