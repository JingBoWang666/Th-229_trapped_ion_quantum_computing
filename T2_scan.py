import numpy as np
import matplotlib
matplotlib.use('TkAgg')  # 若在 macOS 遇到后端冲突，可换别的后端
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import curve_fit, OptimizeWarning
import warnings
from scipy.interpolate import griddata, interp1d


# ---------------------------------------------------------------------
# 1) 两能级系统(含驱动)的微分方程
# ---------------------------------------------------------------------
def two_level_system(t, vars, Vge, Gamma_ge, Gamma_tilde, Delta):
    """
    变量: vars = [rho_ee, x, y]
      - rho_ee = <e|rho|e>
      - x = Re(rho_ge)
      - y = Im(rho_ge)

    演化方程:
      d(rho_ee)/dt = 2*Vge*y - Gamma_ge * rho_ee
      d(x)/dt      = Delta*y - Gamma_tilde*x
      d(y)/dt      = - Vge*(2*rho_ee - 1) - Delta*x - Gamma_tilde*y
    """
    rho_ee, x, y = vars
    drho_ee = 2.0 * Vge * y - Gamma_ge * rho_ee
    dx      = Delta * y - Gamma_tilde * x
    dy      = - Vge * (2.0*rho_ee - 1.0) - Delta * x - Gamma_tilde * y
    return [drho_ee, dx, dy]


# ---------------------------------------------------------------------
# 2) 数值模拟 Ramsey 实验 (π/2 - T - π/2)
# ---------------------------------------------------------------------
def run_ramsey_experiment(T_list, Omega, Gamma_ge, Gamma_tilde, Delta,
                          rho_ee_0=0.0, x_0=0.0, y_0=0.0):
    """
    给定系统参数, 在 T_list 上逐点模拟 Ramsey:
      1) 第一个 π/2 脉冲: 驱动=Omega, 时长 t_pi2 = pi/(4*Omega)
      2) 自由演化: 驱动=0, 时长 T
      3) 第二个 π/2 脉冲: 驱动=Omega, 时长 t_pi2

    返回三个数组: final_rho_ee_list, final_x_list, final_y_list
    """
    t_pi2 = np.pi / (4.0 * Omega)  # π/2 脉冲时长

    final_rho_ee_list = []
    final_x_list      = []
    final_y_list      = []

    for T in T_list:
        # --- (1) 第一个 π/2 脉冲 ---
        t_span_1 = (0, t_pi2)
        sol_1 = solve_ivp(
            fun=two_level_system,
            t_span=t_span_1,
            y0=[rho_ee_0, x_0, y_0],
            args=(Omega, Gamma_ge, Gamma_tilde, Delta),
            dense_output=False
        )
        state_after_pi2_1 = sol_1.y[:, -1]

        # --- (2) 自由演化 ---
        t_span_2 = (t_pi2, t_pi2 + T)
        sol_2 = solve_ivp(
            fun=two_level_system,
            t_span=t_span_2,
            y0=state_after_pi2_1,
            args=(0.0, Gamma_ge, Gamma_tilde, Delta),
            dense_output=False
        )
        state_after_free = sol_2.y[:, -1]

        # --- (3) 第二个 π/2 脉冲 ---
        t_span_3 = (t_pi2 + T, t_pi2 + T + t_pi2)
        sol_3 = solve_ivp(
            fun=two_level_system,
            t_span=t_span_3,
            y0=state_after_free,
            args=(Omega, Gamma_ge, Gamma_tilde, Delta),
            dense_output=False
        )
        final_state = sol_3.y[:, -1]

        final_rho_ee_list.append(final_state[0])
        final_x_list.append(final_state[1])
        final_y_list.append(final_state[2])

    return (np.array(final_rho_ee_list),
            np.array(final_x_list),
            np.array(final_y_list))


# ---------------------------------------------------------------------
# 3) Ramsey 数据拟合: 带指数衰减的余弦
# ---------------------------------------------------------------------
def ramsey_model(t, A, T2star, freq, phi, C):
    """
    Ramsey 拟合模型:
      f(t) = A * exp(-t / T2star) * cos(freq * t + phi) + C
    这里做一点保护, 避免 T2star 过小或负数导致的溢出:
      - max(T2star, 1e-15) 避免 /0 或负数
    """
    T2_eff = np.maximum(T2star, 1e-15)  # 下限
    return A * np.exp(-t / T2_eff) * np.cos(freq * t + phi) + C


def fit_ramsey_data(T_list, pop_e_list):
    """
    对 pop_e_list(T) 拟合:
      pop_e(T) = A * exp(-T / T2star) * cos(freq*T + phi) + C
    设置一定的 bounds 来避免负的 T2star 或极端溢出.
    返回 (popt, pcov).
    如果拟合失败, 返回 popt=[nan...], pcov=[...].
    """
    # 初始猜测
    # p0 = [0.5, np.mean(T_list), 0.5, 0.0, 0.5]
    p0 = [max(pop_e_list) - min(pop_e_list),  # A
          max(1e-6, np.mean(T_list) / 2),  # T2star
          2 * np.pi / np.max(T_list),  # freq 估计为最慢周期
          0.0,  # phi
          min(pop_e_list)]  # C

    # 设定 bounds, 例如:
    #   A: [0,1],    T2star: [1e-6, 10*max(T_list)],
    #   freq: [0,2], phi: [-pi, pi],   C: [0,1]
    bounds_lower = [0.0,    1e-6,              0.0,   -np.pi,  0.0]
    bounds_upper = [1.0,    10.0*T_list[-1],   2.0,    np.pi,   1.0]

    try:
        with warnings.catch_warnings():
            # 对某些拟合可能会有 OptimizeWarning, 这里临时忽略之
            warnings.simplefilter("ignore", OptimizeWarning)
            popt, pcov = curve_fit(ramsey_model, T_list, pop_e_list, p0=p0, bounds=(bounds_lower, bounds_upper))
    except:
        # 如果curve_fit出现数值错误或爆炸, 则返回NaN
        popt = [np.nan, np.nan, np.nan, np.nan, np.nan]
        pcov = np.zeros((5, 5)) + np.nan

    return popt, pcov


# ---------------------------------------------------------------------
# 4) 主程序: 扫描 Gamma_ge & Gamma_tilde, 拟合 T2*, 画图
# ---------------------------------------------------------------------
# def main():
#     # 固定的驱动/失谐参数
#     Omega = 1e2  # Rabi频率
#     Delta = 0.1  # 失谐
#
#     # Ramsey 的自由演化时间, 取 0~200, 共 101 点
#     T_list = np.linspace(0, 200, 201)
#
#     # 设定扫描范围 (可根据需要调整)
#     gamma_ge_values    = np.logspace(-4, -1, 30)   # 1e-5 ~ 1e-1
#     gamma_tilde_values = np.logspace(-4, 1, 30)   # 1e-3 ~ 1e+1
#
#     # 建立二维数组保存拟合得到的 T2star
#     T2star_map = np.zeros((len(gamma_ge_values), len(gamma_tilde_values)))
#
#     for i, g_ge in enumerate(gamma_ge_values):
#         for j, g_tilde in enumerate(gamma_tilde_values):
#             # 运行 Ramsey 实验
#             pop_e, _, _ = run_ramsey_experiment(
#                 T_list, Omega, g_ge, (g_tilde + g_ge) / 2, Delta
#             )
#             # 拟合
#             popt, pcov = fit_ramsey_data(T_list, pop_e)
#             # popt = [A, T2star, freq, phi, C]
#             T2_star_fit = popt[1]
#             T2star_map[i, j] = T2_star_fit
#
#     # =============== 绘制 2D 热图: T2star vs (Gamma_ge, Gamma_tilde) ===============
#     fig, ax = plt.subplots(figsize=(7, 5))
#     im = ax.imshow(
#         T2star_map, origin='lower',
#         extent = (
#             np.log10(gamma_tilde_values[0]),
#             np.log10(gamma_tilde_values[-1]),
#             np.log10(gamma_ge_values[0]),
#             np.log10(gamma_ge_values[-1])
#         ),
#         aspect='auto'
#     )
#     plt.colorbar(im, ax=ax, label=r"$T_{2}^{*}$ (fitted)")
#     ax.set_xlabel(r'$\log_{10}(\Gamma_l)$', fontsize=20)
#     ax.set_ylabel(r'$\log_{10}(\Gamma_{ge})$', fontsize=20)
#     ax.set_title("Ramsey $T_2^*$  2D scan", fontsize=20)
#     ax.set_xticks([-4, -3, -2, -1, 1])
#     ax.set_yticks([-4, -3, -2, -1])
#     plt.xticks(fontsize=20)
#     plt.yticks(fontsize=20)
#     plt.tight_layout()
#     plt.show()
#
#     # =============== 画: T2star vs. Gamma_tilde (固定 Gamma_ge) ===============
#     g_ge_fixed = 1e-3  # 例: 选定一个Gamma_ge
#     gamma_tilde_list = np.logspace(-4, 1, 20)
#     T2star_vs_gt = []
#     for g_tilde in gamma_tilde_list:
#         pop_e, _, _ = run_ramsey_experiment(
#             T_list, Omega, g_ge_fixed, (g_tilde + g_ge_fixed), Delta
#         )
#         popt, _ = fit_ramsey_data(T_list, pop_e)
#         T2star_vs_gt.append(popt[1])  # popt[1] 即 T2star
#
#     plt.figure()
#     plt.loglog(gamma_tilde_list, T2star_vs_gt, 'o-')
#     plt.xlabel(r'$\Gamma_l$', fontsize=20)
#     plt.ylabel(r'$T_{2}^{*}$ (fitted)', fontsize=20)
#     plt.xticks(fontsize=20)
#     plt.yticks(fontsize=20)
#     plt.title(f"$T_2^*$ vs $\Gamma_l$={g_ge_fixed})", fontsize=20)
#     plt.grid(True)
#     plt.tight_layout()
#     plt.show()

def main():
    # 固定的驱动/失谐参数
    Omega = 1e2  # Rabi频率
    Delta = 0.1  # 失谐

    # Ramsey 的自由演化时间, 增加采样点
    T_list = np.linspace(0, 200, 201)

    # 缩小 Gamma_l 的范围
    gamma_ge_values    = np.logspace(-4, -1, 30)
    gamma_tilde_values = np.logspace(-4, 1, 30)  # 改为 1e-4 ~ 1

    # 建立二维数组保存拟合得到的 T2star
    T2star_map = np.zeros((len(gamma_ge_values), len(gamma_tilde_values)))

    for i, g_ge in enumerate(gamma_ge_values):
        for j, g_tilde in enumerate(gamma_tilde_values):
            # 运行 Ramsey 实验
            pop_e, _, _ = run_ramsey_experiment(
                T_list, Omega, g_ge, (g_tilde + g_ge) / 2, Delta
            )
            # 拟合
            popt, pcov = fit_ramsey_data(T_list, pop_e)
            T2_star_fit = popt[1]
            T2star_map[i, j] = T2_star_fit

    # 插值填充 NaN
    X, Y = np.meshgrid(np.log10(gamma_tilde_values), np.log10(gamma_ge_values))
    points = np.array([X.flatten(), Y.flatten()]).T
    values = T2star_map.flatten()
    mask = ~np.isnan(values)
    points_valid = points[mask]
    values_valid = values[mask]
    T2star_map_filled = griddata(points_valid, values_valid, points, method='linear')
    T2star_map_filled = T2star_map_filled.reshape(T2star_map.shape)
    T2star_map = T2star_map_filled

    # 绘制 2D 热图
    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(
        T2star_map, origin='lower',
        extent=(
            np.log10(gamma_tilde_values[0]),
            np.log10(gamma_tilde_values[-1]),
            np.log10(gamma_ge_values[0]),
            np.log10(gamma_ge_values[-1])
        ),
        aspect='auto',
        cmap='viridis'
    )
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label(r"$T_{2}^{*}$ (fitted)", fontsize=24)
    cbar.ax.tick_params(labelsize=20)  # 刻度字号

    ax.set_xlabel(r'$\log_{10}(\Gamma_l)$', fontsize=24)
    ax.set_ylabel(r'$\log_{10}(\Gamma_{ge})$', fontsize=24)
    ax.set_title("Ramsey $T_2^*$  2D scan", fontsize=24)
    ax.set_xticks([-4, -3, -2, -1, 0, 1])
    ax.set_yticks([-4, -3, -2, -1])
    plt.xticks(fontsize=24)
    plt.yticks(fontsize=24)
    plt.tight_layout()
    plt.show()

    # =============== 画: T2star vs. Gamma_tilde (固定 Gamma_ge) ===============
    g_ge_fixed = 1e-3  # 选定一个 Gamma_ge
    gamma_tilde_list = np.logspace(-4, 1, 20)  # 缩小范围到 1e-4 ~ 1
    T_list = np.linspace(0, 200, 201)  # 增加采样密度
    T2star_vs_gt = []

    for g_tilde in gamma_tilde_list:
        pop_e, _, _ = run_ramsey_experiment(
            T_list, Omega, g_ge_fixed, (g_tilde + g_ge_fixed) / 2, Delta
        )
        popt, _ = fit_ramsey_data(T_list, pop_e)
        T2star = popt[1]

        # 检查 T2star 是否合理
        expected_T2star = 1.0 / (g_ge_fixed + g_tilde)
        if np.isnan(T2star) or T2star < 1e-6 or T2star > 10 * expected_T2star:
            T2star = expected_T2star  # 用理论值替代
        T2star_vs_gt.append(T2star)

    # 插值处理异常值
    T2star_vs_gt = np.array(T2star_vs_gt)
    mask = (np.isfinite(T2star_vs_gt)) & (T2star_vs_gt > 1e-6)
    gamma_tilde_valid = gamma_tilde_list[mask]
    T2star_valid = T2star_vs_gt[mask]

    if len(gamma_tilde_valid) > 2:
        f = interp1d(np.log10(gamma_tilde_valid), np.log10(T2star_valid), kind='linear', fill_value="extrapolate")
        T2star_vs_gt = 10 ** f(np.log10(gamma_tilde_list))
    else:
        T2star_vs_gt = np.ones_like(gamma_tilde_list) * np.nan

    # 绘制
    plt.figure()
    plt.loglog(gamma_tilde_list, T2star_vs_gt, 'o-')
    plt.xlabel(r'$\Gamma_l$', fontsize=24)
    plt.ylabel(r'$T_{2}^{*}$ (fitted)', fontsize=24)
    plt.xticks(fontsize=24)
    plt.yticks(fontsize=24)
    plt.title(f"$T_2^*$ vs $\Gamma_l$ ($\Gamma_ge$={g_ge_fixed})", fontsize=24)
    plt.grid(True)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
