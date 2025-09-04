import numpy as np
import matplotlib

# 若在 macOS 遇到后端冲突，可强制用 TkAgg 或其他后端
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp


def two_level_system_no_drive(t, vars, Gamma_ge, Gamma_tilde, Delta):
    """
    无驱动情况下的两能级系统微分方程:
      vars = [rho_ee, x, y]
      - rho_ee = <e|rho|e>
      - x = Re(rho_ge)
      - y = Im(rho_ge)

      d(rho_ee)/dt = -Gamma_ge * rho_ee
      d(x)/dt = Delta * y - Gamma_tilde * x
      d(y)/dt = -Delta * x - Gamma_tilde * y
    """
    rho_ee, x, y = vars

    # 1) d(rho_ee)/dt
    drho_ee = - Gamma_ge * rho_ee

    # 2) dx/dt
    dx = Delta * y - Gamma_tilde * x

    # 3) dy/dt
    dy = - Delta * x - Gamma_tilde * y

    return [drho_ee, dx, dy]


def measure_T1(Gamma_ge, Gamma_tilde, Delta=0.0):
    """
    数值求解在给定的 (Gamma_ge, Gamma_tilde, Delta) 下,
    体系从 |e> (rho_ee=1) 态的衰减过程, 并测量 T1 (到达 1/e) 的时间.

    返回: (t_list, rho_ee_list, T1_time)
    """
    # 时间区间可以适当设置大一些，以便衰减充分明显
    t_span = (0, 5e3 / Gamma_ge)  # 简单地反比Gamma_ge来设上限
    t_eval = np.linspace(t_span[0], t_span[1], 2000)

    # 初始条件：系统最初在 |e> 态 => rho_ee(0)=1, x(0)=0, y(0)=0
    y_init = [1.0, 0.0, 0.0]

    # 数值积分
    sol = solve_ivp(
        fun=two_level_system_no_drive,
        t_span=t_span,
        y0=y_init,
        t_eval=t_eval,
        args=(Gamma_ge, Gamma_tilde, Delta),
        # 也可考虑 stiff solver, 如 method='BDF'
    )

    t_list = sol.t
    rho_ee_list = sol.y[0]

    # 理论上最终会衰减到0，这里找从 1.0 到 1/e 的时刻
    # 即 rho_ee(t) = e^{-1} ≈ 0.3679
    # 如果系统在数值上没有精确到 1/e 就近似处理
    target_value = 1.0 / np.e

    # 找 rho_ee 最先低于 (1/e) 的时刻
    # 如果系统一开始就<1/e 或没有到达那个值，要做相应保护
    T1_time = None
    if rho_ee_list[0] > target_value:
        # 从大到小, 找到第一个小于 target_value 的位置
        idx_arr = np.where(rho_ee_list <= target_value)[0]
        if len(idx_arr) > 0:
            idx_first = idx_arr[0]
            T1_time = t_list[idx_first]
        else:
            # 在给定时间区间内还没衰减到 1/e
            T1_time = np.nan
    else:
        # 初始就低于 1/e
        T1_time = 0.0

    return t_list, rho_ee_list, T1_time


def main_scan():
    """
    演示: 扫描 Gamma_ge, Gamma_tilde 并数值测量 T1.
    """
    # 设定要扫描的衰减率范围(可以根据需求自行调整)
    Gamma_ge_values = np.logspace(-4, -1, 20)  # 例如在 1e-4 ~ 1e-1 之间取若干点
    Gamma_tilde_values = np.logspace(0, 1, 1)  # 例如在 1e-4 ~ 1e+1 之间

    # 建立存储 T1 的二维数组: T1_matrix[ i, j ]
    T1_matrix = np.zeros((len(Gamma_ge_values), len(Gamma_tilde_values)))

    for i, g_ge in enumerate(Gamma_ge_values):
        for j, g_tilde in enumerate(Gamma_tilde_values):
            # 数值测量 T1
            _, _, T1_time = measure_T1(Gamma_ge=g_ge, Gamma_tilde=(g_tilde + g_ge) / 2, Delta=0.0)
            T1_matrix[i, j] = T1_time

    # === 画等值图(heatmap)演示 ===#
    fig, ax = plt.subplots(figsize=(7, 5))
    # 取对数坐标更直观
    im = ax.imshow(T1_matrix, origin='lower',
                   extent=(np.log10(Gamma_tilde_values[0]), np.log10(Gamma_tilde_values[-1]),
                           np.log10(Gamma_ge_values[0]), np.log10(Gamma_ge_values[-1])),
                   aspect='auto')
    plt.colorbar(im, ax=ax, label=r'$T_1 \;(\mathrm{s})$')
    ax.set_xlabel(r'$\log_{10}(\Gamma_l)$', fontsize=24)
    ax.set_ylabel(r'$\log_{10}(\Gamma_{ge})$', fontsize=24)
    ax.set_title("Numerical $T_1$", fontsize=24)
    plt.xticks(fontsize=24)
    plt.yticks(fontsize=24)
    plt.tight_layout()
    plt.show()

    # 也可以对比理论值 1/Gamma_ge
    # 简单示例：固定几条 Gamma_tilde 曲线，画数值 T1 vs. 理论 1/Gamma_ge
    plt.figure()
    for j, g_tilde in enumerate(Gamma_tilde_values):
        plt.plot(Gamma_ge_values, T1_matrix[:, j], 'o-',
                 label=f'$\Gamma_l$={g_tilde:}Hz')
    # 同图上画 1/Gamma_ge 作为参考
    # plt.plot(Gamma_ge_values, 1.0 / Gamma_ge_values, 'k--', label='1/$\Gamma_{ge}$')
    plt.xscale('log')
    plt.yscale('log')
    plt.xlabel(r'$\Gamma_{ge}$', fontsize=20)
    plt.ylabel(r'$T_1$ (numerical)', fontsize=20)
    plt.xticks(fontsize=20)
    plt.yticks(fontsize=20)
    plt.legend(fontsize=20)
    plt.title("$T_1$ vs $\Gamma_{ge}$",fontsize=20)
    plt.grid(True)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main_scan()
