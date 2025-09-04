import numpy as np
from scipy.optimize import minimize
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker


# ====== Beta 计算 ======
def compute_beta(eta_jp, delta_p, tau, n, V_ge_j, phi_j):
    V_ge_j = np.array(V_ge_j)
    phi_j = np.array(phi_j)
    t = np.linspace(0, tau, n + 1)  # ms
    beta_jp = 0.0
    for k in range(n):
        t_k_minus_1 = t[k]
        t_k = t[k + 1]
        V_k = V_ge_j[k]
        phi_k = phi_j[k]
        if abs(delta_p) < 1e-12:
            integral = V_k * np.sin(phi_k) * (t_k - t_k_minus_1)
        else:
            integral = V_k * (1 / (1j * 2 * np.pi * delta_p)) * (
                np.exp(1j * (phi_k + 2 * np.pi * delta_p * t_k))
                - np.exp(1j * (phi_k + 2 * np.pi * delta_p * t_k_minus_1))
            )
        beta_jp += integral
    return eta_jp * beta_jp


# ====== Theta 计算 ======
def compute_theta(
    eta_jp, eta_jp_prime, delta_p, tau, n,
    V_ge_j, V_ge_j_prime, phi_j, phi_j_prime
):
    V_ge_j = np.array(V_ge_j)
    V_ge_j_prime = np.array(V_ge_j_prime)
    phi_j = np.array(phi_j)
    phi_j_prime = np.array(phi_j_prime)
    t = np.linspace(0, tau, n + 1)
    theta_j_jp = 0.0

    for p in range(len(eta_jp)):
        eta_jp_val = eta_jp[p]
        eta_jp_prime_val = eta_jp_prime[p]
        delta_p_val = delta_p[p]
        A = 2 * np.pi * delta_p_val  # 2π·δp  频率

        # ----------- 双重循环 over t1分段和t2分段 -----------
        for j in range(n):
            t1_start, t1_end = t[j], t[j+1]
            V1, phi1 = V_ge_j[j], phi_j[j]

            for k in range(j+1):
                # t2在[k]段
                t2_start = t[k]
                t2_end = t[k+1] if k < j else t1_end
                V2, phi2 = V_ge_j_prime[k], phi_j_prime[k]

                # --- “同块”：t1、t2同在第j块, t2∈[t1_start, t1_end], t2∈[t1_start, t1]
                if k == j:
                    # 分段常数
                    Δt = t1_end - t1_start
                    Δφ = phi1 - phi2
                    if abs(delta_p_val) < 1e-12:
                        # delta→0极限
                        val = V1 * V2 * (
                            Δt**2 * np.sin(phi1) * np.sin(phi2) / 2
                        )
                    else:
                        # 用前面推导的同块积分解析表达式
                        α = Δφ
                        a = t1_start
                        b = t1_end
                        kfreq = A
                        dt = b - a
                        # 这里用推导的公式
                        val = V1 * V2 * (
                            - (np.sin(kfreq*dt + α) - np.sin(α)) / (kfreq**2)
                            + (dt * np.cos(α)) / kfreq
                        )
                    theta_j_jp += 2 * eta_jp_val * eta_jp_prime_val * val

                # --- “离块”：t1∈[j], t2∈[k], j>k, t2∈[t2_start,t2_end], t1∈[t1_start,t1_end]
                else:
                    Δφ = phi1 - phi2
                    if abs(delta_p_val) < 1e-12:
                        # delta→0极限
                        I1 = V1 * (t1_end - t1_start) * np.sin(phi1)
                        I2 = V2 * (t2_end - t2_start) * np.sin(phi2)
                        val = I1 * I2
                    else:
                        # 离块分块公式
                        def I_block(V, phi, a, b, A):
                            return V / A * (np.cos(phi + A*a) - np.cos(phi + A*b))
                        I1 = I_block(V1, phi1, t1_start, t1_end, A)
                        I2 = I_block(V2, phi2, t2_start, t2_end, A)
                        val = I1 * I2 * np.cos(Δφ) - I1 * I_block(V2, phi2 + Δφ, t2_start, t2_end, A)
                        # 实际上分离变量就是I1*I2，Δφ已经在I1/I2的phase中了
                        val = I1 * I2  # 如果没有额外phase的话
                    theta_j_jp += 2 * eta_jp_val * eta_jp_prime_val * val

    return theta_j_jp


# ====== Infidelity 函数 ======
def infidelity_function(x, eta, delta_p, tau, n, j, j_prime):
    V_ge_j = x[:n]
    phi_j = x[n:2 * n]
    V_ge_j_prime = x[2 * n:3 * n]
    phi_j_prime = x[3 * n:]
    sum_beta_sq = 0.0
    for p in range(len(eta[j])):
        beta_jp = compute_beta(eta[j][p], delta_p[p], tau, n, V_ge_j, phi_j)
        sum_beta_sq += abs(beta_jp)
    theta_j_jp = compute_theta(eta[j], eta[j_prime], delta_p, tau, n,
                               V_ge_j, V_ge_j_prime, phi_j, phi_j_prime)
    infidelity = sum_beta_sq + (1 / 4) * (theta_j_jp - np.pi / 4) ** 2
    return infidelity


# ====== 优化主程序 ======
def optimize_sequences(eta, delta_p, tau, n, j, j_prime,
                       bounds_V=(0, 1), bounds_phi=(-np.pi, np.pi),
                       loss_func=infidelity_function):
    x0 = np.concatenate([
        np.random.uniform(bounds_V[0], bounds_V[1], n),
        np.random.uniform(bounds_phi[0], bounds_phi[1], n),
        np.random.uniform(bounds_V[0], bounds_V[1], n),
        np.random.uniform(bounds_phi[0], bounds_phi[1], n)
    ])
    bounds = [bounds_V] * n + [bounds_phi] * n + [bounds_V] * n + [bounds_phi] * n
    loss_history = []
    initial_loss = loss_func(x0, eta, delta_p, tau, n, j, j_prime)
    loss_history.append(initial_loss)
    def callback(xk):
        loss = loss_func(xk, eta, delta_p, tau, n, j, j_prime)
        loss_history.append(loss)
    result = minimize(
        loss_func, x0,
        args=(eta, delta_p, tau, n, j, j_prime),
        method='L-BFGS-B',
        bounds=bounds,
        options={'maxiter': 200, 'ftol': 1e-12, 'gtol': 1e-8},
        callback=callback
    )
    V_ge_j_opt = result.x[:n]
    phi_j_opt = result.x[n:2 * n]
    V_ge_j_prime_opt = result.x[2 * n:3 * n]
    phi_j_prime_opt = result.x[3 * n:]
    min_loss = result.fun
    return V_ge_j_opt, phi_j_opt, V_ge_j_prime_opt, phi_j_prime_opt, min_loss, loss_history


# ====== 画图函数 ======
def plot_results(V_ge_j_opt, phi_j_opt, V_ge_j_prime_opt, phi_j_prime_opt, j, j_prime, time_steps):
    n = len(time_steps)
    font_size = 16

    def plot_bar(ax, y, color, ylabel, title, ymin, ymax, ytick_interval, yscale=1.0, sci=False):
        ax.bar(range(n), y / yscale if yscale != 1.0 else y, color=color)
        ax.set_xlabel('Time step index', fontsize=font_size)
        ax.set_ylabel(ylabel, fontsize=font_size)
        ax.set_title(title, fontsize=font_size)
        ax.set_xticks(np.arange(0, n, max(1, n // 10)))
        ax.tick_params(axis='both', labelsize=font_size)
        ax.set_yticks(np.arange(ymin, ymax + ytick_interval, ytick_interval))
        if sci:
            ax.yaxis.set_major_formatter(ticker.ScalarFormatter(useMathText=True))
        ax.set_ylim(ymin, ymax)

    # Ion j
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    plot_bar(
        axes[0], V_ge_j_opt, 'royalblue',
        ylabel=fr'$V_{{ge}}$ (kHz)', title=fr'Ion {j}: $V_{{ge}}(t)$',
        ymin=0, ymax=np.max(V_ge_j_opt)*1.2, ytick_interval=max(1, int(np.max(V_ge_j_opt)//2)), sci=True
    )
    plot_bar(
        axes[1], phi_j_opt, 'darkorange',
        ylabel=fr'$\phi$ (rad)', title=fr'Ion {j}: $\phi(t)$',
        ymin=-4, ymax=4, ytick_interval=1
    )
    plt.tight_layout()

    # Ion j'
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    plot_bar(
        axes[0], V_ge_j_prime_opt, 'royalblue',
        ylabel=fr'$V_{{ge}}$ (kHz)', title=fr'Ion {j_prime}: $V_{{ge}}(t)$',
        ymin=0, ymax=np.max(V_ge_j_prime_opt)*1.2, ytick_interval=max(1, int(np.max(V_ge_j_prime_opt)//2)), sci=True
    )
    plot_bar(
        axes[1], phi_j_prime_opt, 'darkorange',
        ylabel=fr'$\phi$ (rad)', title=fr'Ion {j_prime}: $\phi(t)$',
        ymin=-4, ymax=4, ytick_interval=1
    )
    plt.tight_layout()
    plt.show()


# ====== 主程序 ======
if __name__ == "__main__":
    # === 基本参数（全部kHz和ms） ===
    omega_p = np.array([1200.0, 2080.0])  # kHz
    eta = np.array([
        [-0.1285, -0.0976],
        [-0.1285, 0.0976, ],
    ])
    Delta = 2060.0  # kHz
    delta_p = omega_p - Delta  # kHz
    tau = 100.0  # ms
    n = 40
    t_step = np.linspace(0, tau, n)
    j = 0
    j_prime = 1
    bounds_V = (0.1, 20)  # kHz, 可以根据实际需要微调
    bounds_phi = (-np.pi, np.pi)

    # === 优化脉冲 ===
    V_ge_j_opt, phi_j_opt, V_ge_j_prime_opt, phi_j_prime_opt, min_loss, loss_history = optimize_sequences(
        eta, delta_p, tau, n, j, j_prime, bounds_V, bounds_phi, loss_func=infidelity_function
    )

    # === 画脉冲 ===
    plot_results(V_ge_j_opt, phi_j_opt, V_ge_j_prime_opt, phi_j_prime_opt, j, j_prime, time_steps=t_step)

    # === 损失收敛 ===
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, len(loss_history) + 1), loss_history, marker='o', linestyle='-')
    plt.xlabel('Iteration', fontsize=20)
    plt.ylabel('Infidelity', fontsize=20)
    plt.title('Infidelity evolution during optimization', fontsize=20)
    plt.yticks(fontsize=20)
    plt.xticks(fontsize=20)
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    print(f"Optimal V_ge^j: {V_ge_j_opt}")
    print(f"Optimal phi_j: {phi_j_opt}")
    print(f"Optimal V_ge^j': {V_ge_j_prime_opt}")
    print(f"Optimal phi_j': {phi_j_prime_opt}")
    print(f"Minimum infidelity: {min_loss}")

    # ===== Delta 漂移敏感性分析 =====
    Delta_center = 2060.0  # kHz
    Delta_span = 0.2  # kHz
    Delta_steps = 100
    Delta_list = np.linspace(Delta_center - Delta_span, Delta_center + Delta_span, Delta_steps)
    Delta_noise = np.linspace(-Delta_span, Delta_span, Delta_steps)
    infidelity_vs_Delta = []
    x_opt = np.concatenate([V_ge_j_opt, phi_j_opt, V_ge_j_prime_opt, phi_j_prime_opt])
    for Delta_val in Delta_list:
        delta_p_shifted = omega_p - Delta_val  # kHz
        infidelity = infidelity_function(x_opt, eta, delta_p_shifted, tau, n, j, j_prime)
        infidelity_vs_Delta.append(infidelity)
    plt.figure(figsize=(8, 5))
    plt.plot(Delta_noise, infidelity_vs_Delta, marker='o', markersize=4)
    plt.xlabel(r'$\delta\Delta$ (kHz)', fontsize=20)
    plt.ylabel('Infidelity', fontsize=20)
    plt.xticks(fontsize=20)
    plt.yticks(fontsize=20)
    plt.title('Gate infidelity vs $\Delta$ drift', fontsize=20)
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # === 保存脉冲参数 ===
    np.save('Vge1_opt.npy', V_ge_j_opt)
    np.save('phi1_opt.npy', phi_j_opt)
    np.save('Vge2_opt.npy', V_ge_j_prime_opt)
    np.save('phi2_opt.npy', phi_j_prime_opt)
    print("已保存优化脉冲到本地文件。")

exit()



