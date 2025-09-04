import numpy as np
import scipy.constants as const
from scipy.optimize import fsolve
import scipy.linalg

# --------------------
# 1. 定义系统参数
# --------------------

# 离子数量
N = 2  # 您可以修改此值

# 离子质量 (以40Ca+为例)
m = 229 * const.atomic_mass  # kg

# 陷阱频率 (轴向)
omega_z = 1.2e6  # 100 kHz，您可以修改此值

# 离子电荷数
Z = 3  # 单电荷，您可以修改此值

# 基本电荷
e = const.elementary_charge  # C

# 真空介电常数
epsilon_0 = const.epsilon_0  # F/m


# --------------------
# 2. 计算平衡位置
# --------------------

def equilibrium_positions(N, m, omega_z, Z, e, epsilon_0):
    """
    计算 N 个离子的平衡位置，使用数值方法求解平衡方程。
    """
    # 库仑常数
    C = (Z * e) ** 2 / (4 * np.pi * epsilon_0)

    # 定义净力函数
    def net_force(x):
        forces = np.zeros(N)
        for i in range(N):
            # 势阱中的力
            F_trap = - m * omega_z ** 2 * x[i]
            # 来自其他离子的库仑力
            F_coulomb = 0
            for j in range(N):
                if i != j:
                    distance = x[i] - x[j]
                    F_coulomb += C * (distance) / abs(distance) ** 3
            # 总净力
            forces[i] = F_trap + F_coulomb
        return forces

    # 初始猜测位置（可以使用均匀分布作为初始猜测）
    initial_guess = np.linspace(-N / 2, N / 2, N) * 1e-5  # 单位：米，初始间距为10微米

    # 使用 fsolve 求解净力为零的平衡位置
    x0, info, ier, mesg = fsolve(net_force, initial_guess, full_output=True)

    if ier != 1:
        print("平衡位置求解未收敛：", mesg)
    else:
        print("平衡位置求解成功。")

    return x0


# 计算平衡位置
x0 = equilibrium_positions(N, m, omega_z, Z, e, epsilon_0)


# --------------------
# 3. 构建力常数矩阵 K
# --------------------

def construct_K_matrix(N, m, omega_z, x0, Z, e, epsilon_0):
    """
    构建力常数矩阵 K。
    """
    K = np.zeros((N, N))
    C = (Z * e) ** 2 / (4 * np.pi * epsilon_0)
    for i in range(N):
        for j in range(N):
            if i == j:
                # 对角元素
                K[i, i] = m * omega_z ** 2
                for k in range(N):
                    if k != i:
                        distance = x0[i] - x0[k]
                        K[i, i] += 2 * C / abs(distance) ** 3
            else:
                # 非对角元素
                distance = x0[i] - x0[j]
                K[i, j] = -2 * C / abs(distance) ** 3
    return K


# 构建 K 矩阵
K_matrix = construct_K_matrix(N, m, omega_z, x0, Z, e, epsilon_0)

# --------------------
# 4. 求解特征值和特征向量
# --------------------

# 计算质量归一化的力常数矩阵
K_normalized = K_matrix / m

# 求解特征值和特征向量
eigenvalues, eigenvectors = scipy.linalg.eigh(K_normalized)

# 振动频率（单位：Hz）
frequencies = np.sqrt(eigenvalues) # / (2 * np.pi)

# --------------------
# 5. 计算 Lamb-Dicke 系数
# --------------------

# 定义激光波长（以 729 nm 为例）
wavelength = 148.3e-9  # m

# 计算波数
k = 2 * np.pi / wavelength


# 计算 Lamb-Dicke 参数
def lamb_dicke_parameter(frequencies, eigenvectors, m, hbar, k):
    """
    计算 Lamb-Dicke 参数。
    """
    eta = []
    for mode in range(N):
        # 振动频率
        omega_mode = frequencies[mode] * 2 * np.pi
        # 模的有效质量参与因子
        b_mode = eigenvectors[:, mode]
        # Lamb-Dicke 参数
        eta_mode = k * np.sqrt(hbar / (2 * m * omega_mode)) * b_mode
        eta.append(eta_mode)
    return np.array(eta)


# 约化普朗克常数
hbar = const.hbar  # J·s

# 计算 Lamb-Dicke 参数
eta = lamb_dicke_parameter(frequencies, eigenvectors, m, hbar, k)

# --------------------
# 6. 输出结果
# --------------------

# 打印平衡位置
print("\n平衡位置（单位：米）：")
for i, pos in enumerate(x0):
    print(f"离子 {i + 1}: x = {pos:.6e} m")

# 打印振动频率
print("\n振动模式频率（单位：Hz）：")
for i, freq in enumerate(frequencies):
    print(f"模式 {i + 1}: {freq:.2f} Hz")

# 打印 Lamb-Dicke 参数
print("\nLamb-Dicke 参数：")
for i in range(N):
    print(f"\n模式 {i + 1}:")
    for j in range(N):
        print(f"  离子 {j + 1}: η = {eta[i][j]:.4f}")
