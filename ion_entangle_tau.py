import numpy as np
import matplotlib.pyplot as plt
from qutip import *

# --- 基本参数（全部用kHz和ms） ---
n_qubit = 2
n_phonon1 = 3
n_phonon2 = 3
cut_N = 40
total_time = 100.0   # ms (建议1e-2秒=10ms更直观)
dt = total_time / cut_N    # ms

# 所有频率用kHz
nu1 = 1200.0   # 1.2 MHz = 1200 kHz
nu2 = 2080.0   # 2.08 MHz = 2080 kHz
phonon_freqs = [nu1, nu2]
delta = 2060.0 # 2.06 MHz = 2060 kHz
deltas = [nu1 - delta, nu2 - delta]  # kHz
eta = np.array([
    [-0.1285, -0.0976],
    [-0.1285, 0.0976, ],
])

# 展宽：全部kHz
Gamma = 1.0 * 1e-3 / (1e3)  # 单位:kHz
Gamma_l_list = [1.0 * v for v in [0.01, 0.001, 0.0001, 0.00001]]  # 单位:kHz
Gamma_l_labels = [r"$100$Hz", r"$10$Hz", r"$1$Hz", r"$0.1$Hz", r"$0.01$Hz"]

# --- 读取优化脉冲（以Hz保存，需换算为kHz） ---
Vge1 = np.load('Vge1_opt.npy')  # Hz -> kHz
phi1 = np.load('phi1_opt.npy')
Vge2 = np.load('Vge2_opt.npy')  # Hz -> kHz
phi2 = np.load('phi2_opt.npy')


# --- 纠缠度量函数 ---
def entanglement_entropy(rho_AB):
    rho_A = rho_AB.ptrace(0)
    eigs = rho_A.eigenenergies()
    S = 0
    for l in eigs:
        if l > 1e-12:
            S -= l * np.log2(l)
    return S


def negativity(rho_AB):
    rho_AB_np = rho_AB.full()
    def partial_transpose(rho):
        rho_pt = np.zeros_like(rho)
        for i in range(2):
            for j in range(2):
                for k in range(2):
                    for l in range(2):
                        idx1 = i*2+j
                        idx2 = k*2+l
                        idx1_pt = i*2+l
                        idx2_pt = k*2+j
                        rho_pt[idx1_pt, idx2_pt] = rho[idx1, idx2]
        return rho_pt
    rho2q = rho_AB_np
    rho2q_pt = partial_transpose(rho2q)
    eigs = np.linalg.eigvalsh(rho2q_pt)
    nval = np.sum(np.abs(eigs[eigs<0]))
    return nval


def uhlmann_fidelity(rho, sigma):
    if not isinstance(rho, Qobj):
        rho = Qobj(rho)
    if not isinstance(sigma, Qobj):
        sigma = Qobj(sigma)
    sqrt_rho = rho.sqrtm()
    A = sqrt_rho * sigma * sqrt_rho
    sqrt_A = A.sqrtm()
    fidelity = (sqrt_A.tr())**2
    return np.real(fidelity)

# 目标纠缠态
psi_target = (tensor(basis(2,0), basis(2,0)) - 1j * tensor(basis(2,1), basis(2,1))).unit()
target_dm = psi_target.proj()

# --- 保存所有曲线 ---
times = None
EE_all = []
Neg_all = []
UFid_all = []

for Gamma_l, label in zip(Gamma_l_list, Gamma_l_labels):
    sxA = tensor(sigmax(), qeye(2), qeye(n_phonon1), qeye(n_phonon2))
    sxB = tensor(qeye(2), sigmax(), qeye(n_phonon1), qeye(n_phonon2))
    a1  = tensor(qeye(2), qeye(2), destroy(n_phonon1), qeye(n_phonon2))
    a2  = tensor(qeye(2), qeye(2), qeye(n_phonon1), destroy(n_phonon2))
    a_list = [a1, a2]

    szA = tensor(sigmaz(), qeye(2), qeye(n_phonon1), qeye(n_phonon2))
    szB = tensor(qeye(2), sigmaz(), qeye(n_phonon1), qeye(n_phonon2))
    smA = tensor(sigmam(), qeye(2), qeye(n_phonon1), qeye(n_phonon2))
    smB = tensor(qeye(2), sigmam(), qeye(n_phonon1), qeye(n_phonon2))

    c_ops = [
        np.sqrt(Gamma) * smA,
        np.sqrt(Gamma) * smB,
        np.sqrt(Gamma_l) * szA,
        np.sqrt(Gamma_l) * szB,
    ]

    psi0 = tensor(basis(2,0), basis(2,0), basis(n_phonon1,0), basis(n_phonon2,0))
    rho = ket2dm(psi0)

    times_local = [0]
    EE_list = []
    Neg_list = []
    UFid_list = []

    rho_2qubit = rho.ptrace([0,1])
    EE_list.append(entanglement_entropy(rho_2qubit))
    Neg_list.append(negativity(rho_2qubit))
    UFid_list.append(uhlmann_fidelity(rho_2qubit, target_dm))

    options = Options(nsteps=100000, max_step=dt/5)
    for i in range(cut_N):
        def make_coeff_exp(j, p, Vge, phi, delta_p):
            return lambda t, args: Vge * eta[j, p] * np.exp(1j * (phi + 2 * np.pi * delta_p * t))

        def make_coeff_exp_conj(j, p, Vge, phi, delta_p):
            return lambda t, args: Vge * eta[j, p] * np.exp(-1j * (phi + 2 * np.pi * delta_p * t))

        H_t_list = []
        for p in range(2):
            H_t_list.append([sxA * a_list[p], make_coeff_exp(0, p, Vge1[i], phi1[i], deltas[p])])
            H_t_list.append([sxA * a_list[p].dag(), make_coeff_exp_conj(0, p, Vge1[i], phi1[i], deltas[p])])
        for p in range(2):
            H_t_list.append([sxB * a_list[p], make_coeff_exp(1, p, Vge2[i], phi2[i], deltas[p])])
            H_t_list.append([sxB * a_list[p].dag(), make_coeff_exp_conj(1, p, Vge2[i], phi2[i], deltas[p])])
        H_full = H_t_list

        tlist = np.linspace(i * dt, (i + 1) * dt, 2) # ms
        result = mesolve(H_full, rho, tlist, c_ops, [], options=options)
        rho = result.states[-1]
        times_local.append((i + 1) * dt)
        rho_2qubit = rho.ptrace([0, 1])
        EE_list.append(entanglement_entropy(rho_2qubit))
        Neg_list.append(negativity(rho_2qubit))
        UFid_list.append(uhlmann_fidelity(rho_2qubit, target_dm))

    if times is None:
        times = np.array(times_local) # ms
    EE_all.append(EE_list)
    Neg_all.append(Neg_list)
    UFid_all.append(UFid_list)

# --- 绘图 ---
plt.figure(figsize=(7, 5))
for EE_list, label in zip(EE_all, Gamma_l_labels):
    plt.plot(times, EE_list, linewidth=2, label=label)
plt.xlabel('Time (ms)', fontsize=20)
plt.ylabel('Entanglement Entropy', fontsize=20)
plt.title('Entanglement Entropy for different $\Gamma_l$', fontsize=20)
plt.legend(fontsize=20)
plt.grid(True)
plt.yticks(fontsize=20)
plt.xticks(fontsize=20)
plt.tight_layout()
plt.show()

plt.figure(figsize=(7, 5))
for Neg_list, label in zip(Neg_all, Gamma_l_labels):
    plt.plot(times, Neg_list, linewidth=2, label=label)
plt.xlabel('Time (ms)', fontsize=20)
plt.ylabel('Negativity', fontsize=20)
plt.title('Negativity for different $\Gamma_l$', fontsize=20)
plt.legend(fontsize=20)
plt.grid(True)
plt.yticks(fontsize=20)
plt.xticks(fontsize=20)
plt.tight_layout()
plt.show()

plt.figure(figsize=(7, 5))
for UFid_list, label in zip(UFid_all, Gamma_l_labels):
    plt.plot(times, UFid_list, linewidth=2, label=label)
plt.xlabel('Time (ms)', fontsize=20)
plt.ylabel('Uhlmann Fidelity', fontsize=20)
plt.title('Uhlmann Fidelity for different $\Gamma_l$', fontsize=20)
plt.legend(fontsize=20)
plt.grid(True)
plt.yticks(fontsize=20)
plt.xticks(fontsize=20)
plt.tight_layout()
plt.show()

exit()


