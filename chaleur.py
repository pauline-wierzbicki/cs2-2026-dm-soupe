import numpy as np
import matplotlib.pyplot as plt
from scipy import sparse as sps

a = 0
b = 0.20  # Une cuillère fait approximativement 20cm donc 0.20m
T = 600  # 600 secondes
alpha_metal = 3.8e-6
alpha_bois = 2.27e-7
N = 100

#------------ RESOLUTION EXPLICITE ------------

def delta_t(delta_x, alpha):
    return (delta_x**2) / (2 * alpha)

""" 
Resolution explicite de l'équation de la chaleur en 1D d'espace
N : entier représentant le nombre de points intérieurs dans la discrétisation de l'espace
a : borne inférieure de l'intervalle d'espace
b : borne supérieure de l'intervalle d'espace
"""
def resolution_explicite(alpha, N, a, b):
    x = np.linspace(a, b, N + 2)
    dx = x[1] - x[0]
    dt = delta_t(dx, alpha)
    nbi = int(np.ceil(T / dt))

    """ Explication de nbi :
        On aimerait connaître le nombre de pas de temps nécessaire pour atteindre l'estimation au temps T avec notre dt.
        nbi est le nombre d'itérations, on divise T par dt pour obtenir le nombre d'itérations nécessaires, sauf que cela nous rend un float 
            et on aimerait des itérations complètes
        Pour régler ce soucis, on arrondit à la valeur supérieure, mais la valeur reste un float
        On effectue donc une conversion en int
    """

    r = alpha * dt / (dx**2)

    U = np.zeros(N + 2)
    I = sps.eye(N, format="csr")
    A = sps.diags([1, -2, 1], [-1, 0, 1], shape=(N, N), format="csr")  # Stockage creux CSR

    M = (I + r * A).tocsr()

    # Remplissage de U0
    U[0] = 80     # Le bord du manche plongé dans la soupe est à la température de la soupe
    U[-1] = 21    # Le bord à l'air libre est à température ambiante
    U[1:-1] = 21  # La cuillère entière est à température ambiante

    for i in range(nbi):
        # Contribution des bords de Dirichlet sur les extrémités du vecteur intérieur
        rhs_bord = np.zeros(N)
        rhs_bord[0] = r * U[0]
        rhs_bord[-1] = r * U[-1]

        U[1:-1] = M.dot(U[1:-1]) + rhs_bord

    return U  # renvoie U^T (Le vecteur de solutions approchées, au temps T)


solution_explicite_T_metal = resolution_explicite(alpha_metal, N, a, b)
solution_explicite_T_bois = resolution_explicite(alpha_bois, N, a, b)

print(f"Solution au temps {T}s pour une cuillère en métal : \n{solution_explicite_T_metal}\n\n")
print(f"Solution au temps {T}s pour une cuillère en bois : \n{solution_explicite_T_bois}\n")

#------------ RESOLUTION IMPLICITE ------------

def jacobi(K, b, x0, tol=1e-8, max_iter=1000):
    x = x0.copy()
    diag = K.diagonal()
    inv_diag = 1.0 / diag
    # K = D - (E + F)  donc  E + F = D - K
    EF = sps.diags(diag, format="csr") - K
    rhs_const = inv_diag * b  # correspond à D^{-1} b

    for k in range(max_iter):
        # x_{k+1} = D^{-1}(E + F)x_k + D^{-1}b
        x_next = inv_diag * EF.dot(x) + rhs_const

        if np.linalg.norm(x_next - x, ord=np.inf) < tol:
            return x_next

        x = x_next

    print("Jacobi n'a pas convergé avant max_iter\n")
    return x

""" 
Resolution implicite de l'équation de la chaleur en 1D d'espace
alpha : diffusivité thermique du matériau
N : entier représentant le nombre de points intérieurs dans la discrétisation de l'espace
a : borne inférieure de l'intervalle d'espace
b : borne supérieure de l'intervalle d'espace
nt : nombre donné de pas de temps
T : borne supérieure de l'intervalle de temps
"""
def resolution_implicite(alpha, N, a, b, nt, T, tol=1e-8, max_iter=1000):
    x = np.linspace(a, b, N + 2)
    dx = x[1] - x[0]
    dt = T / nt
    nbi = int(np.ceil(T / dt))
    r = alpha * dt / (dx**2)

    U = np.zeros(N + 2)
    I = sps.eye(N, format="csr")
    A = sps.diags([1, -2, 1], [-1, 0, 1], shape=(N, N), format="csr")

    # Matrice du système implicite : K * U_int^{n+1} = U_int^n + b^{n+1}
    K = (I - r * A).tocsr()

    # Remplissage de U0 et conditions aux limites de Dirichlet
    U[0] = 80     # Bord plongé dans la soupe
    U[-1] = 21    # Bord à l'air libre
    U[1:-1] = 21  # Manche initialement à température ambiante

    for _ in range(nbi):
        rhs_bord = np.zeros(N)
        rhs_bord[0] = r * U[0]
        rhs_bord[-1] = r * U[-1]

        rhs = U[1:-1] + rhs_bord
        U[1:-1] = jacobi(K, rhs, x0=U[1:-1], tol=tol, max_iter=max_iter)

    return U  # renvoie U^T

solution_implicite_T_metal = resolution_implicite(alpha_metal, N, a, b, 200, T)
solution_implicite_T_bois = resolution_implicite(alpha_bois, N, a, b, 200, T)

print(f"Solution au temps {T}s pour une cuillère en métal : \n{solution_implicite_T_metal}\n\n")
print(f"Solution au temps {T}s pour une cuillère en bois : \n{solution_implicite_T_bois}\n")

x = np.linspace(a, b, N + 2)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), sharey=True)

# Graphe de gauche : Explicite
ax1.plot(x * 100, solution_explicite_T_metal, label="Inox (métal)", linewidth=2)
ax1.plot(x * 100, solution_explicite_T_bois, label="Bois", linewidth=2, linestyle="--")
ax1.axhline(80, color="red", linestyle=":", linewidth=1, label="Soupe (80°C)")
ax1.axhline(21, color="green", linestyle=":", linewidth=1, label="Ambiante (21°C)")
ax1.set_xlabel("Position le long du manche x (cm)")
ax1.set_ylabel("Température (°C)")
ax1.set_title(f"Méthode Explicite à t = {T} s")
ax1.grid(True, linestyle=":", alpha=0.7)
ax1.legend()

# Graphe de droite : Implicite
ax2.plot(x * 100, solution_implicite_T_metal, label="Inox (métal)", linewidth=2)
ax2.plot(x * 100, solution_implicite_T_bois, label="Bois", linewidth=2, linestyle="--")
ax2.axhline(80, color="red", linestyle=":", linewidth=1, label="Soupe (80°C)")
ax2.axhline(21, color="green", linestyle=":", linewidth=1, label="Ambiante (21°C)")
ax2.set_xlabel("Position le long du manche x (cm)")
ax2.set_title(f"Méthode Implicite à t = {T} s")
ax2.grid(True, linestyle=":", alpha=0.7)
ax2.legend()

plt.tight_layout()
plt.savefig("images/comparaison_methodes.png", dpi=200)
plt.show()