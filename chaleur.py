import numpy as np
import matplotlib.pyplot as plt
from scipy import sparse as sps
from scipy.sparse import linalg as spla

a = 0
b = 0.20  # Une cuillère fait approximativement 20cm donc 0.20m
T = 600  # 600 secondes
alpha_metal = 3.8e-6
alpha_bois = 2.27e-7
N = 100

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


solution_T_metal = resolution_explicite(alpha_metal, N, a, b)
solution_T_bois = resolution_explicite(alpha_bois, N, a, b)

print(f"Solution au temps {T}s pour une cuillère en métal : \n{solution_T_metal}\n\n")
print(f"Solution au temps {T}s pour une cuillère en bois : \n{solution_T_bois}\n")

x = np.linspace(a, b, N + 2)

plt.figure(figsize=(8, 5))
plt.plot(x * 100, solution_T_metal, label="Inox (metal)", linewidth=2)
plt.plot(x * 100, solution_T_bois, label="Bois", linewidth=2, linestyle="--")

plt.axhline(80, color="red", linestyle=":", linewidth=1, label="Soupe (80°C)")
plt.axhline(21, color="green", linestyle=":", linewidth=1, label="Ambiante (21°C)")

plt.xlabel("Position le long du manche x (cm)")
plt.ylabel("Temperature (°C)")
plt.title(f"Profil de temperature dans le manche a t = {T} s")
plt.grid(True, linestyle=":", alpha=0.7)
plt.legend()
plt.tight_layout()
plt.savefig("images/temperatures.png", dpi=200)
plt.show()