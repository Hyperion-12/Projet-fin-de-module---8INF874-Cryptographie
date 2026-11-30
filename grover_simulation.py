"""
Algorithme de Grover pour la recherche 

Objectif : trouver 1 clé sur 64
           trouver 4 clés sur 64
           trouver 8 clés sur 64

python grover_simulation.py -n 64 -k 1
python grover_simulation.py -n 64 -k 4
python grover_simulation.py -n 64 -k 8
python grover_simulation.py -n 64 -k 4 --targets 5 17 42 63


petit environnement virtuel pour tester le code pas appliqué sur de grands nombres
"""

import numpy as np
import matplotlib.pyplot as plt
import math
from matplotlib.animation import FuncAnimation
from qiskit import QuantumCircuit
from qiskit.circuit.library import GroverOperator
from qiskit import transpile
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator

# clés cibles par défaut (on prend les k premières)
CLES_PAR_DEFAUT = [62, 5, 17, 40, 9, 28, 51, 33]
COULEUR_CIBLE = "#c0392b"
COULEUR_AUTRE = "#9db4d8"


#------------------------------------------------- 6 qubits


def run_grover_simulation(t, k, targets):
    n = 2 ** t
    qc = QuantumCircuit(t+1, t)
    qc.x(t) #le dernier pour le passer à 1
    qc.barrier()
    for qubit in range(t+1):
        qc.h(qubit)
    iterations = math.floor(math.pi / 4 * math.sqrt(n / k))
    for _ in range(iterations):
        oracle(qc, t, targets)
        qc.barrier()
        amplification_grover(qc, t)
        qc.barrier()

    qc.h(t)
    qc.measure(range(t), range(t))   # on mesure les t qubits de recherche

    qc.draw(output='mpl', filename='grover_circuit.png')
    return qc, iterations

def oracle(qc, t, targets):
    # une cible = X sur les bits à 0, MCX, X (on répète pour chaque clé)
    for cle in targets:
        zeros = [i for i in range(t) if not (cle >> i) & 1]
        for q in zeros:
            qc.x(q)
        qc.mcx(list(range(t)), t)  #contrôle multiple sur le dernier qubit
        for q in zeros:
            qc.x(q)

def amplification_grover(qc, t):
    for qubit in range(t):
        qc.h(qubit)
    for qubit in range(t):
        qc.x(qubit)
    qc.mcp(math.pi, list(range(t-1)), t-1)
    for qubit in range(t):
        qc.x(qubit)
    for qubit in range(t):
        qc.h(qubit)


#------------------------------------------------- animation (ajout)


def probabilites_par_iteration(t, targets, iterations):
    """Probabilité exacte de chaque clé après 0, 1, ..., iterations itérations
    (même circuit que ci-dessus, sans mesure)."""
    probas = []
    for j in range(iterations + 1):
        qc = QuantumCircuit(t+1)
        qc.x(t)
        for qubit in range(t+1):
            qc.h(qubit)
        for _ in range(j):
            oracle(qc, t, targets)
            amplification_grover(qc, t)
        probas.append(Statevector(qc).probabilities(list(range(t))))
    return np.array(probas)


def animation_grover(n, k, targets, iterations, probas):
    theta = math.asin(math.sqrt(k / n))
    j_max = iterations + 3
    theorie = [math.sin((2 * j + 1) * theta) ** 2 for j in range(j_max + 1)]
    succes = [probas[j][targets].sum() for j in range(iterations + 1)]
    couleurs = [COULEUR_CIBLE if x in targets else COULEUR_AUTRE for x in range(n)]
    ymax = probas.max() * 1.15

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8),
                                   gridspec_kw={"width_ratios": [1.7, 1]})

    def dessiner(j):
        ax1.clear()
        ax2.clear()
        # gauche : probabilité de chaque clé
        ax1.bar(range(n), probas[j], color=couleurs, width=0.85)
        ax1.set_ylim(0, ymax)
        ax1.set_xlim(-1, n)
        ax1.set_xlabel(f"Clé (0 à {n - 1})")
        ax1.set_ylabel("Probabilité de mesure")
        ax1.set_title(f"Itération {j} / {iterations}   —   succès = {succes[j] * 100:.1f} %",
                      fontsize=12, fontweight="bold")
        ax1.axhline(1 / n, color="#555", ls=":", lw=1)
        ax1.legend(handles=[
            plt.Rectangle((0, 0), 1, 1, color=COULEUR_CIBLE, label="clés cibles"),
            plt.Rectangle((0, 0), 1, 1, color=COULEUR_AUTRE, label="autres clés")],
            loc="upper left", fontsize=9)
        # droite : succès selon le nombre d'itérations
        ax2.plot(range(j_max + 1), theorie, "--", color="#888",
                 label="théorie  sin²((2j+1)θ)")
        ax2.plot(range(j + 1), succes[:j + 1], "o-", color=COULEUR_CIBLE,
                 label="simulation")
        ax2.axvline(iterations, color="#2e7d32", ls=":", lw=1.2)
        ax2.text(iterations, 0.05, f" k = {iterations}", color="#2e7d32", fontsize=9)
        ax2.set_ylim(0, 1.05)
        ax2.set_xlim(-0.2, j_max + 0.2)
        ax2.set_xticks(range(j_max + 1))
        ax2.set_xlabel("Nombre d'itérations")
        ax2.set_ylabel("Probabilité de succès")
        ax2.set_title("Succès selon les itérations", fontsize=11)
        ax2.legend(loc="lower right", fontsize=8)
        fig.suptitle(f"Grover : {k} clé(s) parmi {n}", fontsize=14, fontweight="bold")

    frames = list(range(iterations + 1)) + [iterations] * 3
    anim = FuncAnimation(fig, dessiner, frames=frames, interval=1200, repeat=False)
    anim.save("grover_animation.gif", writer="pillow", fps=0.9)
    plt.close(fig)


def figure_resultats(n, k, targets, iterations, counts, shots):
    mesures = np.zeros(n)
    for cle, nb in counts.items():
        mesures[int(cle, 2)] += nb
    succes = mesures[targets].sum() / shots
    couleurs = [COULEUR_CIBLE if x in targets else COULEUR_AUTRE for x in range(n)]

    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.bar(range(n), mesures, color=couleurs, width=0.85)
    ax.set_xlim(-1, n)
    ax.set_xlabel("Clé mesurée")
    ax.set_ylabel(f"Nombre de mesures (sur {shots})")
    ax.set_title(f"Grover : {k} clé(s) parmi {n}, {iterations} itération(s)  —  "
                 f"succès mesuré = {succes * 100:.1f} %", fontsize=12, fontweight="bold")
    for x in targets:
        ax.text(x, mesures[x], str(x), ha="center", va="bottom",
                fontsize=8, color=COULEUR_CIBLE)
    fig.tight_layout()
    fig.savefig("grover_resultats.png", dpi=140)
    plt.close(fig)
    return succes


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Algorithme de Grover pour la recherche")
    parser.add_argument("-n", type=int, default=64, help="Nombre total de clés (par défaut: 64)")
    parser.add_argument("-k", type=int, default=1, help="Nombre de clés à trouver (par défaut: 1)")
    parser.add_argument("--targets", type=int, nargs="+", default=None,
                        help="clés cibles (sinon valeurs par défaut)")
    args = parser.parse_args()

    n = args.n
    k = args.k

    # Calcul du nombre de qubits nécessaires
    t = int(math.ceil(math.log2(n)))

    # Clés à trouver
    targets = args.targets if args.targets else CLES_PAR_DEFAUT[:k]
    assert len(targets) == k and len(set(targets)) == k, "il faut k clés distinctes"
    assert all(0 <= x < n for x in targets), f"clés entre 0 et {n - 1}"

    # Exécution de la simulation de Grover
    qc_grover, iterations = run_grover_simulation(t, k, targets)
    shots = 1024
    sim = AerSimulator()
    counts = sim.run(transpile(qc_grover, sim), shots=shots).result().get_counts()

    # Affichage des résultats
    print(f"Résultats de la simulation de Grover pour n={n} et k={k}:")
    print(f"Clés cibles : {sorted(targets)}  ->  {iterations} itération(s)")
    for key, value in counts.items():
        print(f"Clé: {key}, Nombre de fois trouvée: {value}")   

    # Résultats visuels
    succes = figure_resultats(n, k, targets, iterations, counts, shots)
    print(f"Succès mesuré : {succes * 100:.1f} %")
    probas = probabilites_par_iteration(t, targets, iterations)
    animation_grover(n, k, targets, iterations, probas)

    # Affichage du circuit quantique
    qc_grover.draw(output='mpl', filename='grover_circuit.png')