# Cryptographie quantique : les systèmes actuels sont-ils menacés ?

Projet de fin de module du cours de cryptographie (8INF874) à l'UQAC, réalisé par **Kélian BANCO** et **Marie-Steffie LAPÔTRE**, encadré par Oussama EL BOUJJADIA (automne 2026).

Le projet étudie l'impact de l'informatique quantique sur la cryptographie actuelle. Le rapport présente la théorie, l'état de l'art 2026 et la standardisation NIST. Le code simule trois expériences avec Qiskit.

## Contenu

| Élément | Description |
|---|---|
| `Rapport.pdf` | Rapport complet du projet |
| `code/teleportation.py` | Simulation de la téléportation quantique (brique d'un répéteur quantique) |
| `code/shor_simulation.py` | Algorithme de Shor : factorisation d'un RSA (N = 15, 21) et déchiffrement d'un message |
| `code/grover_simulation.py` | Algorithme de Grover : recherche de 1, 4 ou 8 clés parmi 64 |
| `code/images/` | Schémas, résultats et animations générés par les scripts |

## Installation

Python 3 est requis.

```bash
pip install qiskit qiskit-aer matplotlib numpy pillow
```

## Utilisation

Depuis le dossier `code/` :

```bash
# Téléportation quantique
python teleportation.py --theta 1.2 --phi 0.9 --outcome 11

# Shor sur un RSA jouet
python shor_simulation.py                    # N = 15
python shor_simulation.py --N 21 --msg BAC

# Grover : k clés cibles parmi n
python grover_simulation.py -n 64 -k 4
python grover_simulation.py -n 64 -k 4 --targets 5 17 42 63
```

Chaque script accepte d'autres options, visibles avec `--help`. Les scripts de téléportation et de Shor ont aussi `--no-show`, qui n'ouvre pas la fenêtre graphique.

> Les simulations tournent sur de très petites instances (N et nombre de clés minuscules) pour rester rapides sur un ordinateur classique.