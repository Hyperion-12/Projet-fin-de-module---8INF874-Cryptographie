"""
Algorithme de Shor (Qiskit) appliqué à un échange RSA "jouet" + visualisation 2D.

Alice publie une clé publique RSA (N, e). Bob lui envoie un message
chiffré. Eve intercepte tout, factorise N avec l'algorithme de Shor simulé,
retrouve la clé privée et déchiffre.


python shor_simulation.py                   # N = 15
python shor_simulation.py --N 21 --msg BAC
python shor_simulation.py --N 15 --a 2 --t 8 --shots 1024

N est très petit pour que la simulation soit rapide. Pour N plus grand, il faut augmenter le nombre de qubits de comptage (--t) et le nombre de mesures (--shots).
"""
import argparse
import math
from fractions import Fraction
from collections import Counter

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import UnitaryGate
from qiskit_aer import AerSimulator

ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


# ---------------------------------------------------------------- RSA jouet
def factor_classically(N):
    for p in range(2, int(N ** 0.5) + 1):
        if N % p == 0:
            return p, N // p
    raise ValueError("N doit être composé")


def make_rsa(N):
    p, q = factor_classically(N)
    phi = (p - 1) * (q - 1)
    e = next(x for x in range(3, phi) if math.gcd(x, phi) == 1)
    d = pow(e, -1, phi)
    return p, q, e, d


def encode(msg, N):
    nums = [ALPHABET.index(c) for c in msg.upper()]
    if max(nums) >= N:
        raise ValueError(f"Avec N = {N}, utilisez les lettres A à "
                         f"{ALPHABET[min(N, 26) - 1]} uniquement.")
    return nums


def decode(nums):
    return "".join(ALPHABET[n] for n in nums)


# ------------------------------------------------------------- Shor (Qiskit)
def classical_order(a, N):
    r, x = 1, a % N
    while x != 1:
        x = (x * a) % N
        r += 1
    return r


def default_a(N):
    for a in range(2, N):
        if math.gcd(a, N) == 1:
            r = classical_order(a, N)
            if r % 2 == 0 and pow(a, r // 2, N) != N - 1:
                return a
    raise ValueError("pas de a valide")


def controlled_modmul(a_pow, N, n):
    """Porte contrôlée : |1>|y> -> |1>|a_pow*y mod N> (qubit 0 = contrôle)."""
    dim = 2 ** (n + 1)
    M = np.zeros((dim, dim))
    for ctrl in (0, 1):
        for y in range(2 ** n):
            new_y = (a_pow * y) % N if (ctrl and y < N) else y
            M[ctrl + 2 * new_y, ctrl + 2 * y] = 1
    return UnitaryGate(M)


def inverse_qft(qc, t):
    for i in range(t // 2):
        qc.swap(i, t - i - 1)
    for j in range(t):
        for m in range(j):
            qc.cp(-math.pi / 2 ** (j - m), m, j)
        qc.h(j)


def run_shor_circuit(N, a, t, shots, seed):
    n = math.ceil(math.log2(N))
    qc = QuantumCircuit(t + n, t)
    qc.h(range(t))
    qc.x(t)                                  
    for k in range(t):
        gate = controlled_modmul(pow(a, 2 ** k, N), N, n)
        qc.append(gate, [k] + list(range(t, t + n)))
    inverse_qft(qc, t)
    qc.measure(range(t), range(t))
    sim = AerSimulator(seed_simulator=seed)
    res = sim.run(transpile(qc, sim), shots=shots, memory=True).result()
    return [int(s, 2) for s in res.get_memory()]


def classical_postprocess(measures, N, a, t):
    """Fractions continues -> r -> facteurs. Retourne aussi les pics."""
    counts = Counter(measures)
    peaks = []
    for x, c in counts.most_common(8):
        fr = Fraction(x, 2 ** t).limit_denominator(N)
        peaks.append((x, c, fr))
    found = None
    for x, c, fr in peaks:
        r = fr.denominator
        for mult in range(1, 4):              # essaie r, 2r, 3r
            rr = r * mult
            if rr > 1 and pow(a, rr, N) == 1 and rr % 2 == 0:
                half = pow(a, rr // 2, N)
                if half != N - 1:
                    for f in (math.gcd(half - 1, N), math.gcd(half + 1, N)):
                        if 1 < f < N:
                            found = dict(x=x, fr=fr, r=rr, half=half,
                                         p=f, q=N // f)
                            break
            if found:
                break
        if found:
            break
    return peaks, found


# ------------------------------------------------------------ Visualisation
def build_animation(ctx):
    N, a, t, e, d = ctx["N"], ctx["a"], ctx["t"], ctx["e"], ctx["d"]
    meas, peaks, f = ctx["meas"], ctx["peaks"], ctx["found"]
    shots = len(meas)
    size = 2 ** t
    K = 10
    stages = {
        0: ["1. Alice publie sa clé publique (N, e) = "
            f"({N}, {e}).", "    Ses facteurs p et q restent secrets.",
            f"2. Bob chiffre « {ctx['msg']} » :", f"    c = {ctx['cipher']}",
            "3. Eve intercepte N, e et c."],
        1: [f"4. Eve lance Shor avec a = {a} :",
            f"    {t} qubits de comptage + {ctx['n']} qubits de travail,",
            "    superposition, exp. modulaire, QFT⁻¹, mesure."],
        2: ["5. Les pics sont à x / 2^t ≈ s / r. Fractions continues :"] +
           [f"    x = {x:>4} → {x}/{size} ≈ {fr}" for x, c, fr in peaks[:4]],
        3: [f"6. r = {f['r']}  (vérif. : {a}^{f['r']} mod {N} = "
            f"{pow(a, f['r'], N)})",
            f"    {a}^(r/2) mod {N} = {f['half']}",
            f"    pgcd({f['half']}-1, {N}) et pgcd({f['half']}+1, {N})",
            f"7. N = {f['p']} × {f['q']}"],
        4: [f"8. φ(N) = {(f['p']-1)*(f['q']-1)} ;  d = e⁻¹ mod φ = {d}",
            f"9. Déchiffrement : c^d mod N → « {ctx['msg']} »",
            "   Clé privée retrouvée : RSA cassé (version jouet)."],
    }
    banners = {0: ("Échange chiffré interceptés", "#1f5fbf"),
               1: ("Eve exécute l'algorithme de Shor", "#b02a2a"),
               2: ("Post-traitement classique", "#b02a2a"),
               3: ("Factorisation de N", "#b02a2a"),
               4: ("Clé privée retrouvée", "#b02a2a")}
    frames = [("s", 0)] * 3 + [("h", k) for k in range(1, K + 1)] + \
             [("s", 2)] * 2 + [("s", 3)] * 2 + [("s", 4)] * 3

    fig = plt.figure(figsize=(11, 6.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.12, 1], width_ratios=[1.25, 1],
                          hspace=0.12, wspace=0.12)
    axb = fig.add_subplot(gs[0, :]); axb.axis("off")
    axh = fig.add_subplot(gs[1, 0])
    axt = fig.add_subplot(gs[1, 1]); axt.axis("off")
    full = np.bincount(meas, minlength=size)
    ymax = full.max() * 1.15

    def update(i):
        kind, k = frames[i]
        stage = 1 if kind == "h" else k
        axb.clear(); axb.axis("off")
        title, col = banners[stage]
        axb.text(0.5, 0.5, f"Shor sur N = {N}  —  {title}", ha="center",
                 va="center", fontsize=15, fontweight="bold", color=col)

        axh.clear()
        if kind == "h":
            shown = int(shots * k / K)
        else:
            shown = shots if stage >= 2 else 0
        cnt = np.bincount(meas[:shown], minlength=size) if shown else \
            np.zeros(size, int)
        axh.bar(np.arange(size), cnt, width=1.0, color="#2e5597")
        axh.set_xlim(-1, size); axh.set_ylim(0, ymax)
        axh.set_xlabel(f"Valeur mesurée x (sur {t} bits, phase = x / {size})")
        axh.set_ylabel("Nombre de mesures")
        axh.set_title(f"Registre de comptage ({shown}/{shots} mesures)",
                      fontsize=11)
        if stage >= 2:
            for x, c, fr in peaks[:4]:
                axh.annotate(f"{fr}", (x, cnt[x]), xytext=(0, 6),
                             textcoords="offset points", ha="center",
                             fontsize=10, fontweight="bold", color="#b02a2a")

        axt.clear(); axt.axis("off")
        axt.set_xlim(0, 1); axt.set_ylim(0, 1)
        y = 0.97
        for s in range(0, stage + 1):
            if s == 1 and kind != "h" and stage == 1:
                pass
            for line in stages[s]:
                if s == 2 and stage < 2:
                    continue
                axt.text(0.0, y, line, fontsize=9.5, va="top",
                         family="DejaVu Sans Mono",
                         color="#1b7a1b" if s == 4 else "#222")
                y -= 0.065
            y -= 0.03
    anim = FuncAnimation(fig, update, frames=len(frames), interval=800,
                         repeat=False)
    return fig, anim, update, len(frames)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, default=15)
    ap.add_argument("--a", type=int, default=None)
    ap.add_argument("--t", type=int, default=8, help="qubits de comptage")
    ap.add_argument("--shots", type=int, default=1024)
    ap.add_argument("--msg", default="CODE")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--no-show", action="store_true")
    args = ap.parse_args()

    N = args.N
    a = args.a or default_a(N)
    p, q, e, d = make_rsa(N)
    msg = args.msg.upper()
    cipher = [pow(m, e, N) for m in encode(msg, N)]
    print(f"[Alice] clé publique (N, e) = ({N}, {e})   (secret : p={p}, q={q}, d={d})")
    print(f"[Bob]   « {msg} » chiffré -> {cipher}")

    n = math.ceil(math.log2(N))
    print(f"[Eve]   Shor : a = {a}, ordre classique (vérification) = "
          f"{classical_order(a, N)}, {args.t}+{n} qubits")
    meas = run_shor_circuit(N, a, args.t, args.shots, args.seed)
    peaks, found = classical_postprocess(meas, N, a, args.t)
    if not found:
        raise SystemExit("Shor a échoué pour cette exécution (probabiliste) : "
                         "relancez avec --seed ou --shots plus grand.")
    print("        pics :", [(x, c, str(fr)) for x, c, fr in peaks[:4]])
    print(f"        r = {found['r']} -> N = {found['p']} x {found['q']}")
    phi = (found['p'] - 1) * (found['q'] - 1)
    d_eve = pow(e, -1, phi)
    plain = decode([pow(c, d_eve, N) for c in cipher])
    print(f"[Eve]   d = {d_eve} -> message déchiffré : « {plain} »")

    ctx = dict(N=N, a=a, t=args.t, n=n, e=e, d=d_eve, msg=plain,
               cipher=cipher, meas=meas, peaks=peaks, found=found)
    fig, anim, update, nf = build_animation(ctx)
    anim.save("shor_simulation.gif", writer="pillow", fps=1.3)
    update(nf - 1)
    fig.savefig("shor_simulation.png", dpi=140, bbox_inches="tight")
    if not args.no_show and matplotlib.get_backend().lower() != "agg":
        plt.show()
