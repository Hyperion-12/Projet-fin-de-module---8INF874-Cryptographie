import argparse
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle, Rectangle, FancyArrowPatch
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector, DensityMatrix, partial_trace

# Ordre Qiskit (little-endian) : q0 = ψ d'Alice, q1 = moitié Alice de la
# paire de Bell, q2 = moitié Bob.  Index = q2*4 + q1*2 + q0.


def bloch(rho):
    """Vecteur de Bloch (x, y, z) d'un qubit à partir de sa matrice densité."""
    r = np.asarray(rho.data)
    return np.array([2 * r[0, 1].real, 2 * r[1, 0].imag,
                     (r[0, 0] - r[1, 1]).real])


def reduced(sv, qubit):
    keep = {qubit}
    trace_out = [q for q in range(3) if q not in keep]
    return bloch(partial_trace(DensityMatrix(sv), trace_out))


def project(sv, m0, m1):
    """Projette q0=m0, q1=m1 (mesure de Bell d'Alice) et renormalise."""
    a = sv.data
    bob = np.array([a[0 * 4 + m1 * 2 + m0], a[1 * 4 + m1 * 2 + m0]])
    p = np.linalg.norm(bob) ** 2
    bob = bob / np.sqrt(p)
    out = np.zeros(8, dtype=complex)
    out[0 * 4 + m1 * 2 + m0] = bob[0]
    out[1 * 4 + m1 * 2 + m0] = bob[1]
    return Statevector(out), p


def run(theta, phi, m0, m1):
    prep = QuantumCircuit(3); prep.ry(theta, 0); prep.p(phi, 0)
    bell = QuantumCircuit(3); bell.h(1); bell.cx(1, 2)
    meas = QuantumCircuit(3); meas.cx(0, 1); meas.h(0)
    corr = QuantumCircuit(3)
    if m1: corr.x(2)
    if m0: corr.z(2)

    s0 = Statevector.from_label("000").evolve(prep)
    psi = reduced(s0, 0)                   # état cible
    s1 = s0.evolve(bell)
    s2 = s1.evolve(meas)
    s3, p = project(s2, m0, m1)
    s4 = s3.evolve(corr)
    states = [s0, s1, s2, s3, s4]
    alice = [reduced(s, 0) for s in states]
    bob = [reduced(s, 2) for s in states]
    return psi, alice, bob, p


STEPS = [
    ("Départ", "Alice possède |ψ⟩ (qubit q0). Bob a un qubit vierge |0⟩."),
    ("1. Paire\nde Bell",
     "Alice et Bob partagent une paire intriquée. Seul, le qubit de Bob est "
     "maximalement mixte (flèche nulle)."),
    ("2. CNOT + H\n(Alice)",
     "Alice intrique |ψ⟩ avec sa moitié de paire. Le qubit de Bob reste "
     "mixte : aucune information n'a encore transité."),
    ("3. Mesure d'Alice\n→ 2 bits",
     "Alice mesure q0 et q1 et envoie les 2 bits à Bob. Son |ψ⟩ est détruit "
     "(non-clonage). Bob a maintenant une version déformée de |ψ⟩."),
    ("4. Corrections\nde Bob",
     "Bob applique X si m1 = 1, puis Z si m0 = 1 : il retrouve exactement |ψ⟩."),
]


def draw_disc(ax, title, v, ghost=None, color="#1f5fbf"):
    ax.set_xlim(-1.45, 1.45); ax.set_ylim(-1.6, 1.5)
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.add_patch(Circle((0, 0), 1, fc="#f6f8fc", ec="#555", lw=1.2))
    ax.plot([-1, 1], [0, 0], color="#bbb", lw=0.8)
    ax.plot([0, 0], [-1, 1], color="#bbb", lw=0.8)
    for txt, (x, y) in {"|0⟩": (0, 1.2), "|1⟩": (0, -1.28),
                        "|+⟩": (1.22, 0), "|−⟩": (-1.28, 0)}.items():
        ax.text(x, y, txt, ha="center", va="center", fontsize=9, color="#444")
    if ghost is not None:
        ax.add_patch(FancyArrowPatch((0, 0), (ghost[0], ghost[2]),
                     arrowstyle="-|>", mutation_scale=16, lw=2,
                     ls="--", color="#e08a00", alpha=0.8))
    n = np.linalg.norm(v)
    if n > 1e-6:
        ax.add_patch(FancyArrowPatch((0, 0), (v[0], v[2]),
                     arrowstyle="-|>", mutation_scale=18, lw=2.6,
                     color=color))
    else:
        ax.plot(0, 0, "o", color=color, ms=7)
    info = "état mixte (|r| = 0)" if n < 1e-6 else f"|r| = {n:.2f}   y = {v[1]:+.2f}"
    ax.text(0, -1.5, info, ha="center", fontsize=8.5, color="#333")


def render(fig, axes, k, psi, alice, bob, m0, m1, p):
    for ax in axes["discs"]:
        ax.clear()
    draw_disc(axes["discs"][0], "Qubit d'Alice (q0)", alice[k], color="#7a3db8")
    draw_disc(axes["discs"][1], "Qubit de Bob (q2)", bob[k], ghost=psi)
    ax = axes["top"]
    ax.clear(); ax.axis("off"); ax.set_xlim(0, 5); ax.set_ylim(0, 2.2)
    for i, (name, _) in enumerate(STEPS):
        on = i == k
        ax.add_patch(Rectangle((i + 0.04, 1.15), 0.92, 0.95,
                     fc="#ffe9a8" if on else ("#d8ead8" if i < k else "#eee"),
                     ec="#444" if on else "#aaa", lw=2 if on else 0.8))
        ax.text(i + 0.5, 1.62, name, ha="center", va="center",
                fontsize=8.5, fontweight="bold" if on else "normal")
    ax.text(2.5, 0.62, STEPS[k][1], ha="center", va="center", fontsize=10.5)
    bits = (f"Bits classiques envoyés : m0 m1 = {m0}{m1}   "
            f"(probabilité de cette issue : {p*100:.0f} %)") if k >= 3 else ""
    ax.text(2.5, 0.12, bits, ha="center", fontsize=10, color="#7a3db8",
            fontweight="bold")
    if k == 4:
        f = float(np.dot(bob[4], psi) * 0 + (1 + np.dot(bob[4], psi)) / 2)
        axes["fig"].suptitle(
            f"Téléportation réussie  —  fidélité = {f:.3f}",
            fontsize=13, fontweight="bold", color="#1b7a1b", y=0.995)
    else:
        axes["fig"].suptitle("Téléportation quantique — simulation Qiskit",
                             fontsize=13, fontweight="bold", y=0.995)
    axes["discs"][1].text(1.0, 1.25, "- - - |ψ⟩ cible", fontsize=8,
                          color="#e08a00", ha="right")


def make_fig():
    fig = plt.figure(figsize=(9, 7))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 2.2], hspace=0.15)
    top = fig.add_subplot(gs[0, :])
    discs = [fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]
    return fig, dict(top=top, discs=discs, fig=fig)


def summary_png(theta, phi):
    """Les 4 issues possibles : avant corrections différentes, après identiques."""
    fig, axs = plt.subplots(4, 2, figsize=(6.5, 12))
    for r, (m0, m1) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1)]):
        psi, _, bob, p = run(theta, phi, m0, m1)
        draw_disc(axs[r, 0], f"Issue m0m1 = {m0}{m1}  (p = {p*100:.0f} %)\n"
                  "Bob avant corrections", bob[3], ghost=psi)
        draw_disc(axs[r, 1], "Bob après corrections", bob[4], ghost=psi)
    fig.suptitle("Les 4 issues d'Alice → même état final chez Bob",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig("teleportation_resume.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--theta", type=float, default=1.2,
                    help="angle polaire de |ψ⟩ (rad)")
    ap.add_argument("--phi", type=float, default=0.9,
                    help="phase de |ψ⟩ (rad)")
    ap.add_argument("--outcome", default="11",
                    help="issue de la mesure d'Alice, ex. 10 (m0 m1)")
    ap.add_argument("--no-show", action="store_true")
    a = ap.parse_args()
    m0, m1 = int(a.outcome[0]), int(a.outcome[1])

    print(f"État à téléporter : θ={a.theta}, φ={a.phi}")
    for o0, o1 in [(0, 0), (0, 1), (1, 0), (1, 1)]:
        psi, _, bob, p = run(a.theta, a.phi, o0, o1)
        fid = (1 + np.dot(bob[4], psi)) / 2
        print(f"  issue {o0}{o1} : p = {p:.2f}  fidélité finale = {fid:.6f}")

    psi, alice, bob, p = run(a.theta, a.phi, m0, m1)
    fig, axes = make_fig()
    anim = FuncAnimation(
        fig, lambda k: render(fig, axes, k, psi, alice, bob, m0, m1, p),
        frames=[0, 1, 2, 3, 4, 4], interval=2200, repeat=False)
    anim.save("teleportation_simulation.gif", writer="pillow", fps=0.5)
    render(fig, axes, 4, psi, alice, bob, m0, m1, p)
    fig.savefig("teleportation_simulation.png", dpi=130, bbox_inches="tight")
    summary_png(a.theta, a.phi)
    if not a.no_show and matplotlib.get_backend().lower() != "agg":
        plt.show()