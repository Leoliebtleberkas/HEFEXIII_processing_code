# -*- coding: utf-8 -*-
"""
Created on Fri Nov 27 14:32:17 2026

@author: leopo
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch

# ── Rotationsmatrix um Z-Achse (aus dem Manual) ──────────────────────────────
# | cos α   sin α   0 |
# | -sin α  cos α   0 |
# |  0       0      1 |
def R_z(alpha_deg):
    a = np.radians(alpha_deg)
    return np.array([
        [ np.cos(a), np.sin(a), 0],
        [-np.sin(a), np.cos(a), 0],
        [ 0,         0,         1]
    ])

# ── Testdaten: Einheitsvektor auf der positiven X-Achse ──────────────────────
v0 = np.array([1, 0, 0])

winkel = [0, 30, 60, 90, 180]
farben = ['black', 'royalblue', 'green', 'orange', 'red']

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# ── Linkes Bild: Blick von OBEN (+Z nach unten) ──────────────────────────────
ax = axes[0]
ax.set_title("Blick von oben (+Z → unten)\n"
             "→ positive Rotation ist RECHTS (im Uhrzeigersinn)",
             fontsize=10)
ax.set_xlim(-1.4, 1.4)
ax.set_ylim(-1.4, 1.4)
ax.set_aspect('equal')
ax.axhline(0, color='gray', lw=0.5)
ax.axvline(0, color='gray', lw=0.5)
ax.set_xlabel("X")
ax.set_ylabel("Y")

# Einheitskreis
theta = np.linspace(0, 2*np.pi, 300)
ax.plot(np.cos(theta), np.sin(theta), 'lightgray', lw=1, zorder=0)

for alpha, farbe in zip(winkel, farben):
    v = R_z(alpha) @ v0
    ax.annotate("", xy=(v[0], v[1]), xytext=(0, 0),
                arrowprops=dict(arrowstyle='->', color=farbe, lw=2))
    ax.text(v[0]*1.15, v[1]*1.15, f"α={alpha}°", color=farbe, fontsize=8,
            ha='center', va='center')

# Drehrichtung anzeigen (Pfeil entlang des Kreises, im Uhrzeigersinn)
ax.annotate("", xy=(np.cos(np.radians(-20)), np.sin(np.radians(-20))),
            xytext=(np.cos(np.radians(20)), np.sin(np.radians(20))),
            arrowprops=dict(arrowstyle='->', color='purple', lw=1.5,
                            connectionstyle='arc3,rad=0.3'))
ax.text(1.0, -0.3, "pos.\nRichtung", color='purple', fontsize=8, ha='center')

# ── Rechtes Bild: Blick von UNTEN (-Z nach oben) ─────────────────────────────
ax2 = axes[1]
ax2.set_title("Blick von unten (−Z → oben)\n"
              "→ positive Rotation ist LINKS (gegen den Uhrzeigersinn)",
              fontsize=10)
ax2.set_xlim(-1.4, 1.4)
ax2.set_ylim(-1.4, 1.4)
ax2.set_aspect('equal')
ax2.axhline(0, color='gray', lw=0.5)
ax2.axvline(0, color='gray', lw=0.5)
ax2.set_xlabel("X (gespiegelt)")
ax2.set_ylabel("Y")

ax2.plot(np.cos(theta), np.sin(theta), 'lightgray', lw=1, zorder=0)

for alpha, farbe in zip(winkel, farben):
    v = R_z(alpha) @ v0
    # X-Achse spiegeln (weil wir von unten schauen)
    ax2.annotate("", xy=(-v[0], v[1]), xytext=(0, 0),
                 arrowprops=dict(arrowstyle='->', color=farbe, lw=2))
    ax2.text(-v[0]*1.15, v[1]*1.15, f"α={alpha}°", color=farbe, fontsize=8,
             ha='center', va='center')

# Drehrichtung (gegen den Uhrzeigersinn aus dieser Perspektive)
ax2.annotate("", xy=(np.cos(np.radians(200)), np.sin(np.radians(200))),
             xytext=(np.cos(np.radians(160)), np.sin(np.radians(160))),
             arrowprops=dict(arrowstyle='->', color='purple', lw=1.5,
                             connectionstyle='arc3,rad=0.3'))
ax2.text(-1.0, -0.3, "pos.\nRichtung", color='purple', fontsize=8, ha='center')

# ── Legende & Layout ──────────────────────────────────────────────────────────
patches = [mpatches.Patch(color=f, label=f"α = {a}°")
           for a, f in zip(winkel, farben)]
fig.legend(handles=patches, loc='lower center', ncol=5,
           bbox_to_anchor=(0.5, 0.01), fontsize=9)

fig.suptitle("Rotation um Z-Achse: Matrixkonvention aus dem Manual\n"
             "R_z = [[cos α, sin α, 0], [-sin α, cos α, 0], [0, 0, 1]]",
             fontsize=11, fontweight='bold')
plt.tight_layout(rect=[0, 0.08, 1, 1])
plt.savefig("/mnt/user-data/outputs/rotation_z.png", dpi=150, bbox_inches='tight')
plt.show()
print("Gespeichert: rotation_z.png")

# ── Konsolenausgabe: gedrehte Vektoren ───────────────────────────────────────
print("\nGedrehte Einheitsvektoren (Ausgangsvektor: [1, 0, 0]):")
print(f"{'Winkel':>8}  {'x':>8}  {'y':>8}")
print("-" * 30)
for alpha in [0, 30, 45, 60, 90, 180, 270]:
    v = R_z(alpha) @ v0
    print(f"{alpha:>7}°  {v[0]:>8.4f}  {v[1]:>8.4f}")