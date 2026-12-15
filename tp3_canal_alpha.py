"""
TP 3 - Le canal alpha (RGBA)
Choix : la même image RGBA est affichée sur deux fonds (violet et jaune).
"""
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

DOSSIER = os.path.dirname(os.path.abspath(__file__))

bgr = cv2.imread(os.path.join(DOSSIER, "astronaute.jpg"))
if bgr is None:
    raise FileNotFoundError("astronaute.jpg introuvable dans " + DOSSIER)
rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
h, w = rgb.shape[:2]

# Canal alpha : 0 à gauche (transparent) -> 255 à droite (opaque)
alpha = np.tile(np.linspace(0, 255, w), (h, 1)).astype(np.uint8)
rgba = np.dstack((rgb, alpha))


def sur_fond(image_rgba, couleur):
    """résultat = a * image + (1 - a) * fond, avec a = alpha / 255"""
    a = image_rgba[:, :, 3:] / 255.0
    return (a * image_rgba[:, :, :3] + (1 - a) * np.array(couleur)).astype(np.uint8)


fig, axes = plt.subplots(1, 3, figsize=(16, 6.5))
axes[0].imshow(sur_fond(rgba, (120, 60, 170)))
axes[0].set_title("RGBA sur fond violet")
axes[1].imshow(sur_fond(rgba, (240, 200, 60)))
axes[1].set_title("RGBA sur fond jaune")
axes[2].imshow(alpha, cmap="gray", vmin=0, vmax=255)
axes[2].set_title("Canal alpha : 0 = transparent, 255 = opaque")
for ax in axes:
    ax.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(DOSSIER, "resultat_tp3.png"), dpi=90, bbox_inches="tight")

print("""
RÉPONSE
=======
0 = transparent (on ne voit que le fond), 255 = opaque (on ne voit que l'image).

Le canal alpha ne change pas les couleurs de l'image : il règle le mélange
entre l'image et le fond. Ici il augmente de gauche à droite, ce qui crée un
fondu : à gauche on voit le fond, à droite l'image intacte.
Les deux fonds montrent que le rendu final dépend aussi de la couleur du fond.
""")
plt.show()
