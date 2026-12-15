"""
TP 1 - Échantillonnage et quantification d'une image (Cameraman.jpg)
Choix : quantification au milieu de chaque intervalle, taille mémoire dans les titres.
"""
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

DOSSIER = os.path.dirname(os.path.abspath(__file__))
AFFICHAGE = (512, 512)

img = cv2.imread(os.path.join(DOSSIER, "Cameraman.jpg"), cv2.IMREAD_GRAYSCALE)
if img is None:
    raise FileNotFoundError("Cameraman.jpg introuvable dans " + DOSSIER)

plt.imshow(img, cmap="gray", vmin=0, vmax=255)
plt.title(f"Cameraman ({img.shape[1]}×{img.shape[0]})")
plt.axis("off")
plt.show()


def echantillonner(image, n):
    """Réduit à n x n puis ré-agrandit au plus proche voisin."""
    petite = cv2.resize(image, (n, n), interpolation=cv2.INTER_NEAREST)
    return cv2.resize(petite, AFFICHAGE, interpolation=cv2.INTER_NEAREST)


def quantifier(image, k):
    """k niveaux : chaque pixel prend la valeur du milieu de son intervalle."""
    pas = 256 // k
    if pas == 1:
        return image
    return ((image // pas) * pas + pas // 2).astype(np.uint8)


fig, axes = plt.subplots(2, 4, figsize=(16, 9))

for j, n in enumerate([512, 128, 32, 16]):
    axes[0, j].imshow(echantillonner(img, n), cmap="gray", vmin=0, vmax=255)
    axes[0, j].set_title(f"{n}×{n} pixels\n({n * n / 1024:g} Ko)")

for j, k in enumerate([256, 16, 4, 2]):
    bits = int(np.log2(k))
    axes[1, j].imshow(quantifier(img, k), cmap="gray", vmin=0, vmax=255)
    axes[1, j].set_title(f"{k} niveaux ({bits} bit{'s' if bits > 1 else ''})")

for ax in axes.ravel():
    ax.set_xticks([]); ax.set_yticks([])
axes[0, 0].set_ylabel("Échantillonnage", fontweight="bold")
axes[1, 0].set_ylabel("Quantification", fontweight="bold")
plt.tight_layout(h_pad=2)
plt.savefig(os.path.join(DOSSIER, "resultat_tp1.png"), dpi=90)

print("""
RÉPONSE
=======
Moins de pixels : l'image devient pixelisée. Les détails fins disparaissent
d'abord, puis il ne reste que des blocs ; à 16x16 on reconnaît à peine le sujet.

Moins de niveaux de gris : les contours restent nets mais les nuances
disparaissent. À 16 niveaux, peu de différence ; à 4, des aplats ; à 2, une
simple silhouette. Des bandes apparaissent dans le ciel (faux contours).

Différence : l'échantillonnage dégrade la précision spatiale (où), la
quantification la précision des intensités (combien). L'œil supporte bien
moins de niveaux de gris, beaucoup moins une perte de pixels.
""")
plt.show()
