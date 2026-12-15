"""
TP 2 - Les différents types d'images
Choix : seuil binaire calculé par Otsu, canaux affichés en couleur pure.
"""
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

DOSSIER = os.path.dirname(os.path.abspath(__file__))

bgr = cv2.imread(os.path.join(DOSSIER, "astronaute.jpg"))
if bgr is None:
    raise FileNotFoundError("astronaute.jpg introuvable dans " + DOSSIER)

rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)       # OpenCV lit en BGR
gris = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
seuil, binaire = cv2.threshold(gris, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)


def canal_seul(image, i):
    """Garde uniquement le canal i (0 = R, 1 = G, 2 = B), les autres à zéro."""
    resultat = np.zeros_like(image)
    resultat[:, :, i] = image[:, :, i]
    return resultat


images = [
    (rgb, "Couleur : 3 × 8 bits"),
    (gris, "Gris : 8 bits"),
    (binaire, f"Binaire : 1 bit (seuil {seuil:.0f})"),
    (canal_seul(rgb, 0), "Canal R"),
    (canal_seul(rgb, 1), "Canal G"),
    (canal_seul(rgb, 2), "Canal B"),
]

fig, axes = plt.subplots(1, 6, figsize=(20, 4.5))
for ax, (im, titre) in zip(axes, images):
    if im.ndim == 2:
        ax.imshow(im, cmap="gray", vmin=0, vmax=255)
    else:
        ax.imshow(im)
    ax.set_title(titre, fontweight="bold")
    ax.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(DOSSIER, "resultat_tp2.png"), dpi=90)

print(f"""
OBSERVATIONS
============
- Couleur : 3 canaux de 8 bits. Gris : 1 canal de 8 bits (3 fois plus léger).
- Binaire : 2 valeurs ; le seuil d'Otsu ({seuil:.0f}) est choisi automatiquement
  selon l'histogramme de l'image.
- La combinaison orange ressort surtout dans le canal R, très peu dans B ;
  le blanc de la navette apparaît dans les 3 canaux, le casque noir dans aucun.
""")
plt.show()
