# Étude 2 — LBP spatial, multi-rayon et couleur

`compare_lbp.py` compare les grilles 2x2, 3x3 et 4x4, la pyramide 1x1+2x2,
le LBP multi-rayon et les représentations gris, mosaïque RGB et histogrammes
par canal. Toutes les variantes utilisent le même split test et le plus
proche voisin Chi-2.

```powershell
python 02-objets3d-lbp-multiechelle\compare_lbp.py
```

Les mesures sont enregistrées dans `resultats/comparaison.csv`.
