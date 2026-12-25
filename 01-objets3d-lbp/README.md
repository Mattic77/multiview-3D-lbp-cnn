# Étude 1 — LBP global

Le script `prepare_manifest.py` fabrique un split stratifié par objet depuis
`data/models/<categorie>/`. `render_multiview.py` rend chaque maillage sous six
angles dans un composite 768x128. `classify_lbp.py` compare les histogrammes
LBP globaux par 1-plus-proche-voisin avec L1, L2, Chi-2, intersection,
Bhattacharyya, cosinus et Hellinger.

```powershell
python 01-objets3d-lbp\prepare_manifest.py --test-size 34 --seed 42
python 01-objets3d-lbp\render_multiview.py
python 01-objets3d-lbp\classify_lbp.py
```

La mesure réellement obtenue est enregistrée dans `resultats/metriques.csv`.
