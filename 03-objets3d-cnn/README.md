# Étude 3 — CNN entraîné de zéro

`train_cnn.py` entraîne un réseau convolutionnel compact sur les composites
couleur et évalue le jeu de test pour chaque graine demandée. Le modèle n'est
pas pré-entraîné. Il utilise CUDA si disponible, sinon CPU.

```powershell
python -m pip install -r requirements-cnn.txt
python 03-objets3d-cnn\train_cnn.py --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 30
```

Les scores par graine sont enregistrés dans `resultats/benchmark.csv`.
