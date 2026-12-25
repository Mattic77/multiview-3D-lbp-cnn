# multiview-3D-lbp-cnn

**Auteur :** Younes Hadli · **GitHub :** [@Mattic77](https://github.com/Mattic77)

TP de classification d'objets 3D à partir de rendus composites six vues.
Le dépôt contient trois protocoles reproductibles : LBP global et sept
métriques, LBP spatial/multi-rayon avec trois modes couleur, puis un petit CNN
entraîné de zéro sur les images couleur. Les études partagent le manifeste, les
rendus et les utilitaires du dossier `common/`.

## Données requises

Les modèles Google Scanned Objects ne sont pas inclus dans ce dépôt. Le jeu de
données contient plus de 1 000 modèles et reste soumis à sa licence
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Récupérez les objets
depuis [Google Scanned Objects](https://research.google/blog/scanned-objects-by-google-research-a-dataset-of-3d-scanned-common-household-items/)
et organisez **les 128 objets sélectionnés** dans cinq dossiers de catégories :

```text
data/models/
  shoes/                 # fichiers .obj, .ply, .stl, .glb, .gltf, .dae ou .off
  bottles_cans_cups/
  bags/
  board_games/
  action_figures/
```

Le choix/catégorisation des 128 modèles est une étape manuelle : le corpus
original ne fournit pas directement ce découpage en cinq classes. Le manifeste
stratifié place 34 modèles en test et le reste en entraînement. Les noms des
fichiers doivent être uniques à l'intérieur d'une catégorie.

## Installation et exécution

Python 3.10 ou supérieur :

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python 01-objets3d-lbp\prepare_manifest.py --test-size 34 --seed 42
python 01-objets3d-lbp\render_multiview.py
python 01-objets3d-lbp\classify_lbp.py
python 02-objets3d-lbp-multiechelle\compare_lbp.py
```

Pour l'étude CNN, installer PyTorch adapté à la machine depuis
[pytorch.org](https://pytorch.org/get-started/locally/), puis :

```powershell
python -m pip install -r requirements-cnn.txt
python 03-objets3d-cnn\train_cnn.py --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 30
```

Les résultats sont écrits dans le sous-dossier `resultats` de chaque étude.
La configuration de rendu hors écran utilise pyrender/OpenGL ; un pilote
graphique compatible est nécessaire. Les données et les rendus sont ignorés
par Git et ne sont pas envoyés au dépôt distant.

## Reproductibilité des résultats annoncés

Les taux reproduits dans [followme.md](followme.md) sont les valeurs fournies
dans le cahier des charges, et **n'ont pas été recalculés** dans cet
environnement : les fichiers du dataset ne sont pas présents. Le code écrit
les mesures effectivement obtenues sur le manifeste choisi ; celles-ci peuvent
différer selon les modèles et le rendu. Le split aléatoire est fixé par défaut
à 42, mais ne garantit pas de reproduire un manifeste historique absent.

Le rapport PDF est généré par :

```powershell
python generate_report.py
```

Tests unitaires :

```powershell
python -m unittest discover -s tests -v
```
