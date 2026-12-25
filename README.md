# Classification multi-vues d'objets 3D

**Auteur :** Younes Hadli · **GitHub :** [@Mattic77](https://github.com/Mattic77)

TP de classification de cinq categories d'objets 3D a partir de six vues
rendues et concatenees en une image couleur. Le projet compare des descripteurs
LBP a un petit reseau CNN entraine de zero.

## Contenu

- `01-objets3d-lbp/` : LBP global, plus proche voisin et sept distances.
- `02-objets3d-lbp-multiechelle/` : grilles, pyramide, multi-rayon et couleur.
- `03-objets3d-cnn/` : apprentissage et evaluation du CNN sur plusieurs graines.
- `common/` : chargement des images et descripteurs LBP partages.
- `rapport_tp.pdf` : rapport du TP.

## Lancer le TP

Necessite Python 3.10 ou plus recent. Telecharger les modeles Google Scanned
Objects et les ranger dans `data/models/<categorie>/` : `shoes`,
`bottles_cans_cups`, `bags`, `board_games` et `action_figures`. La selection
et l'etiquetage des 128 objets ne sont pas fournis ; les donnees volumineuses
ne sont pas incluses dans le depot.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python 01-objets3d-lbp\prepare_manifest.py --test-size 34 --seed 42
python 01-objets3d-lbp\render_multiview.py
python 01-objets3d-lbp\classify_lbp.py
python 02-objets3d-lbp-multiechelle\compare_lbp.py
```

Pour le CNN, installer PyTorch depuis [pytorch.org](https://pytorch.org/), puis
`python -m pip install -r requirements-cnn.txt` et
`python 03-objets3d-cnn\train_cnn.py`.

Les taux cites dans `followme.md` sont les references du cahier des charges,
pas des mesures recalculees : les modeles et le manifeste d'origine n'etant
pas disponibles, les resultats locaux peuvent varier. Les scripts enregistrent
les mesures et graphiques sous `resultats/`. Pour regenerer le PDF :
`python generate_report.py`. Tests : `python -m unittest discover -s tests -v`.

Les modeles de donnees proviennent de [Google Scanned Objects](https://research.google/blog/scanned-objects-by-google-research-a-dataset-of-3d-scanned-common-household-items/)
(licence indiquee : CC BY 4.0). Les rendre et les redistribuer selon leur
licence.
