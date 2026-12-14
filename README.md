# Reconnaissance de gestes de la main (LSQ) en temps réel — 8INF883, sujet 4

Deux approches comparées sur le même protocole :

1. **MediaPipe + MLP** (méthode principale) : 21 points-clés de la main (MediaPipe Hand Landmarker),
   normalisation (translation, échelle, rotation), petit MLP.
2. **CNN pré-entraîné affiné** (méthode de référence) : ResNet18 (ou MobileNetV3-small) ImageNet sur des
   recadrages de la main 128×128 : tête seule (transfer learning) puis dernier bloc + tête (fine-tuning).

## Installation

```bash
python -m venv .venv && source .venv/bin/activate     # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```
Le modèle `hand_landmarker.task` (MediaPipe) est téléchargé automatiquement dans `assets/` au premier
lancement (connexion internet requise une fois). Sinon, téléchargez-le à la main et passez `--mp_model`.

## Organisation des données

Par défaut (`--layout person_class`) :

```
donnees/
  Alice/  A/ img1.jpg ...   B/ ...   ...
  Bob/    A/ ...            B/ ...
  ...
```
Le dossier de premier niveau est la **personne**, celui de second niveau le **geste**. Le découpage
est toujours fait **par personne** (aucune personne n'est à la fois en entraînement et en test).
Variante `--layout class_person` : `donnees/<geste>/<personne>_xxx.jpg`.
Il faut au moins 3 personnes (idéalement 5 ou plus) pour avoir train / validation / test séparés.

## Protocole expérimental

Validation croisée **en laissant une personne de côté** (LOPO), découpage déterministe :
pour chaque pli, 1 personne en test, 1 autre en validation (choix du meilleur modèle / arrêt anticipé),
les autres en entraînement. Chaque image est testée exactement une fois ; les métriques sont calculées
sur l'ensemble des prédictions. Graines fixées (`--seed 42`). Une image où MediaPipe ne détecte aucune
main compte comme **une erreur** au test (taux de détection rapporté séparément).

## Commandes (ordre conseillé)

Exemple de commande (pour tester):

```bash
$D="projet/donnees"
$O="projet/output"

python -c "import torch, torchvision, mediapipe, cv2, sklearn, matplotlib; print('imports OK')"

python projet.py --mode extract --data_path $D --output_path $O
python projet.py --mode eval_mlp --data_path $D --output_path $O --mlp_epochs 20
python projet.py --mode eval_cnn --data_path $D --output_path $O --cnn_arch mobilenet_v3_small --cnn_epochs_head 1 --cnn_epochs_ft 1 --cnn_batch 8
python projet.py --mode ablation --data_path $D --output_path $O --mlp_epochs 10
python projet.py --mode robustness --data_path $D --output_path $O --mlp_epochs 10 --cnn_arch mobilenet_v3_small --cnn_epochs_head 1 --cnn_epochs_ft 1 --cnn_batch 8
python projet.py --mode benchmark --data_path $D --output_path $O --bench_images 10
python projet.py --mode compare --data_path $D --output_path $O
python projet.py --mode train_final --method both --data_path $D --output_path $O --mlp_epochs 20 --cnn_arch mobilenet_v3_small --cnn_epochs_head 1 --cnn_epochs_ft 1 --cnn_batch 8
python projet.py --mode demo --method mlp --output_path $O
```

Full command :

```bash
$D="projet/donnees"
$O="projet/output"

python projet.py --mode extract    --data_path $D --output_path $O   # taux de détection + résumé du jeu de données
python projet.py --mode eval_mlp   --data_path $D --output_path $O   # approche 1 (LOPO)
python projet.py --mode eval_cnn   --data_path $D --output_path $O   # approche 2 (LOPO)
python projet.py --mode ablation   --data_path $D --output_path $O   # ablation : niveaux de normalisation + sans augmentation
python projet.py --mode robustness --data_path $D --output_path $O   # luminosité, couleurs, flou, bruit...
python projet.py --mode benchmark  --data_path $D --output_path $O   # images/s de chaque pipeline
python projet.py --mode compare    --data_path $D --output_path $O   # tableau comparatif (comparaison.md)

python projet.py --mode train_final --method mlp --data_path $D --output_path $O
python projet.py --mode demo        --method mlp --output_path $O    # démo webcam (Q pour quitter)

python projet.py --mode all --data_path $D --output_path $O          # tout sauf collecte / démo
```

Options utiles : `--mirror` (vue miroir, fréquent avec les caméras selfie), `--crop none` (CNN sur
l'image entière, sans MediaPipe), `--cnn_arch mobilenet_v3_small`, `--no_pretrained` (CNN from scratch),
`--no_augment`, `--norm_level {none,translation,translation_scale,full}`, `--mlp_hidden 256 128`.
Pour comparer deux configurations, utilisez deux `--output_path` différents.

## Sorties (dans `--output_path`)

| Fichier / dossier | Contenu |
|---|---|
| `log.txt` | journal complet de toutes les exécutions |
| `data_report/` | résumé du jeu de données, taux de détection par classe et par personne |
| `eval_mlp/`, `eval_cnn/` | `results.json` (métriques, plis, temps, matériel, hyperparamètres), `matrice_confusion.png`, `erreurs.png` (exemples mal classés), `courbes_<personne>.png` |
| `ablation/` | `ablation.csv`, `ablation.png` |
| `robustesse/` | `robustesse.csv`, `robustesse.png` |
| `benchmark/benchmark.json` | ms et images/s par étape et par pipeline |
| `comparaison.md` | tableau comparatif prêt pour le rapport |
| `final_mlp.pt`, `final_cnn.pt` | modèles pour la démo (à ne pas inclure dans l'archive) |
| `demo_latence_<méthode>.json` | latence mesurée pendant la démo |

`results.json` contient aussi les **lettres qui se ressemblent** (`similar_letter_pairs`, `top_confusions`).

## Structure du code

```
projet.py            point d'entrée (CLI)
projet/src/data.py          données, découpage par personne, cache des points-clés, recadrages
projet/src/landmarks.py     MediaPipe Hand Landmarker
projet/src/features.py      normalisation et augmentation des points-clés
projet/src/models.py        MLP, CNN pré-entraîné, sauvegarde / chargement
projet/src/train.py         entraînement et prédiction (MLP, CNN)
projet/src/evaluate.py      métriques (accuracy, F1 macro, matrice de confusion...)
projet/src/visualize.py     graphiques et dessin du squelette
projet/src/perturbations.py perturbations d'images (robustesse)
projet/src/experiments.py   LOPO, ablation, robustesse, benchmark, modèle final
projet/src/collect.py       collecte webcam            src/demo.py   démo temps réel
```

## Choix à justifier dans le rapport

- **Normalisation** : l'ablation montre l'apport de chaque étape (la rotation peut nuire aux lettres
  dont l'orientation est discriminante).
- **Augmentation** des points-clés : rotation, inclinaison 3D, échelle, translation, bruit (appliquée
  au jeu d'entraînement uniquement, avant normalisation).
- **AdamW** pour le MLP et le CNN (différent de SGD des tutoriels), `CrossEntropyLoss` sur logits.
- **Transfer learning puis fine-tuning** (Tutoriel 5) : BN gelées pendant l'étape « tête seule ».
- Aucune image perturbée n'est utilisée à l'entraînement : la robustesse mesure la généralisation.

## Limites connues

Le code n'a pas encore été exécuté de bout en bout : signalez toute erreur. Pensez à figer les versions
exactes de `requirements.txt` avec `pip freeze` avant la remise, et à ne pas inclure les poids ni
`assets/` dans l'archive.
