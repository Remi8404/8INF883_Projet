| Méthode | Accuracy | F1 macro | Accuracy par personne (moy. ± écart-type) | Entraînement total (s) |
|---|---|---|---|---|
| MediaPipe + MLP | 0.689 | 0.679 | 0.689 ± 0.191 | 1 |
| CNN resnet18 affiné | 0.689 | 0.681 | 0.689 ± 0.166 | 12 |

Vitesse d'inférence (cpu) :

| Pipeline | ms / image | images / s |
|---|---|---|
| MediaPipe + MLP | 31.8 | 31.5 |
| MediaPipe + recadrage + resnet18 | 73.9 | 13.5 |
| resnet18 seul (image entière) | 107.7 | 9.3 |
| MediaPipe + recadrage + mobilenet_v3_small | 68.9 | 14.5 |
| mobilenet_v3_small seul (image entière) | 97.9 | 10.2 |