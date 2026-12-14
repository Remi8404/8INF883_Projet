| Méthode | Accuracy | F1 macro | Accuracy par personne (moy. ± écart-type) | Entraînement total (s) |
|---|---|---|---|---|
| MediaPipe + MLP | 0.780 | 0.797 | 0.780 ± 0.179 | 4 |
| CNN resnet18 affiné | 0.624 | 0.614 | 0.624 ± 0.064 | 143 |

Vitesse d'inférence (cpu) :

| Pipeline | ms / image | images / s |
|---|---|---|
| MediaPipe + MLP | 40.9 | 24.4 |
| MediaPipe + recadrage + resnet18 | 87.4 | 11.4 |
| resnet18 seul (image entière) | 123.4 | 8.1 |
| MediaPipe + recadrage + mobilenet_v3_small | 82.0 | 12.2 |
| mobilenet_v3_small seul (image entière) | 111.8 | 8.9 |