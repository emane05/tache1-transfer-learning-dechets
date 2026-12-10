# Classification automatique des déchets par Transfer Learning

> **Projet de groupe – Tâche 1** · Master Big Data et Systèmes Intelligents (BDSI) · Faculté des Sciences Dhar El Mehraz, Fès
> Comparaison de **ResNet50**, **EfficientNet-B0** et **MobileNetV3-Large** pour classer des images de déchets en **12 classes**.

| 15 515 images | 12 classes | 3 architectures | 2 phases d'entraînement | Meilleure accuracy test : **97,29 %** |
|:-:|:-:|:-:|:-:|:-:|

## Sommaire

1. [Contexte et objectifs](#1-contexte-et-objectifs)
2. [Dataset](#2-dataset)
3. [Méthodologie](#3-méthodologie)
4. [Implémentation](#4-implémentation)
5. [Résultats](#5-résultats)
6. [Analyse et discussion](#6-analyse-et-discussion)
7. [Limites](#7-limites)
8. [Conclusion et perspectives](#8-conclusion-et-perspectives)
9. [Reproduire les résultats](#9-reproduire-les-résultats)
10. [Structure du dépôt](#10-structure-du-dépôt)
11. [Références](#11-références)

---

## 1. Contexte et objectifs

Le tri des déchets est une étape décisive du recyclage, mais le tri manuel est lent, coûteux et sujet à l'erreur. Ce projet étudie comment la vision par ordinateur peut **reconnaître automatiquement le type d'un déchet à partir d'une photo**.

Entraîner un réseau profond à partir de zéro exige beaucoup de données et de calcul. On utilise donc le **transfert d'apprentissage** (*Transfer Learning*) : on réutilise des réseaux déjà entraînés sur ImageNet (1,28 million d'images, 1 000 classes) et on les adapte à notre problème.

**Question posée** : une stratégie en deux phases (extraction de caractéristiques puis fine-tuning) permet-elle de classer fiablement ces images, et quelle architecture offre le meilleur compromis entre précision, taille et rapidité ?

**Ce qui a été réalisé** :
- un pipeline complet et reproductible (données → prétraitement → entraînement → évaluation) sous PyTorch ;
- trois architectures comparées dans un protocole strictement identique ;
- une évaluation multi-métriques : accuracy, precision, recall, F1 (macro et pondéré), IoU / mIoU, matrices de confusion, temps et nombre de paramètres ;
- une analyse des erreurs et des limites de l'étude.

![Architecture globale de la solution](docs/images/f_global.png)
*Figure 1 – Architecture globale de la solution : données, trois modèles, entraînement en deux phases, évaluation.*

---

## 2. Dataset

**[Garbage Classification (12 classes)](https://www.kaggle.com/datasets/mostafaabla/garbage-classification)** – publié sur Kaggle par Mostafa Abla. Les images sont rangées dans un sous-dossier par classe. Le jeu n'est **pas inclus** dans ce dépôt (il se télécharge sur Kaggle).

- **15 515 images**, **12 classes**.
- Découpage **stratifié** (chaque classe garde ses proportions), graine 42 :

| Jeu | Images | Part |
|---|---:|---:|
| Entraînement | 10 860 | 70 % |
| Validation | 2 327 | 15 % |
| Test | 2 328 | 15 % |

![Répartition train / validation / test](docs/images/f_split.png)
*Figure 2 – Répartition des 15 515 images.*

### Les 12 classes

| Classe | Description | Images de test | Part |
|---|---|---:|---:|
| `battery` | Piles et batteries | 142 | 6,1 % |
| `biological` | Déchets organiques | 148 | 6,4 % |
| `brown-glass` | Verre brun | 91 | 3,9 % |
| `cardboard` | Carton | 134 | 5,8 % |
| `clothes` | Vêtements | 799 | 34,3 % |
| `green-glass` | Verre vert | 94 | 4,0 % |
| `metal` | Métal (canettes, boîtes) | 115 | 4,9 % |
| `paper` | Papier | 158 | 6,8 % |
| `plastic` | Plastique | 130 | 5,6 % |
| `shoes` | Chaussures | 297 | 12,8 % |
| `trash` | Déchets divers non recyclables | 104 | 4,5 % |
| `white-glass` | Verre blanc (transparent) | 116 | 5,0 % |

### Déséquilibre des classes

![Distribution des classes](results/figures/distribution_classes.png)
*Figure 3 – Distribution des classes (sortie du notebook).*

Le jeu est **déséquilibré** : `clothes` représente à elle seule environ **34 %** des images, alors que `brown-glass` n'en représente qu'environ **4 %** (rapport d'environ 8,8 : 1). Conséquences :
- un classifieur qui répondrait toujours « clothes » atteindrait déjà ≈ 34 % d'accuracy ;
- l'**accuracy seule est trompeuse** : on suit aussi le **F1 macro** et le **mIoU**, qui donnent le même poids à chaque classe ;
- le découpage doit être **stratifié**.

![Exemples d'images et prédictions](results/figures/exemples_predictions.png)
*Figure 4 – Exemples d'images du jeu de test avec classe réelle et classe prédite par ResNet50 (sortie du notebook). Ce lot ne contient que 4 classes sur 12 et ne représente pas les erreurs du modèle.*

---

## 3. Méthodologie

### 3.1 Principe du transfert d'apprentissage

Les premières couches d'un réseau détectent des motifs **généraux** (contours, couleurs, textures) qui servent aussi pour les déchets. Seules les dernières couches sont spécifiques à ImageNet. On garde donc le réseau pré-entraîné (*backbone*) et on **remplace sa couche de classification** (1 000 classes) par une nouvelle couche à **12 classes**.

![Principe du transfert d'apprentissage](docs/images/f_tl.png)
*Figure 5 – Le backbone pré-entraîné est réutilisé ; seule la tête de classification est remplacée.*

### 3.2 Prétraitement et augmentation de données

![Prétraitement](docs/images/f_preproc.png)
*Figure 6 – Transformations appliquées à l'entraînement (aléatoires) et à la validation / test (déterministes).*

| | Entraînement | Validation et test |
|---|---|---|
| Recadrage | `RandomResizedCrop(224, scale=(0.7, 1.0))` | `Resize(255)` puis `CenterCrop(224)` |
| Géométrie | Flip horizontal, rotation ±15° | aucune |
| Couleur | `ColorJitter(0.2, 0.2, 0.2)` | aucune |
| Normalisation | moyenne/écart-type ImageNet | moyenne/écart-type ImageNet |

L'**augmentation de données** crée à chaque époque une version légèrement différente de chaque image : elle limite le surapprentissage et rend le modèle robuste aux changements de cadrage, d'orientation et d'éclairage. Elle n'est **jamais** appliquée à la validation et au test, pour que l'évaluation soit reproductible.

![Illustration de la data augmentation](docs/images/f_augment.png)
*Figure 7 – Illustration de l'augmentation sur une image du jeu de test (schéma explicatif : transformations de même nature que celles du code, paramètres illustratifs).*

### 3.3 Les trois architectures

| Modèle | Idée principale | Adaptation de la tête dans le code | Paramètres (12 classes) |
|---|---|---|---:|
| **ResNet50** | Connexions résiduelles, blocs *bottleneck* (3-4-6-3) | `fc` → `Dropout(0.3)` + `Linear(2048 → 12)` | 23,5 M |
| **EfficientNet-B0** | Blocs MBConv + Squeeze-and-Excitation, mise à l'échelle composée | `classifier[1]` → `Linear(1280 → 12)` | 4,0 M |
| **MobileNetV3-Large** | Convolutions séparables, blocs *bneck* + SE + h-swish | `classifier[3]` → `Linear(1280 → 12)` | 4,2 M |

Les trois modèles sont chargés avec les poids ImageNet par défaut de torchvision (`weights=DEFAULT`).

<details>
<summary><b>Voir les schémas détaillés des trois architectures</b></summary>

![ResNet50](docs/images/f_resnet.png)
*Architecture de ResNet50 et bloc bottleneck avec connexion résiduelle.*

![EfficientNet-B0](docs/images/f_effnet.png)
*Architecture d'EfficientNet-B0 et bloc MBConv.*

![MobileNetV3-Large](docs/images/f_mobilenet.png)
*Architecture de MobileNetV3-Large et bloc bneck.*

</details>

### 3.4 Entraînement en deux phases

![Feature extraction et fine-tuning](docs/images/f_phases.png)
*Figure 8 – Phase 1 : seule la tête est entraînée. Phase 2 : tout le réseau est entraîné avec un taux d'apprentissage plus faible.*

| | Phase 1 – Feature extraction | Phase 2 – Fine-tuning |
|---|---|---|
| Paramètres entraînés | Tête de classification seule | Tout le réseau |
| Époques | 5 | 10 |
| Learning rate | 1e-3 | 1e-4 |
| Objectif | Initialiser correctement la nouvelle tête sans perturber les poids pré-entraînés | Adapter finement les filtres au domaine « déchets » |

Réglages communs : optimiseur **AdamW** (weight decay 1e-4), **cosine annealing** du learning rate dans chaque phase, **label smoothing** 0,1, **précision mixte** (AMP), batch de 32, graine 42. Le **meilleur point** (accuracy de validation la plus élevée sur les 15 époques) est conservé et utilisé pour le test.

### 3.5 Métriques d'évaluation

| Métrique | Ce qu'elle mesure |
|---|---|
| **Accuracy** | Proportion d'images correctement classées |
| **Precision** | Parmi les images prédites dans une classe, proportion qui l'est vraiment |
| **Recall** | Parmi les images réellement d'une classe, proportion retrouvée |
| **F1-score** | Moyenne harmonique de precision et recall. *Macro* : même poids pour chaque classe. *Pondéré* : pondéré par l'effectif |
| **IoU / mIoU** | `TP / (TP + FP + FN)` par classe, puis moyenne. Calculée ici à partir de la matrice de confusion (équivaut à `F1 / (2 − F1)`) |
| **Matrice de confusion** | Visualise quelles classes sont confondues |
| **Top-5 accuracy** | La bonne classe figure parmi les 5 plus probables |

> L'IoU est surtout une métrique de détection et de segmentation (Tâches 2 et 3 du projet). En classification, elle apporte la même information que le F1 mais permet une comparaison homogène entre les tâches.

---

## 4. Implémentation

**Environnement** : notebook Kaggle avec accélérateur GPU, Python, PyTorch.

**Bibliothèques** : `torch`, `torchvision` (modèles pré-entraînés, transformations, `ImageFolder`), `scikit-learn` (`train_test_split`, métriques), `numpy`, `pandas`, `matplotlib`, `seaborn`.

**Organisation du code** (7 blocs dans le notebook) :

| Bloc | Contenu |
|---|---|
| 0 | Imports |
| 1 | Configuration (`CFG`), graine, détection du GPU |
| 2 | Chargement des données, split stratifié 70/15/15, DataLoaders |
| 3 | `build_model()` et `set_trainable()` : chargement du modèle et remplacement de la tête |
| 4 | Entraînement (`fit`), prédiction, calcul des métriques, graphiques |
| 5 | Boucle sur les trois modèles |
| 6–7 | Tableau comparatif et exemples de prédictions |

**Détails d'implémentation à connaître** :
- Pour ResNet50, la « tête » entraînée en phase 1 est `fc`. Pour EfficientNet-B0 et MobileNetV3, c'est **tout le `classifier`** : en phase 1, la couche pré-entraînée `Linear(960 → 1280)` de MobileNetV3 est donc aussi mise à jour.
- Le code est écrit pour un seul GPU ; l'option « T4 × 2 » de Kaggle est activée mais un seul GPU est réellement utilisé.

---

## 5. Résultats

### 5.1 Résultats globaux (jeu de test, 2 328 images jamais vues)

| Modèle | Accuracy | Top-5 | Precision macro | Recall macro | F1 macro | F1 pondéré | mIoU |
|---|---:|---:|---:|---:|---:|---:|---:|
| **ResNet50** | **0,9729** | 0,9983 | **0,9686** | **0,9696** | **0,9689** | **0,9729** | **0,9401** |
| EfficientNet-B0 | 0,9708 | 0,9987 | 0,9637 | 0,9647 | 0,9638 | 0,9709 | 0,9310 |
| MobileNetV3-Large | 0,9691 | 1,0000 | 0,9623 | 0,9637 | 0,9629 | 0,9691 | 0,9294 |

![Comparaison des métriques](docs/images/f_compare.png)
*Figure 9 – Comparaison des métriques globales (axe vertical tronqué à 0,92 pour rendre les écarts visibles).*

**Lecture** : les trois modèles dépassent 96,9 % d'accuracy. ResNet50 est en tête sur l'accuracy, la precision, le recall, le F1 et le mIoU (pas sur le top-5, où les trois modèles sont à égalité pratique), mais l'écart avec les autres est faible : environ **5 images** sur 2 328 par rapport à EfficientNet-B0 et **9 images** par rapport à MobileNetV3. Au total, ResNet50 se trompe sur ≈ 63 images, EfficientNet-B0 sur ≈ 68 et MobileNetV3 sur ≈ 72.

### 5.2 Coût computationnel

| Modèle | Paramètres | Temps d'entraînement (15 époques) | Inférence |
|---|---:|---:|---:|
| ResNet50 | 23,5 M | 13,5 min | 3,94 ms / image |
| EfficientNet-B0 | **4,0 M** | **11,4 min** | **2,80 ms / image** |
| MobileNetV3-Large | 4,2 M | 11,7 min | **2,80 ms / image** |

![Compromis précision, rapidité, taille](docs/images/f_tradeoff.png)
*Figure 10 – Précision en fonction de la rapidité (taille des bulles proportionnelle au nombre de paramètres) et durée d'entraînement.*

EfficientNet-B0 est **≈ 5,9 fois plus léger** que ResNet50, **29 % plus rapide** à l'inférence et **16 % plus rapide** à entraîner, pour une perte d'accuracy de seulement **0,21 point**.

### 5.3 Courbes d'apprentissage

| ResNet50 | MobileNetV3-Large |
|---|---|
| ![Courbes ResNet50](results/figures/resnet50_courbes.png) | ![Courbes MobileNetV3](results/figures/mobilenet_v3_large_courbes.png) |

*Figure 11 – Loss et accuracy (entraînement et validation). La ligne pointillée marque le passage de la phase 1 à la phase 2 (fine-tuning).*

| | Fin de phase 1 (val.) | Fin de phase 2 (val.) | Entraînement final | Val. loss finale |
|---|---:|---:|---:|---:|
| ResNet50 | 0,945 | 0,975 | 0,999 | 0,597 |
| MobileNetV3-Large | 0,949 | 0,977 (max 0,978) | 0,999 | 0,613 |

- Le **fine-tuning apporte environ +3 points** d'accuracy de validation (≈ 0,945 → 0,975 pour ResNet50 ; ≈ 0,949 → 0,977 pour MobileNetV3) : adapter tout le réseau est clairement bénéfique.
- L'écart entre accuracy d'entraînement (0,999) et de validation (≈ 0,975) montre un **surapprentissage modéré** (≈ 2,4 points), mais la loss de validation reste stable et ne remonte pas.
- La loss d'entraînement se stabilise vers 0,55 : c'est proche du minimum théorique (≈ 0,526) imposé par le *label smoothing* à 0,1 sur 12 classes, ce qui est normal et ne signifie pas que le modèle n'apprend plus.

### 5.4 Matrices de confusion (normalisées par ligne)

| ResNet50 | MobileNetV3-Large |
|---|---|
| ![Matrice ResNet50](results/figures/resnet50_confusion.png) | ![Matrice MobileNetV3](results/figures/mobilenet_v3_large_confusion.png) |

*Figure 12 – Matrices de confusion sur le jeu de test. La diagonale (rappel par classe) est très marquée pour les deux modèles.*

### 5.5 Résultats par classe

<details>
<summary><b>ResNet50 – précision, rappel, F1 et IoU par classe</b></summary>

| Classe | Precision | Recall | F1 | IoU* | Support |
|---|---:|---:|---:|---:|---:|
| battery | 0,959 | 0,993 | 0,976 | 0,953 | 142 |
| biological | 0,980 | 0,973 | 0,976 | 0,953 | 148 |
| brown-glass | 0,989 | 1,000 | 0,995 | 0,990 | 91 |
| cardboard | 0,977 | 0,970 | 0,974 | 0,949 | 134 |
| clothes | 0,994 | 0,980 | 0,987 | 0,974 | 799 |
| green-glass | 0,979 | 0,989 | 0,984 | 0,969 | 94 |
| metal | 0,957 | 0,957 | 0,957 | 0,918 | 115 |
| paper | 0,962 | 0,949 | 0,955 | 0,914 | 158 |
| plastic | 0,952 | 0,915 | 0,933 | 0,874 | 130 |
| shoes | 0,939 | 0,987 | 0,962 | 0,927 | 297 |
| trash | 0,963 | 0,990 | 0,976 | 0,953 | 104 |
| white-glass | 0,973 | 0,931 | 0,952 | 0,908 | 116 |
| **Macro** | **0,969** | **0,970** | **0,969** | **0,940** | 2 328 |

</details>

<details>
<summary><b>MobileNetV3-Large – précision, rappel, F1 et IoU par classe</b></summary>

| Classe | Precision | Recall | F1 | IoU* | Support |
|---|---:|---:|---:|---:|---:|
| battery | 0,979 | 0,986 | 0,982 | 0,965 | 142 |
| biological | 0,973 | 0,966 | 0,969 | 0,940 | 148 |
| brown-glass | 0,989 | 0,989 | 0,989 | 0,978 | 91 |
| cardboard | 0,956 | 0,978 | 0,967 | 0,936 | 134 |
| clothes | 0,994 | 0,981 | 0,987 | 0,974 | 799 |
| green-glass | 0,979 | 1,000 | 0,989 | 0,978 | 94 |
| metal | 0,930 | 0,930 | 0,930 | 0,869 | 115 |
| paper | 0,956 | 0,956 | 0,956 | 0,916 | 158 |
| plastic | 0,951 | 0,900 | 0,925 | 0,860 | 130 |
| shoes | 0,939 | 0,976 | 0,957 | 0,918 | 297 |
| trash | 0,971 | 0,971 | 0,971 | 0,944 | 104 |
| white-glass | 0,931 | 0,931 | 0,931 | 0,871 | 116 |
| **Macro** | **0,962** | **0,964** | **0,963** | **0,929** | 2 328 |

</details>

\* IoU par classe déduite du F1 publié (IoU = F1 / (2 − F1)) ; les valeurs moyennes retombent sur le mIoU du notebook (0,940 et 0,929). Le rapport par classe d'EfficientNet-B0 ne figure pas dans la sortie sauvegardée du notebook (affichage tronqué) : seules ses métriques globales sont disponibles.

![F1 par classe](docs/images/f_perclass.png)
*Figure 13 – F1-score par classe pour ResNet50 et MobileNetV3-Large (axe tronqué à 0,90).*

---

## 6. Analyse et discussion

**Les classes les plus difficiles** sont `plastic` (F1 de 0,933 pour ResNet50 et 0,925 pour MobileNetV3), `metal`, `white-glass` et `paper`. Les classes de verre coloré (`brown-glass`, `green-glass`), `clothes` et `battery` sont presque parfaitement reconnues (F1 ≥ 0,97).

**Principales confusions** (lues sur les matrices, valeurs arrondies à 0,01) :
- `plastic` est le plus souvent confondu avec `metal`, `shoes`, `trash` (ResNet50) ou `white-glass`, `metal`, `paper`, `trash` (MobileNetV3) ;
- `white-glass` est confondu avec `metal` et `plastic` (jusqu'à 4 % pour MobileNetV3) ;
- `metal` est confondu avec `plastic`, `paper` et `white-glass`.

Ces classes sont celles qui **se ressemblent visuellement** : matériaux transparents, brillants ou réfléchissants, fortement dépendants de l'éclairage. À l'inverse, le verre coloré est facile à identifier grâce à sa couleur.

**Pourquoi la precision de `shoes` est plus faible (0,939)** alors que son rappel est élevé (0,987) : le modèle a tendance à « absorber » des images d'autres classes, surtout de `clothes` (≈ 2 % des 799 images, soit une quinzaine d'images). Comme `clothes` est très grande, une petite fuite relative représente un nombre d'images notable pour la classe `shoes`, bien plus petite.

**Quel modèle choisir ?**
- **ResNet50** est le meilleur sur accuracy, precision, recall, F1 et mIoU. Sa capacité plus grande (23,5 M de paramètres, vecteur de 2 048 caractéristiques) est une explication plausible, mais ce n'est qu'une hypothèse : le notebook ne contient pas d'expérience qui la vérifie.
- **EfficientNet-B0** offre le **meilleur compromis** : accuracy quasi identique (−0,21 point), 5,9 fois moins de paramètres, inférence 29 % plus rapide.
- **MobileNetV3-Large** est aussi léger et rapide qu'EfficientNet-B0, avec une accuracy très légèrement inférieure.

**Prudence statistique** : avec 2 328 images de test, l'erreur-type de l'accuracy est d'environ 0,35 point (intervalle approximatif ±0,7 point à 95 %). Les écarts entre modèles (0,17 à 0,38 point) sont **du même ordre que cette incertitude** : le classement est indicatif, il ne prouve pas que ResNet50 soit réellement supérieur. Sur la validation, MobileNetV3 était même légèrement meilleur (0,977 contre 0,975).

---

## 7. Limites

- **Une seule exécution** (graine 42, un seul découpage) : pas de moyenne sur plusieurs graines ni d'intervalle de confiance.
- **Déséquilibre non traité** : ni pondération de la perte ni sur-échantillonnage.
- **Qualité du dataset non vérifiée** : doublons éventuels entre entraînement et test, erreurs d'étiquetage possibles. Des doublons gonfleraient artificiellement les scores.
- **Temps d'inférence indicatif** : il inclut le chargement et le prétraitement des images. Que deux modèles différents (EfficientNet-B0 et MobileNetV3) affichent exactement 2,80 ms/image suggère que cette mesure est en partie limitée par le chargement des données, pas par le calcul du réseau.
- **Normalisation par lots** : en phase 1, le backbone est « gelé » (poids non optimisés) mais les statistiques internes des couches de normalisation continuent de se mettre à jour, car le modèle reste en mode entraînement.
- **EfficientNet-B0** : courbes, matrice de confusion et rapport par classe absents de la sortie sauvegardée du notebook.
- **Pas d'étude d'ablation** (sans augmentation, sans label smoothing, autres learning rates).

---

## 8. Conclusion et perspectives

Le transfert d'apprentissage en deux phases permet d'atteindre **plus de 96,9 % d'accuracy** sur 12 classes de déchets avec seulement 15 époques d'entraînement, quel que soit le modèle. **ResNet50** obtient les meilleurs scores (accuracy 97,29 %, F1 macro 0,969, mIoU 0,940), tandis qu'**EfficientNet-B0** est le meilleur compromis pour un déploiement léger. Le fine-tuning apporte environ 3 points par rapport à l'extraction de caractéristiques seule, et les erreurs restantes concernent surtout des matériaux visuellement proches (plastique, métal, verre blanc).

**Perspectives** :
- répéter les expériences avec plusieurs graines (ou validation croisée) et tester la significativité des écarts (test de McNemar) ;
- traiter le déséquilibre (perte pondérée, *focal loss*, sur-échantillonnage) ;
- vérifier les doublons et la qualité des étiquettes ;
- expliquer les décisions du modèle avec **Grad-CAM** ;
- fine-tuning progressif (dégel par blocs, learning rates différenciés) et architectures plus récentes (ConvNeXt, Vision Transformer) ;
- évaluer sur un jeu externe (par exemple TrashNet) pour mesurer la robustesse, puis exporter le modèle léger (ONNX, quantification) pour une application embarquée.

---

## 9. Reproduire les résultats

**Sur Kaggle (recommandé, GPU gratuit)** :
1. Créer un notebook et importer `notebooks/tache1_classification.ipynb` (*File > Import Notebook*).
2. Ajouter le dataset *Garbage Classification* de **mostafaabla** dans *Add Input* (filtrer sur « Datasets »).
3. Activer un GPU (*Settings > Accelerator*).
4. Vérifier `DATA_DIR` dans le bloc de configuration, puis *Run All*. L'entraînement complet des trois modèles dure environ 40 minutes.

**En local** :
```bash
pip install -r requirements.txt
# télécharger le dataset depuis Kaggle, puis adapter DATA_DIR dans le bloc de configuration
jupyter notebook notebooks/tache1_classification.ipynb
```

Les paramètres modifiables (époques, learning rates, taille de batch, liste des modèles) sont regroupés dans le dictionnaire `CFG`.

---

## 10. Structure du dépôt

```
.
├── notebooks/
│   └── tache1_classification.ipynb   # notebook exécuté sur Kaggle (code + sorties)
├── src/
│   └── tache1_transfer_learning.py   # même code sous forme de script (cellules `# %%`)
├── results/
│   ├── comparaison_modeles.csv       # métriques globales des 3 modèles
│   └── figures/                      # figures issues du notebook
├── docs/
│   └── images/                       # schémas explicatifs utilisés dans ce README
├── requirements.txt
└── README.md
```

Les schémas de `docs/images/` ont été réalisés pour ce projet ; les figures de `results/figures/` sont les sorties brutes du notebook.

---

## 11. Références

- He, K. et al. (2016). *Deep Residual Learning for Image Recognition.* CVPR.
- Tan, M., Le, Q. V. (2019). *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks.* ICML.
- Howard, A. et al. (2019). *Searching for MobileNetV3.* ICCV.
- Pan, S. J., Yang, Q. (2010). *A Survey on Transfer Learning.* IEEE TKDE, 22(10).
- Yosinski, J. et al. (2014). *How transferable are features in deep neural networks?* NIPS.
- Deng, J. et al. (2009). *ImageNet: A large-scale hierarchical image database.* CVPR.
- Shorten, C., Khoshgoftaar, T. M. (2019). *A survey on Image Data Augmentation for Deep Learning.* Journal of Big Data, 6.
- Loshchilov, I., Hutter, F. (2019). *Decoupled Weight Decay Regularization.* ICLR.
- Abla, M. *Garbage Classification (12 classes)*, jeu de données Kaggle.

---

**Auteure (Tâche 1)** : Imane Boujaj · **Groupe** : *[Safae Wardi , Chaymae Hanini,Yasmine Fatih]* ·
