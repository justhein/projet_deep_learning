# Reconnaissance des émotions sur MELD : UniMER à petite échelle

Projet Deep Learning ING5 (ECE Paris). On reproduit à petite échelle la méthode UniMER (EMNLP 2026) sur le jeu de données MELD, en texte seul : Gemma-3-270M gelé, adaptateurs LoRA et pooling d'attention par prototypes de classe. On cherche ensuite à améliorer le détecteur **en ne changeant que les données**.

- **Rapport :** [`rapport.pdf`](rapport.pdf) (source : [`rapport.md`](rapport.md))
- **Slides (5 min) :** [`Améliorer un détecteur d'émotions uniquement par les données.pptx`](<Améliorer un détecteur d'émotions uniquement par les données.pptx>)
- **Journal détaillé des entraînements :** [`docs/bilan_entrainements.md`](docs/bilan_entrainements.md)

## Résultats en bref

Test complet de MELD (2 610 énoncés, répartition naturelle). Référence « toujours *neutral* » : 48,1 % d'exactitude, 9,3 % de macro-F1.

| Modèle | Données d'entraînement | Exactitude | Macro-F1 |
|---|---|---|---|
| Consigne : pooling par prototypes (3 graines) | 800 énoncés, déséquilibre naturel | 37,6 ± 1,3 | 26,0 ± 1,1 |
| Consigne : une seule tête d'attention (3 graines) | 800 énoncés, déséquilibre naturel | 33,5 ± 6,2 | 25,8 ± 3,6 |
| Essai 3 : une seule tête + correction de l'a priori | 798 énoncés équilibrés | 50,3 | 34,0 |
| Expérience données, E2 (meilleur modèle) | tout MELD (9 989), échantillonnage équilibré | **59,4** | **44,2** |
| Expérience données, E3-50 | tout MELD + 645 énoncés M3ED traduits | 56,6 | 42,2 |

Conclusion principale : plus de **vraies** données, présentées de façon équilibrée, améliorent nettement la macro-F1 (+13,6 points de E0 à E2). Ajouter des énoncés traduits du chinois (M3ED) la fait baisser : un classifieur reconnaît un texte traduit dans 98,8 % des cas, et le modèle apprend ce raccourci.

## Contenu du dépôt

| Chemin | Contenu |
|---|---|
| `UniMER_CPU_demo_FR.ipynb` | **Notebook de la consigne** (étapes 1 à 6) : données, entrée `[CTX] … [UTT] … [SEP]`, référence gelée + régression logistique, LoRA, pooling par prototypes et référence à une tête, poids de classes, entraînement sur 3 graines, analyse de l'attention, comparaison avec l'article |
| `detection_emotions.ipynb` | Essai 3 : détecteur entraîné sur 798 énoncés équilibrés, comparaison de trois têtes, correction de l'a priori à l'inférence |
| `experience_donnees.ipynb` | Expérience centrée sur les données : E0 à E3 (MELD équilibré, tout MELD, ajout de M3ED traduit), modèle fixe, bootstrap |
| `rapport.md`, `rapport.pdf` | Rapport du projet |
| `docs/bilan_entrainements.md` | Historique et explication détaillée des essais 1 à 3 |
| `data/meld_raw/` | Fichiers MELD originaux (train, dev, test) |
| `data/meld_small/` | Sous-ensembles tirés avec la graine 42 (800 entraînement, 200 dev, 200 test) |
| `data/m3ed/` | Annotations M3ED, 10 520 énoncés traduits en anglais (`traductions.csv`), échantillon à relire |
| `results/` | Résultats du notebook de la consigne (moyennes et écarts-types, F1 par classe, comparaison avec l'article) |
| `results_detection/` | Résultats de l'essai 3 |
| `models/`, `models_detection/` | Poids entraînés (adaptateurs LoRA, têtes de pooling) |
| `essais/` | Archive figée de chaque essai : notebooks exécutés, CSV, figures. `essais/experience_donnees/rapide/` contient le registre, les historiques, les logits de chaque run, `resume.md` et les figures de l'expérience sur les données |

## Ordre de lecture conseillé

1. `UniMER_CPU_demo_FR.ipynb` : la reproduction demandée par l'énoncé.
2. `detection_emotions.ipynb` : premier pas vers un meilleur détecteur (entraînement équilibré).
3. `experience_donnees.ipynb` et `essais/experience_donnees/rapide/resume.md` : l'expérience présentée dans les slides.

Les notebooks sont livrés exécutés : on peut lire tous les résultats sans les relancer.

## Relancer

Environnement testé : Python 3, macOS sur Apple Silicon (MacBook Pro M5, GPU via MPS). Les notebooks tournent aussi sur CPU ou sur GPU CUDA (Colab), mais plus lentement sur CPU.

```bash
pip install -r requirements.txt
jupyter lab
```

- Les notebooks choisissent le périphérique automatiquement (MPS, puis CUDA, puis CPU) et activent `PYTORCH_ENABLE_MPS_FALLBACK=1`.
- Les fichiers MELD sont déjà dans `data/` ; s'ils manquent, les notebooks les téléchargent depuis `declare-lab/MELD`.
- `experience_donnees.ipynb` a deux préréglages : `PRESET = "rapide"` (environ 50 min sur le M5, une graine, celui des résultats livrés) et `"complet"` (environ 3 h, trois graines). La traduction de M3ED est déjà en cache dans `data/m3ed/` et n'est pas refaite. Les runs déjà présents dans le registre ne sont pas relancés.
- `google/gemma-3-270m-it` est soumis à licence. Sans connexion Hugging Face (`huggingface-cli login`), les notebooks basculent automatiquement sur la copie publique `unsloth/gemma-3-270m-it`.

## Références

- UniMER : article EMNLP 2026 fourni avec l'énoncé.
- MELD : Poria et al., ACL 2019, [declare-lab/MELD](https://github.com/declare-lab/MELD).
- M3ED : Zhao et al., ACL 2022, [AIM3-RUC/RUCM3ED](https://github.com/AIM3-RUC/RUCM3ED).
- Gemma-3-270M-it (Google) ; traduction : Helsinki-NLP/opus-mt-zh-en.
