# Bilan des entraînements : détection des émotions sur MELD

*Projet Deep Learning ING5 : reproduction et extension d'UniMER. Résultats figés le 2 décembre 2026.*

Ce document fige les résultats obtenus jusqu'ici, pour pouvoir expliquer chaque entraînement sans avoir à le relancer. Il porte surtout sur le **dernier entraînement (essai 3, entraînement équilibré)**, et retrace les deux essais précédents qui y ont mené.

Tous les fichiers cités (notebooks exécutés, tableaux CSV, figures, modèle) sont archivés dans `essais/`. Les relances futures des notebooks ne les écraseront pas.

---

## En bref

- **Tâche :** reconnaître l'émotion d'un énoncé de la série *Friends* (jeu de données MELD), parmi 7 classes : *neutral, joy, surprise, anger, sadness, disgust, fear*. Le modèle lit le texte de l'énoncé et des 3 énoncés précédents ; il ne voit ni la vidéo ni le son.
- **Meilleur modèle à ce jour :** essai 3, Gemma-3-270M gelé + LoRA, tête à une seule attention, entraîné sur 798 énoncés équilibrés (114 par émotion), avec une correction de l'a priori à l'inférence (τ = 0,3).
- **Ses scores sur le test complet de MELD (2 610 énoncés) :** **50,3 % d'exactitude, 50,7 % de F1 pondéré, 34,0 % de macro-F1.** Pour comparaison : 14 % au hasard, 48 % d'exactitude mais 9 % de macro-F1 en répondant toujours *neutral*, et 71 % d'exactitude pour l'article (un modèle 45 fois plus gros, avec la vidéo et 12 fois plus de données).
- **Ce qu'il sait faire :** repérer nettement mieux que le hasard les émotions marquées (surprise, joie, colère), estimer la répartition des émotions sur un grand nombre d'énoncés, servir de démonstration ou de pré-tri relu par un humain.
- **Ce qu'il ne sait pas faire :** décider de façon fiable pour un énoncé isolé. Il se trompe environ une fois sur deux, et ses alertes sur les émotions rares sont surtout de fausses alertes : quand il annonce « peur », il a raison dans 5 % des cas.
- **Principale limite :** le manque de données. Le modèle apprend ses 798 exemples par cœur dès les premières époques, puis ne progresse plus en validation.

---

## 1. Historique des trois essais

| Essai | Notebook | Ce qui change | Macro-F1, test complet | Exactitude, test complet | Verdict |
|---|---|---|---|---|---|
| 1 | Version consigne | `LayerNorm`, 4 époques, déséquilibre naturel + poids de classes | ≈ 13 (test 200) | ≈ 14 (test 200) | Échec : le modèle n'apprend pas |
| 2 | Version consigne | Standardisation par dimension, 10 époques, arrêt anticipé | 26,0 ± 1,1 (prototypes, 3 graines) | 37,6 ± 1,3 | Fonctionne, bat la référence gelée |
| 3 | `detection_emotions.ipynb` | Entraînement **équilibré**, sans poids de classes, validation sur 1 109 énoncés | **32,1** (une seule tête, 1 graine) | **40,1** (50,3 avec correction) | Meilleur résultat à ce jour |

Les essais 1 et 2 suivent la consigne du projet (déséquilibre naturel conservé, méthode de l'article). L'essai 3 s'en écarte volontairement pour viser la meilleure détection possible.

---

## 2. Essai 3 : entraînement équilibré (le modèle actuel)

### 2.1 Objectif

Obtenir le meilleur détecteur possible des 7 émotions, sans suivre l'article à la lettre. Idée principale : **équilibrer l'entraînement** pour montrer au modèle beaucoup plus d'exemples différents des émotions rares (114 phrases de peur au lieu de 21), au lieu de simplement donner plus de poids aux quelques exemples disponibles.

### 2.2 Données

| Jeu | Taille | Répartition | Rôle |
|---|---|---|---|
| Entraînement | 798 énoncés | **Équilibrée** : 114 par émotion, tirés au hasard (graine 42) dans MELD train | Apprentissage |
| Validation | 1 109 énoncés | Naturelle (tout MELD dev) | Choix de la meilleure époque et de la meilleure tête |
| Test (consigne) | 200 énoncés | Naturelle (tirage stratifié, graine 42) | Mêmes 200 énoncés que les essais 1 et 2 |
| Test complet | 2 610 énoncés | Naturelle (tout MELD test) | Évaluation principale : 50 exemples de peur et 68 de dégoût, assez pour des F1 interprétables |

Tout vient de MELD : le jeu contient au moins 268 exemples de chaque émotion, donc 114 par classe ne pose aucun problème. **Le test garde la répartition naturelle** (48 % de *neutral*), parce qu'un détecteur sera utilisé sur de vraies conversations. Un test équilibré donnerait un score flatteur mais trompeur. Pour savoir ce que donnerait un test équilibré, on calcule l'**exactitude équilibrée** (moyenne des rappels des 7 classes).

![Répartition des émotions](../essais/essai3_detection_equilibre/figures/repartition_emotions.png)

### 2.3 Entrée du modèle

Chaque exemple est une chaîne de la forme :

```
[CTX] Doug: You! Chuckles! What's your name? [UTT] Chandler: Oh it's Bing, sir. I'm sorry, I was just ah... [SEP]
```

Le contexte contient jusqu'à 3 énoncés précédents du même dialogue, chacun précédé du nom du locuteur. Les entrées sont courtes (médiane de 58 tokens et maximum de 146 sur l'entraînement de l'essai 2) : la limite de 256 tokens n'entraîne aucune troncature.

### 2.4 Configuration

| Élément | Réglage |
|---|---|
| Modèle de base | `unsloth/gemma-3-270m-it` (copie publique de `google/gemma-3-270m-it`), gelé, float32 |
| Adaptation | LoRA sur `q_proj`, `k_proj`, `v_proj`, `o_proj` ; r = 8, α = 16, dropout 0,05 ; 737 280 paramètres entraînables (0,27 %) |
| Normalisation | Standardisation de chaque dimension des états cachés, avec des statistiques figées mesurées sur le modèle gelé (voir l'essai 1) |
| Têtes comparées | Pooling par prototypes (une tête d'attention par émotion), une seule tête d'attention, moyenne + couche linéaire |
| Perte | Entropie croisée avec lissage des étiquettes de 0,1. **Pas de poids de classes ni de terme KL**, inutiles avec des classes équilibrées |
| Optimisation | AdamW, taux d'apprentissage 2e-4 (LoRA) et 1e-3 (tête), weight decay 0,01, batch effectif 16 (8 × 2), cosinus avec 10 % d'échauffement, écrêtage du gradient à 1 |
| Arrêt | 12 époques au plus, arrêt si la macro-F1 de validation ne progresse plus pendant 3 époques ; restauration de la meilleure époque |
| Graine | 42 (une seule) |
| Matériel | MacBook Pro M5, GPU via Metal (MPS), PyTorch 2.14.1 ; environ 40 s par époque, 19,4 min au total pour les 3 têtes |

### 2.5 Déroulement de l'entraînement

| Tête | Meilleure époque | Époques jouées | Macro-F1 de validation | Durée |
|---|---|---|---|---|
| Une seule tête | 2 | 5 (arrêt anticipé) | 30,8 | 4,2 min |
| Prototypes | 10 | 12 | 27,1 | 9,0 min |
| Moyenne (TP) | 5 | 8 (arrêt anticipé) | 27,5 | 6,2 min |

![Courbes d'apprentissage](../essais/essai3_detection_equilibre/figures/courbes_apprentissage.png)

**Lecture des courbes : le modèle apprend par cœur.** La perte d'entraînement chute rapidement (de 1,93 à 0,47 pour les prototypes), alors que la macro-F1 de validation plafonne autour de 25 à 27 % dès l'époque 4. Pour les prototypes, la perte finale (0,47) est presque au plancher théorique de 0,45 fixé par le lissage des étiquettes : les 798 exemples sont mémorisés. Le frein n'est plus l'optimisation mais le **nombre d'exemples**.

**Point de vigilance.** La tête unique atteint sa meilleure validation (30,8) dès l'époque 2, puis redescend vers 25 à 27. Son avance sur les autres têtes vient en partie de ce pic précoce, et une seule graine ne permet pas de dire s'il est reproductible.

### 2.6 Résultats

**Test complet de MELD (2 610 énoncés)**

| Modèle | Exactitude | Exactitude équilibrée | F1 pondéré | Macro-F1 |
|---|---|---|---|---|
| **Une seule tête (équilibré)** | **40,1** | **38,0** | **44,4** | **32,1** |
| Prototypes (équilibré) | 32,2 | 33,0 | 35,4 | 26,7 |
| Moyenne + tête linéaire (équilibré) | 31,7 | 27,3 | 35,4 | 23,9 |
| *Rappel essai 2 : prototypes, déséquilibré, 3 graines* | 37,6 | – | 41,4 | 26,0 |
| *Rappel essai 2 : une seule tête, déséquilibré, 3 graines* | 33,5 | – | 37,3 | 25,8 |
| Référence : modèle gelé + régression logistique (équilibré) | 20,8 | 21,5 | 23,3 | 17,4 |
| Référence : toujours *neutral* | 48,1 | 14,3 | 31,3 | 9,3 |

**Test de 200 énoncés (consigne)**

| Modèle | Exactitude | Exactitude équilibrée | F1 pondéré | Macro-F1 |
|---|---|---|---|---|
| Une seule tête | 45,5 | 43,8 | 49,6 | 38,3 |
| Prototypes | 34,5 | 33,7 | 37,8 | 28,7 |
| Moyenne + tête linéaire | 33,5 | 35,2 | 36,4 | 30,3 |

Les scores sur 200 énoncés sont plus élevés que sur le test complet pour la tête unique (38,3 contre 32,1 de macro-F1). C'est un effet de petit échantillon. **Le test complet est la référence à retenir.**

**F1 par émotion, test complet**

| F1 (%) | neutral | joy | surprise | anger | sadness | disgust | fear |
|---|---|---|---|---|---|---|---|
| Effectif du test | 1 256 | 402 | 281 | 345 | 208 | 68 | 50 |
| **Une seule tête (essai 3)** | **54,6** | **41,9** | **42,2** | **32,0** | **28,3** | **16,8** | **8,8** |
| Prototypes (essai 3) | 40,5 | 38,4 | 37,1 | 27,7 | 23,4 | 12,7 | 7,3 |
| Moyenne (essai 3) | 46,0 | 32,3 | 24,8 | 27,2 | 21,4 | 8,8 | 6,7 |
| Prototypes (essai 2, déséquilibré) | 55,4 | 38,1 | 34,5 | 24,9 | 20,5 | 5,6 | 2,7 |
| Référence gelée (essai 3) | 26,7 | 25,0 | 19,4 | 22,8 | 14,5 | 9,7 | 3,4 |

Le rééquilibrage améliore surtout les émotions rares : le F1 du dégoût est multiplié par 3 (5,6 → 16,8) et celui de la peur aussi (2,7 → 8,8), sans perte sur *neutral* (55,4 → 54,6).

**Rapport détaillé de la meilleure tête (une seule tête, sans correction, test complet)**

| Émotion | Précision | Rappel | F1 | Effectif |
|---|---|---|---|---|
| neutral | 0,755 | 0,428 | 0,546 | 1 256 |
| joy | 0,511 | 0,356 | 0,419 | 402 |
| surprise | 0,364 | 0,502 | 0,422 | 281 |
| anger | 0,312 | 0,328 | 0,320 | 345 |
| sadness | 0,241 | 0,341 | 0,283 | 208 |
| disgust | 0,113 | 0,324 | 0,168 | 68 |
| fear | 0,050 | 0,380 | 0,088 | 50 |
| **Exactitude** | | | **0,401** | 2 610 |

![Matrice de confusion et prédictions par émotion](../essais/essai3_detection_equilibre/figures/confusion_et_predictions.png)

**Ce que montrent la matrice de confusion et le graphique des prédictions :**

- **Trop peu de *neutral*, trop d'émotions rares.** Le modèle prédit *neutral* environ 710 fois pour 1 256 vrais *neutral*, mais *fear* environ 380 fois pour 50 vraies peurs, et *disgust* environ 195 fois pour 68 vrais dégoûts. C'est la conséquence directe de l'entraînement équilibré : le modèle a appris que chaque émotion a une chance sur sept, alors que dans la réalité la peur ne représente que 2 % des énoncés.
- ***fear* sert de « classe fourre-tout » pour les émotions négatives.** 20 % des colères et 20 % des tristesses sont prédites comme de la peur, ainsi que 15 % des *neutral*.
- **Confusions entre émotions proches en intensité :** 21 % des dégoûts sont pris pour de la colère, 18 % des peurs aussi. L'article relève les mêmes confusions sur MELD (colère/dégoût, joie/surprise).
- **La surprise est la mieux reconnue** (rappel de 50 %). Elle a souvent des marqueurs écrits nets (« What?! », « Oh my God! »).

### 2.7 Correction de l'a priori : 50 % d'exactitude sans réentraîner

Le modèle « croit » que les 7 émotions sont également fréquentes. On corrige cela après l'entraînement, en ajoutant aux scores du modèle le logarithme de la fréquence réelle de chaque émotion dans MELD, multiplié par un coefficient τ :

```
score corrigé(émotion k) = score(k) + τ × log(fréquence réelle de k)
```

À τ = 0, le modèle n'est pas corrigé ; à τ = 1, il est corrigé complètement vers la répartition réelle.

| τ | Exactitude | Exactitude équilibrée | F1 pondéré | Macro-F1 |
|---|---|---|---|---|
| 0 (sans correction) | 40,1 | 38,0 | 44,4 | 32,1 |
| **0,3 (meilleure macro-F1 en validation)** | **50,3** | 35,0 | **50,7** | **34,0** |
| 0,5 (meilleur F1 pondéré en validation) | 54,6 | 31,8 | 52,2 | 32,6 |
| 1 (correction complète) | 55,7 | 25,7 | 48,3 | 27,2 |

*(Test complet, tête unique. τ est choisi sur la validation, jamais sur le test.)*

![Correction de l'a priori](../essais/essai3_detection_equilibre/figures/correction_a_priori.png)

- **τ = 0,3 est le meilleur compromis :** l'exactitude gagne 10 points, le F1 pondéré 6 points, et la macro-F1 progresse même légèrement (32,1 → 34,0). On récupère les *neutral* manqués sans sacrifier les émotions rares. **C'est le réglage retenu comme résultat final.**
- **Au-delà, on échange de la macro-F1 contre de l'exactitude :** à τ = 1, l'exactitude atteint 55,7 % mais la macro-F1 retombe à 27,2. Le modèle redevient prudent et repère moins les émotions rares.
- **L'exactitude plafonne vers 55–56 %,** à peine au-dessus des 48 % de la réponse « toujours *neutral* ». C'est un rappel que l'exactitude seule est trompeuse sur ce jeu de données.

---

## 3. Ce que le modèle sait faire

- **Il a réellement appris quelque chose.** Sa macro-F1 (34,0) est presque quatre fois celle de « toujours *neutral* » (9,3) et deux fois celle de la référence gelée (17,4).
- **Il reconnaît correctement les émotions marquées.** Surprise, joie et colère ont des F1 entre 32 et 42 %, et un énoncé sur deux en moyenne est bien classé avec la correction.
- **Il repère enfin les émotions rares.** Il retrouve 32 % des dégoûts et 38 % des peurs, contre 15 % et 4 % pour le meilleur modèle de l'essai 2.
- **Il est réglable selon l'usage.** Le coefficient τ permet de choisir entre « ne rien rater » (τ faible : plus d'émotions rares détectées, plus de fausses alertes) et « éviter les fausses alertes » (τ élevé : plus d'exactitude, moins d'émotions rares).
- **Il est léger.** L'adaptation ne pèse que 6 Mo (adaptateurs LoRA + tête), au-dessus d'un modèle de base de 270 millions de paramètres qui tourne sur un ordinateur portable.

**Usages raisonnables en l'état :** estimer la répartition des émotions sur un grand nombre d'énoncés (un épisode, un lot de conversations), où les erreurs individuelles se compensent en partie ; démonstration ; pré-tri d'énoncés relu par un humain.

## 4. Ses limites

- **Il n'est pas fiable énoncé par énoncé.** Il se trompe environ une fois sur deux (exactitude de 50 %).
- **Ses alertes sur les émotions rares sont surtout de fausses alertes.** Sans correction, quand il annonce « peur », il n'a raison que dans 5 % des cas, soit environ 19 fausses alertes sur 20, et il ne retrouve que 38 % des vraies peurs. Pour un usage comme la détection de crise, ce serait inacceptable.
- **Il manque des *neutral*.** Sans correction, il n'en reconnaît que 43 %. La correction τ = 0,3 compense en partie.
- **Il ne voit pas la vidéo.** Une phrase comme « Oh, are you sure you're ok? » peut exprimer de l'inquiétude, de la tristesse ou de l'ironie : seuls le ton et le visage permettent de trancher.
- **Ses résultats reposent sur une seule graine.** Lors de l'essai 2, la macro-F1 d'une même tête variait de 4 à 6 points selon la graine. Le classement des têtes de l'essai 3 (tête unique devant les prototypes) n'est donc pas établi.

## 5. Pourquoi il n'est pas meilleur

Par ordre d'importance estimée :

1. **Trop peu d'exemples d'entraînement.** 798 énoncés, soit 8 % de MELD. Les courbes d'apprentissage le montrent : la perte atteint presque son plancher pendant que la validation stagne. Le modèle mémorise au lieu de généraliser.
2. **Un modèle de base petit.** 270 millions de paramètres, 45 fois moins que le modèle de 12 milliards de l'article. Il saisit mal l'ironie, les sous-entendus et les références au contexte, omniprésents dans une sitcom.
3. **Le texte seul.** MELD est construit à partir de vidéos : beaucoup d'émotions passent par la voix et le visage. Dans l'article, retirer la description de la vidéo coûte 2,7 points de macro-F1 sur MELD.
4. **Une tâche ambiguë, même pour des humains.** Beaucoup d'énoncés de MELD peuvent recevoir plusieurs étiquettes plausibles. Les meilleurs systèmes publiés plafonnent entre 65 et 72 % d'exactitude.
5. **La rareté des émotions rares.** Même un bon détecteur produit beaucoup de fausses alertes sur une classe qui ne représente que 2 % des énoncés : il y a 50 fois plus d'énoncés « pas peur » sur lesquels se tromper.
6. **Un contexte court.** 3 énoncés précédents, contre 40 dans l'article.

---

## 6. Les essais précédents

### Essai 2 : version consigne corrigée (3 graines)

Déséquilibre naturel conservé, poids de classes du nombre effectif d'exemples, terme KL, standardisation par dimension, 10 époques au plus avec arrêt anticipé. Archivé dans `essais/essai2_consigne_3graines/`.

| Test complet | Exactitude | F1 pondéré | Macro-F1 | F1 peur | F1 dégoût |
|---|---|---|---|---|---|
| Prototypes | 37,6 ± 1,3 | 41,4 ± 0,2 | 26,0 ± 1,1 | 2,7 | 5,6 |
| Une seule tête | 33,5 ± 6,2 | 37,3 ± 6,2 | 25,8 ± 3,6 | 3,0 | 7,5 |
| Référence gelée + régression logistique | 35,8 | 35,6 | 18,7 | 0,0 | 0,0 |
| Référence gelée + régression logistique pondérée | 33,4 | 34,3 | 18,7 | 0,0 | 0,0 |

- Les deux têtes battent la référence gelée d'environ 7 points de macro-F1.
- **Prototypes et une seule tête sont à égalité en macro-F1,** mais les prototypes sont beaucoup plus stables d'une graine à l'autre (écart-type de 1,1 contre 3,6).
- **Analyse de l'attention (meilleur modèle à prototypes) :** les 7 têtes se différencient nettement (distance moyenne entre têtes de 0,43 sur une échelle de 0 à 1). Les têtes *anger* et *disgust* concentrent respectivement 69 % et 60 % de leur attention sur l'énoncé à classer, contre 39 % pour une attention uniforme. Les tokens de structure (`<bos>`, crochets) ne captent pas plus d'attention que la moyenne (8 à 18 %, contre 19 % pour une attention uniforme).

![Scores de l'essai 2](../essais/essai2_consigne_3graines/figures/scores_moyenne_ecart_type.png)

### Essai 1 : premier essai, échec instructif

Version consigne avec une `LayerNorm` avant le pooling, 4 époques, taux d'apprentissage LoRA de 1e-4. Archivé dans `essais/essai1_*`.

- **Résultat :** environ 14 % d'exactitude et 13 % de macro-F1 sur le test de 200 énoncés, **moins bien que la référence gelée** (35,5 % et 17,7 %). Les modèles répartissaient leurs prédictions presque au hasard entre les 7 classes, et la perte restait au-dessus de celle d'une prédiction uniforme.
- **Diagnostic :** les états cachés de Gemma contiennent un **décalage constant**, identique pour tous les tokens, qui représente 43 % de leur « énergie ». Certaines dimensions ont un décalage moyen de −52, alors que leur variation typique d'un token à l'autre n'est que de 2,8. Une `LayerNorm`, qui normalise chaque token sur l'ensemble de ses dimensions, ne retire pas ce décalage, qui écrase le signal utile. La régression logistique de référence, elle, standardisait chaque dimension (`StandardScaler`), d'où son avance.
- **Correction (essais 2 et 3) :** standardiser chaque dimension avec la moyenne et l'écart-type mesurés sur le modèle gelé. La macro-F1 est passée de 13 à 26.

---

## 7. Reproduire et réutiliser

**Version exacte du code et des résultats :** commit `75edbea` de la branche `notebook-consigne-mps` (essai 3) et commit `5ee682b` (essai 2).

**Fichiers archivés de l'essai 3** (`essais/essai3_detection_equilibre/`) :

| Fichier | Contenu |
|---|---|
| `notebook_execute.ipynb` | Le notebook avec toutes ses sorties |
| `resultats_par_tete.csv` | Toutes les métriques, par tête |
| `resume_test_complet.csv`, `resume_test200.csv` | Tableaux comparatifs |
| `f1_par_emotion_test_complet.csv` | F1 de chaque émotion |
| `correction_a_priori.csv` | Métriques pour chaque valeur de τ, validation et test |
| `figures/` | Les 4 figures de ce document |
| `modele/lora/` | Adaptateurs LoRA de la meilleure tête (une seule tête, graine 42) |
| `modele/pool_head.pt` | Couche d'attention, tête de classification, statistiques de standardisation, `log_prior`. Le τ enregistré (`tau_f1_pondere` = 0,5) est celui du meilleur F1 pondéré ; le réglage retenu dans ce document est τ = 0,3 |

**Recharger le modèle :** dans `detection_emotions.ipynb`, exécuter les cellules jusqu'à la section 3 incluse (pour définir `load_base`, `EmotionClassifier` et `tokenize`), puis :

```python
from peft import PeftModel

d = Path("essais/essai3_detection_equilibre/modele")
model = EmotionClassifier(PeftModel.from_pretrained(load_base(), d / "lora"), HIDDEN, pooling="single").to(DEVICE)
ck = torch.load(d / "pool_head.pt", weights_only=False)
model.norm.load_state_dict(ck["norm"]); model.pool.load_state_dict(ck["pool"]); model.head.load_state_dict(ck["head"])
model.eval()

texts = ["[CTX] Ross: I can't believe it! He's looking right at us! [UTT] Rachel: Oh, that is so sick. [SEP]"]
with torch.no_grad():
    logits, _ = model(**tokenize(texts))
scores = logits.cpu().numpy() + 0.3 * ck["log_prior"]   # correction de l'a priori, τ = 0,3
print(LABELS[scores.argmax(1)[0]])
```

---

## 8. Pistes pour la suite

1. **Plus de données par émotion :** `N_PER_CLASS = 268` (≈ 1 880 énoncés, tout ce que MELD contient pour la peur et le dégoût). C'est le levier le plus direct contre le surapprentissage observé.
2. **Au-delà de 268 par émotion :** compléter les classes rares avec un autre jeu de données, par exemple M3ED (chinois) traduit en anglais, par paliers (+10 %, +20 %…), avec une série témoin d'exemples MELD supplémentaires pour séparer l'effet « plus de données » de l'effet « données traduites ». Les conditions d'accès et la licence de M3ED sont à vérifier avant.
3. **Un modèle plus gros :** Gemma-3-1B tient sur le M5 (3 à 4 fois plus lent).
4. **Plus de régularisation :** dropout LoRA à 0,1, pour retarder le moment où le modèle apprend par cœur.
5. **Trois graines** pour confirmer le classement des têtes (tête unique contre prototypes).
6. **Définir l'usage visé,** pour choisir τ en conséquence : priorité au rappel des émotions rares, ou priorité à l'absence de fausses alertes.
