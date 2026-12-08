# Expérience centrée sur les données : résumé

*Généré le 2026-12-07 11:50 à partir de `essais/experience_donnees/rapide/registre.csv`.*

Modèle fixe : `unsloth/gemma-3-270m-it`, tête `single`, LoRA sur q_proj, k_proj, v_proj, o_proj.

Diagnostic du raccourci de traduction : un classifieur distingue MELD et M3ED traduit avec 98.8 % d'exactitude (50 % = indiscernables).

## Résultats (test complet de MELD, τ choisi sur la validation)

```
          graines  énoncés d'entraînement  dont M3ED exactitude exactitude équilibrée F1 pondéré macro-F1 F1 sadness F1 disgust F1 fear macro-F1 sans correction  τ moyen tours joués (meilleur)
E0              1                     798          0       43.5                  32.7       44.9     30.6       26.3        9.8     6.5                     27.3      0.9              6.0 (4.0)
E1              1                    1876          0       56.1                  38.5       55.1     38.7       25.8       17.8    16.2                     34.7      1.0              5.0 (3.0)
E2              1                    9989          0       59.4                  46.4       60.1     44.2       35.8       29.3    15.3                     42.0      0.3              8.0 (7.0)
E3-50           1                   10634        645       56.6                  46.3       58.4     42.2       33.9       16.4    17.9                     42.2      0.0              8.0 (8.0)
E3-100          1                   11278       1289       57.1                  43.0       57.4     39.3       36.1        0.0    18.8                     39.3      0.0              7.0 (5.0)
E3-mixte        1                   12566       2577       53.1                  45.2       55.5     40.1       30.6       17.8    12.3                     40.1      0.0              7.0 (5.0)
```

## Intervalles de confiance (bootstrap, 1 000 rééchantillons)

```
         macro-F1 [IC 95 %] exactitude [IC 95 %]
E0              28.6 – 32.7          41.8 – 45.3
E1              35.9 – 41.3          54.2 – 57.9
E2              41.7 – 46.5          57.5 – 61.2
E3-50           40.0 – 44.3          54.9 – 58.5
E3-100          37.5 – 41.4          55.2 – 59.0
E3-mixte        38.1 – 42.2          51.3 – 55.1
```

## Comparaisons appariées

```
      comparaison                              question  écart de macro-F1 (points)      IC 95 %  part des rééchantillons où l'écart ≤ 0 graines                   verdict
          E1 - E0           H1 : plus de MELD équilibré                         8.0 +5.6 à +10.4                                   0.000   1 / 1               gain fiable
          E2 - E1                        H1 : tout MELD                         5.5  +3.3 à +7.7                                   0.000   1 / 1               gain fiable
      E3-100 - E2             H2 : M3ED traduit (100 %)                        -4.8  -6.9 à -2.7                                   1.000   1 / 1              perte fiable
       E3-50 - E2          H2 : meilleur palier (E3-50)                        -2.0  -3.7 à -0.2                                   0.989   1 / 1              perte fiable
E3-mixte - E3-100 H3 : traduit dans toutes les émotions                         0.8  -1.1 à +2.7                                   0.191   1 / 1 pas de différence établie
```
