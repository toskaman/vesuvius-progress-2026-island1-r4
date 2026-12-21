# Dossier final de soumission — December 2026 Progress Prizes

**Vérifié le :** 16/12/2026, pages officielles lues en direct ; **`v1.1.0`
publiée le 21/12/2026 UTC** (tag `v1.1.0`, six poids vérifiés sur clone public
neuf).
**État :** **aucun formulaire soumis** ; branche `main` publiée à la release
`v1.1.0` (R4.2, R4.1 partiel, évaluation externe PHerc0841) ; releases
antérieures `v1.0.1` et `v1.0.0` inchangées. `v1.1.0` ajoute R4.2 (succès
interne pré-enregistré + 3 poids vérifiés), R4.1 partiel 2/3 (exploratoire
seulement, sans poids), et l'évaluation externe zéro-shot PHerc0841 (décision
pré-enregistrée **NOT_ESTABLISHED**).

## 1. Règles et dates officielles vérifiées

### Sources officielles actuelles

- Règles Open Prizes : <https://vesuviuschallenge.org/prizes>
- FAQ : <https://vesuviuschallenge.org/faq>
- Formulaire **December 2026 Progress Prizes** :
  <https://docs.google.com/forms/d/e/1FAIpQLSf79zOCx905RYLP0LnlKZpOrlQfCu1oI7hApFwiQAPDJSwiew/viewform>

Le lien « rules » du formulaire pointe vers <https://scrollprize.org/prizes> ;
au contrôle du 16/12/2026, ce domaine affiche la même date de décembre 2026 et
le même ID de formulaire que <https://vesuviuschallenge.org/prizes>.

### Date limite

- Citation exacte de la page Prizes : « The next deadline is 11:59pm Pacific,
  December 31st, 2026! »
- **31/12/2026 23:59 PST** (UTC−8, heure d'hiver en Californie)
  = **01/01/2027 07:59 UTC**
  = **01/01/2027 08:59 CET** (UTC+1, Paris).
- Au 16/12/2026 15:25:46 UTC, il restait 15 jours 16 h 33 min.
- Les prix 2027 Grand Prize, First Letters et PHerc. Paris. 4’s Title ferment le
  25/06/2027 à 23:59 Pacific ; ils sont distincts des Progress Prizes mensuels.

### Montants et règles des Progress Prizes

- **Best Submission of the Month : 20 000 $ garanti chaque mois**, attribué à la
  meilleure soumission choisie par l'équipe Vesuvius Challenge.
- Autres niveaux habituels selon l'importance de la contribution : **20 000 $,
  10 000 $, 5 000 $, 2 500 $, 1 000 $, 500 $ ou 250 $**.
- Évaluation mensuelle ; **plusieurs soumissions et plusieurs prix par mois sont
  permis**.
- Critères favorisés par la page officielle :
  - publication/open source **tôt**, y compris poids et données d'entraînement ;
  - **usage réel** par la communauté (questions, rapports de bugs, demandes) ;
  - **résultats quantitatifs améliorés sur données réelles** ;
  - **démontrer un avantage significatif par rapport aux solutions existantes**
    (Core Requirements) ;
  - **comparaisons côte à côte avec les méthodes existantes**, sur des données
    réelles diverses et pas une seule région triée sur le volet ; pour la
    détection d'encre, la page demande explicitement des **exemples avant/après
    sur plusieurs scrolls différents** ;
  - documentation, tutoriels, correction de bugs utiles ;
  - les outils autonomes d'analyse/audit/évaluation sont découragés au profit
    d'un progrès direct en déroulement ou en détection d'encre.
- Conditions générales : la méthode doit devenir open source sous licence
  permissive pour accepter un prix (pas obligatoire au moment de la soumission) ;
  le gagnant doit fournir ses informations de paiement à Scroll Prize, Inc.
  **dans les 30 jours après l'annonce du prix** ; les prix sont attribués à la
  seule discrétion de Scroll Prize, Inc. et les conditions peuvent être
  modifiées ; aucun prix n'est garanti pour cette soumission.
- FAQ : les candidats hors États-Unis peuvent gagner si le paiement est
  légalement possible ; les taxes sont en général dues selon la juridiction,
  à vérifier auprès d'un conseiller fiscal.
- Aucun texte caché ni scan brut n'est publié par ce paquet.

## 2. Liens publics vérifiés

- **Dépôt public** (branche `main`, HTTP 200) :
  <https://github.com/toskaman/vesuvius-progress-2026-island1-r4>
- **Release `v1.0.1`** (ajouts post-`v1.0.0`, poids identiques à `v1.0.0`,
  non brouillon, non prérelease) :
  <https://github.com/toskaman/vesuvius-progress-2026-island1-r4/releases/tag/v1.0.1>
- **Release `v1.0.0`** (poids R4.0 d'origine, publiée le 2026-12-16T15:04:16Z) :
  <https://github.com/toskaman/vesuvius-progress-2026-island1-r4/releases/tag/v1.0.0>
- **Poids téléchargeables** (assets `uploaded`, 102 414 028 octets chacun,
  mêmes SHA-256 dans `v1.0.0` et `v1.0.1`) :
  - <https://github.com/toskaman/vesuvius-progress-2026-island1-r4/releases/download/v1.0.0/r4_0_seed13_teacher.pt>
    — SHA-256 `562e52b0857ccdcc7b3adc5ad24d1afbce1dcb46eb537633aa8be00e00579873`
  - <https://github.com/toskaman/vesuvius-progress-2026-island1-r4/releases/download/v1.0.0/r4_0_seed27_teacher.pt>
    — SHA-256 `574671c3e7fcb780c994858220e4e5f3d622797db3b0bd3920b8da6990794451`
  - <https://github.com/toskaman/vesuvius-progress-2026-island1-r4/releases/download/v1.0.0/r4_0_seed42_teacher.pt>
    — SHA-256 `899982a761075c0b9f45b044bb0281d9d4555527b6df69e33ec49e324af5fc50`
- Vérification sur un clone public neuf de `v1.0.1` : `RELEASE_VERIFY_PASS`
  (0 erreur) et `WEIGHTS_VERIFICATION_PASS` 3/3 seeds, SHA-256 des poids
  conformes.

**Ajouts publiés dans la release `v1.0.1` (poids R4.0 inchangés depuis `v1.0.0`) :**
(a) l'exemple qualitatif (`repro/qualitative_example.py`,
`results/r4_0_qualitative_example.json`,
`results/figures/qualitative_example.svg`) ; (b) l'évaluation réelle de
l'ensemble moyen des 3 seeds sur la même validation
(`repro/eval_ensemble_validation.py`, `results/r4_0_ensemble_validation.json`,
`results/figures/ensemble_summary.svg`), AP 0,4777 (IC bootstrap 0,4081–0,5397),
best F0.5 0,5015, F0.5@0,5 0,4971, **sous le meilleur seed unique 27**
(AP 0,4846 ; ΔAP apparié −0,0067 [−0,0280 ; +0,0134]) donc aucun gain d'ensemble
revendiqué ; diagnostic par catégorie : encre 0,5295 vs `no_ink` 0,4959 vs
`verso_fibre` 0,5151 (faible séparation) ; (c) les tests locaux d'améliorations
peu coûteuses (`results/r4_0_cheap_improvement_tests.json`, `LIM-16`) : TTA
miroir x, contexte 128, lissage 0,1 et Dice+BCE testés sur la validation gelée ;
résultats négatifs ou négligeables (TTA miroir ensemble ΔAP +0,0038
[−0,0064 ; +0,0132] ; contexte 128 ΔAP −0,0032 [−0,0104 ; +0,0053] ; les
variantes de loss ne dépassent pas le contrôle apparié ; suivi seeds 27/42 :
Dice−contrôle ΔAP +0,00034/+0,00035, IC incluant 0 ; contrôle−base
incohérent : meilleur F0.5 IC incluant 0 sur les 3 seeds, F0.5@0,5 positif
seulement seed 27) donc **rien retenu**,
poids publics inchangés ; (d) la variante surface 3D→2D avec agrégation en
profondeur et pseudo-labels denses R4.0 (`results/r4_0_surface3d2d_variant.json`,
`LIM-17`) : ensemble AP 0,3984 vs 0,4777 pour R4.0 (AP ≈ prévalence 0,3993),
ΔAP apparié −0,0796 [−0,1161 ; −0,0461], Δbest F0.5 −0,0436 [−0,0692 ; −0,0198],
ΔF0.5@0,5 −0,0437 [−0,0654 ; −0,0234], rejetée. Ces ajouts sont publics dans
`v1.0.1` et vérifiés sur un clone public neuf ; le texte du formulaire reste
centré sur le cœur R4.0 et ne les surévalue pas.

**v1.1.0 (publié le 21/12/2026 UTC, tag v1.1.0) — faits publiés :**
- R4.2 : validation interne PHerc1667 gelée (1 891 tuiles / 158 385 points),
  3 seeds, AP 0,5478 ± 0,0059, best F0.5 0,5355 ± 0,0037, F0.5@0,5
  0,5290 ± 0,0008 ; ΔAP moyen vs R4.0 +0,0750 ± 0,0201. Critères pré-enregistrés
  atteints (AP moyenne ≥ 0,5000 et ΔAP ≥ +0,0200) ; 3 poids R4.2 vérifiés
  bit-à-bit et test CPU synthétique. Toujours validation interne mono-rouleau,
  pas holdout, pas cross-scroll, pas de texte lisible.
- R4.1 : partiel 2/3 (seeds 13, 27 ; seed 42 non lancée), agrégat exploratoire
  seulement, aucun poids, aucune promotion.
- PHerc0841 externe zéro-shot : R4.0 baseline AP 0,2790 / AUROC 0,4982 ; R4.2
  candidat AP 0,3025 / AUROC 0,5118 ; ΔAP +0,0235 [0,0081 ; 0,0401], ΔAUROC
  +0,0136 [−0,0006 ; +0,0278], ΔF0.5@0,5 +0,0053 [−0,0199 ; +0,0295], 3/3
  segments avec ΔAP ponctuel > 0. Décision pré-enregistrée **NOT_ESTABLISHED**
  (borne basse IC95 ΔAUROC < 0) : aucun gain externe revendiqué, métriques
  descriptives seulement ; le baseline R4.0 était quasi au hasard. Ne pas
  présenter ce résultat comme un succès externe.
- Poids : 3 R4.0 inchangés (mêmes SHA-256) + 3 R4.2 nouveaux (102 414 092 octets
  chacun), 6 poids au total. Dépôt public publié en `v1.1.0` (2026-12-21 UTC) ;
  le formulaire reste à soumettre manuellement par l'auteur.

## 3. Champs exacts du formulaire et texte à coller

Le formulaire **December 2026 Progress Prizes** demande une connexion Google,
enregistre l'adresse e-mail avec la réponse, et comporte 7 champs :

| # | Libellé exact | Ce qu'il faut mettre |
| --- | --- | --- |
| 1 | **Email** * | Votre compte Google (connexion requise). |
| 2 | **Your full name** * | Votre nom complet, à saisir par vous. |
| 3 | **Team description — are you submitting as an individual or as a team, and who is on your team? (If on a team, the team leader should be the one filling out this form)** * | Coller `Individual` si vous soumettez seul. Sinon : `Team: <membres>; team leader: <nom>` (le chef d'équipe remplit le formulaire). |
| 4 | **If you are a member of our Discord server, what is your display name there?** | Facultatif ; laisser vide sinon. |
| 5 | **URL of your open source / publicly available contribution, e.g. GitHub repo or PR (you can add multiple)** * | Coller exactement le bloc « URL » ci-dessous. |
| 6 | **What is your contribution? Please mention (1) Which scroll data did you work on for this submission? (2) How does it substantially increase the probability of yourself or someone else reading those scrolls or others? (3) What does it enable that was not possible before? (4) What evidence have you provided for this?** * | Coller exactement le bloc « Contribution » ci-dessous. |
| 7 | **Terms and Conditions** * | Sélectionner `Yes, I agree`. |

### Champ 5 — URL (coller exactement)

```text
https://github.com/toskaman/vesuvius-progress-2026-island1-r4
https://github.com/toskaman/vesuvius-progress-2026-island1-r4/releases/tag/v1.0.1
```

### Champ 6 — Contribution (coller exactement)

```text
(1) Scroll data. Public PHerc1667 CT volume (20251217075048-2.399um-0.2m-78keV-masked.zarr) and public PHerc1667 STOS ink scribbles. Training uses the seed-only scribbles (5,081 rows / 776,978 points); evaluation uses the frozen internal PHerc1667 validation partition (1,119 rows / 158,385 points / 1,891 tiles; 128-voxel-per-side evaluation patches = 0.307 mm). PHerc0139 holdout was never opened or evaluated, and no PHerc. Paris. 4 data was accessed.

(2) How it substantially increases the probability of reading these or other scrolls. It releases a directly usable, open-weight 3D ink detector: three trained EMA-teacher checkpoints (seeds 13, 27, 42; 25,576,416 parameters each) predict ink probability directly inside CT cubes (96³-voxel input view), without surface segmentation or 2D render at inference. This gives reading pipelines a surface-independent 3D ink signal to sample on segmented surfaces and a reproducible baseline to test or extend on other public scrolls.

(3) What it enables that was not possible before. Three verified inference-only checkpoints, MIT-licensed evaluation/audit code, documentation and aggregate results are publicly available. Others can verify the released weights entirely offline on CPU, inspect the full validation protocol and reuse the 3D detector; full re-evaluation requires the public PHerc1667 data and the governed frozen split/labels described in the docs. No raw scans, labels, coordinates or per-point predictions are redistributed.

(4) Evidence. Real 3-seed internal PHerc1667 validation over all 1,891 tiles / 158,385 finite points (63,249 ink / 95,136 background): AP 0.4728 ± 0.0146, best F0.5 0.4981 ± 0.0144, F0.5@0.5 0.4930 ± 0.0097; spatial block bootstrap with 2.5 mm blocks (1,043 vox, 229 blocks, 1,000 draws, seed 13). Each released weight was checked bitwise equal to its source teacher state dict (319/319 tensors, max abs difference 0.0); a CPU forward test matches the seed-13 source, and the offline verifier and checksums pass on a fresh public clone of v1.0.1 (weights identical to v1.0.0). A secondary 32-tile top-ink patch-size diagnostic is reported separately and marked non-comparable/non-holdout.

Limitations: internal validation on one scroll only, not a holdout and not cross-scroll; no readable-text claim; best-F0.5 threshold is selected in-sample; no external baseline comparison is claimed; R4.1 (seed+grown) was not complete at this release snapshot and is not claimed; the secondary top-ink tiles have inflated prevalence. Underlying Vesuvius data remain CC BY-NC 4.0 (not redistributed); original code, docs, aggregate results and exported weights are MIT. No prize outcome is claimed.
```

Note : le texte ne mentionne pas de limite 2,5 mm ; cette limite par côté
appartient au **3D Ink Detection Prize**, distinct des Progress Prizes.

### Blocs v1.1.0 — publication effective le 21/12/2026 UTC (vérifiée sur clone public neuf avec les 6 poids)

Pour une soumission au titre de décembre 2026 après cette publication, utiliser
les blocs v1.1.0 ci-dessous pour les champs 5 et 6 (les blocs v1.0.1 restent
l'historique de la release précédente) :

```text
https://github.com/toskaman/vesuvius-progress-2026-island1-r4
https://github.com/toskaman/vesuvius-progress-2026-island1-r4/releases/tag/v1.1.0
```

```text
(1) Scroll data. Public PHerc1667 CT volume and public STOS ink scribbles: R4.0/R4.2 training uses the seed-only scribbles (5,081 rows / 776,978 points); internal evaluation uses the frozen PHerc1667 validation partition (1,119 rows / 158,385 points / 1,891 tiles; 128-voxel patches = 0.307 mm). A separate clean zero-shot external evaluation uses public PHerc0841 (3 segments, 9 label-only windows, 588,976 points, CT 2.403 um, public labels 20260918) with no external training or tuning. PHerc0139 holdout was never opened or evaluated, and no PHerc. Paris. 4 data was accessed.

(2) How it substantially increases the probability of reading these or other scrolls. The project releases six open-weight directly usable 3D ink detector teachers (R4.0 seeds 13/27/42 and R4.2 seeds 13/27/42; 25,576,416 parameters each) that predict ink probability directly inside CT cubes without surface segmentation or 2D render at inference. R4.2 is a pre-registered long fine-tune (view 128^3, 8,000 updates, auxiliary 5-class head) that improves internal PHerc1667 validation AP from 0.4728 to 0.5478 and also gives a directional AP improvement on PHerc0841.

(3) What it enables that was not possible before. Six verified inference-only checkpoints (3 unchanged R4.0 + 3 new R4.2), MIT-licensed evaluation/audit code, documentation, and aggregate-only results are available; others can verify all weights offline on CPU and reuse the 3D detector. Full re-evaluation requires the public data and governed frozen split/labels. No raw scans, labels, coordinates, per-point scores or prediction maps are redistributed.

(4) Evidence. Internal PHerc1667 validation over all 1,891 tiles / 158,385 finite points: R4.0 AP 0.4728 +/- 0.0146, best F0.5 0.4981 +/- 0.0144, F0.5@0.5 0.4930 +/- 0.0097 (unchanged); R4.2 AP 0.5478 +/- 0.0059, best F0.5 0.5355 +/- 0.0037, F0.5@0.5 0.5290 +/- 0.0008, mean delta AP vs R4.0 +0.0750 +/- 0.0201, meeting the pre-registered internal criterion (mean AP >= 0.5000 and delta AP >= +0.0200). Clean zero-shot PHerc0841 external evaluation (R4.2 vs R4.0, paired spatial block bootstrap, 1,000 draws, 1 mm blocks, 132 blocks, seed 13): delta AP +0.0235 [0.0081; 0.0401], delta AUROC +0.0136 [-0.0006; +0.0278], delta F0.5@0.5 +0.0053; 3/3 segments positive on point delta AP, but the pre-registered decision is NOT_ESTABLISHED because the pooled AUROC 95% CI lower bound is negative; R4.0 was near chance on PHerc0841 (AUROC 0.4982, AP 0.2790) and no external gain or absolute external usefulness is claimed. R4.1 is partial (seeds 13 and 27 only; seed 42 not launched), exploratory only, with no R4.1 weights and no improvement claim. All six released weights were checked bitwise equal to their source teacher state dicts (319/319 tensors, max abs difference 0.0), synthetic CPU forwards match, and the offline verifier and checksums pass on a fresh copy.

Limitations: internal validation is one scroll only, not a holdout and not cross-scroll; no readable-text claim; best-F0.5 threshold is selected in-sample; R4.1 is partial and not claimed; the PHerc0841 external decision is NOT_ESTABLISHED and absolute performance remains near chance; the secondary top-ink patch-size diagnostic is inflated and non-comparable; the 2D fragments fallback is diagnostic only. Underlying Vesuvius data remain CC BY-NC 4.0 (not redistributed); original code, docs, aggregate results and exported weights are MIT. No prize outcome is claimed.
```

## 4. Checklist avant clic sur Submit

- [ ] Se connecter avec le compte Google à utiliser pour la réponse.
- [ ] Saisir le nom complet ; choisir `Individual` ou la description d'équipe
      (le chef d'équipe remplit le formulaire s'il y a une équipe).
- [ ] Discord : laisser vide si non membre, sinon pseudo exact.
- [ ] Coller les deux URL du champ 5 ; vérifier que le dépôt et la release
      s'ouvrent et que les six poids se téléchargent.
- [ ] Coller le texte du champ 6 sans ajouter de chiffres non vérifiés sur le
      clone public.
- [ ] Cocher `Yes, I agree` aux Terms and Conditions.
- [ ] Vérifier une dernière fois l'état public réel : `v1.1.0` est publiée le 21/12/2026 UTC et vérifiée sur clone neuf avec 6 poids (utiliser les blocs v1.1.0 ci-dessus). R4.1 reste partiel/non revendiqué et PHerc0841 reste `NOT_ESTABLISHED`.
- [ ] Cliquer sur **Submit** manuellement ; conserver l'e-mail de confirmation.
- [ ] Ne pas laisser passer la limite : **01/01/2027 08:59 CET** ; soumettre
      avant, par exemple le 30 ou 31 décembre au plus tard.

## 5. Évaluation honnête et points de vigilance

- **Forces :** détection d'encre 3D directe, six poids ouverts et vérifiés,
  résultats quantitatifs réels sur PHerc1667, protocole et code reproductibles,
  documentation et limites explicites, contribution open source publiée avant la
  date limite.
- **Écarts par rapport aux critères officiels (section 1) :** validation interne
  sur un seul scroll (pas holdout, pas cross-scroll), pas de comparaison externe
  côte à côte ni d'exemples avant/après sur plusieurs scrolls, pas encore de
  preuve d'usage par la communauté. Le baseline public `stos` a vu les 687
  identifiants de validation PHerc1667 dans ses labels d'entraînement (6 scrolls)
  et n'est donc pas une comparaison externe propre. Le texte du formulaire ne
  revendique rien de tout cela ; ne pas ajouter de comparaison ou d'usage
  inventé.
- **Suivis publiés dans `v1.0.1` :** l'ensemble des 3 seeds est incrémental
  (0,4777 < 0,4846 du seed 27 ; meilleur F0.5 0,5015 < 0,5108) et les catégories
  `no_ink`/`verso_fibre` restent proches de l'encre ; les tests post-`v1.0.0` TTA
  miroir, lissage, Dice+BCE et contexte 128 sont négatifs ou négligeables et
  rien n'a été adopté (`LIM-16`) ; la variante surface 3D→2D avec agrégation en
  profondeur et pseudo-labels denses est clairement négative (AP 0,3984 ≈
  prévalence 0,3993 vs 0,4777 pour R4.0 ; ΔAP −0,0796 [−0,1161 ; −0,0461]) et
  rejetée (`LIM-17`). Ces résultats sont publics dans `v1.0.1` et documentés
  séparément ; le texte du formulaire reste centré sur le cœur R4.0.
- **Interdits respectés :** aucun accès à `PHerc. Paris. 4`, aucun accès/évaluation
  `PHerc0139` ou holdout, aucune donnée brute ou étiquette redistribuée, aucun
  dépôt `vesuvius-progress-2026-island4` modifié, aucun formulaire soumis.
