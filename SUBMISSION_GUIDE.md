# Guide de publication et de soumission — Progress Prizes, décembre 2026

**État réel :** paquet publié sur GitHub ; **release `v1.1.0` publiée le
21/12/2026 UTC** avec tag `v1.1.0`, six poids (trois R4.0 identiques à
`v1.0.0`/`v1.0.1` + trois R4.2) et vérifications complètes sur clone public
neuf PASS. Elle ajoute R4.2 (AP 0,5478 ± 0,0059, ΔAP +0,0750 vs R4.0, critères
internes atteints, 3 poids vérifiés), R4.1 partiel 2/3 exploratoire, et
l'évaluation externe PHerc0841 **NOT_ESTABLISHED**. La soumission du formulaire
reste un geste manuel de l'auteur après accord explicite et avant la date
limite.
Le dossier complet (règles vérifiées, liens, champs exacts, texte à coller et
checklist) est dans `FINAL_SUBMISSION_DOSSIER.md`.

- Règles officielles actuelles : <https://vesuviuschallenge.org/prizes>
- FAQ officielle : <https://vesuviuschallenge.org/faq>
- Formulaire **December 2026 Progress Prizes** :
  <https://docs.google.com/forms/d/e/1FAIpQLSf79zOCx905RYLP0LnlKZpOrlQfCu1oI7hApFwiQAPDJSwiew/viewform>
- Date limite : **31/12/2026 23:59 Pacific** = **01/01/2027 07:59 UTC** =
  **01/01/2027 08:59 CET**.
- Dépôt public :
  `https://github.com/toskaman/vesuvius-progress-2026-island1-r4`
  (le dépôt `vesuvius-progress-2026-island4` existant n'est pas modifié).
- Release `v1.0.1` (ajouts post-`v1.0.0`, poids identiques) :
  <https://github.com/toskaman/vesuvius-progress-2026-island1-r4/releases/tag/v1.0.1>
- Release `v1.0.0` (poids R4.0 d'origine) :
  <https://github.com/toskaman/vesuvius-progress-2026-island1-r4/releases/tag/v1.0.0>

Au contrôle du 16/12/2026, `scrollprize.org/prizes` (lien « rules » du
formulaire) et `vesuviuschallenge.org/prizes` affichent la même date de décembre
2026 et le même formulaire. Les règles autorisent plusieurs soumissions et
plusieurs prix par mois. Cette contribution est distincte du paquet Îlot 4
(calibration OOD papyrus nu) : ici il s'agit d'un **détecteur d'encre 3D réel
avec poids ouverts et validation interne PHerc1667**, pas d'un outil d'audit.

## 1. Pourquoi ce paquet est aligné sur les critères Progress Prizes

- Il avance directement la **détection d'encre** (méthode, modèle, poids ouverts),
  pas seulement l'analyse ou l'évaluation.
- Il fournit des **résultats quantitatifs réels mesurés** : AP 0,4728 ± 0,0146,
  F0.5 0,4981 ± 0,0144 sur 1 891 tuiles / 158 385 points PHerc1667, 3 seeds.
- Il est **reproductible hors ligne** (`verify_release.py`, test CPU des poids,
  figures depuis JSON) et documenté (rapport technique, limites, manifeste).
- Il est honnête : validation interne uniquement, pas de holdout, R4.1 non
  revendiqué, sensibilité secondaire signalée comme non comparable.
- Limites à connaître : la page officielle demande de démontrer un avantage
  significatif sur les méthodes existantes et, pour la détection d'encre, des
  exemples avant/après sur plusieurs scrolls différents. Ce paquet n'a qu'un
  scroll en validation interne et pas de comparaison externe côte à côte ; le
  texte du formulaire ne revendique ni l'un ni l'autre.
- Suivi publié dans `v1.0.1` (poids inchangés depuis `v1.0.0`) : l'ensemble moyen des 3 seeds
  évalué sur la même validation donne AP 0,4777 (IC 0,4081–0,5397), best F0.5
  0,5015, F0.5@0,5 0,4971 ; c'est mieux que la moyenne des seeds (0,4728) mais
  **moins bon que le meilleur seed unique 27** (AP 0,4846 ; ΔAP apparié −0,0067
  [−0,0280 ; +0,0134]) : aucun gain d'ensemble n'est revendiqué. L'analyse par
  catégorie montre une faible séparation encre / `no_ink` (0,5295 vs 0,4959).
  Les tests locaux d'améliorations peu coûteuses (TTA miroir x, lissage 0,1,
  Dice+BCE, contexte 128 ; suivi seeds 27/42) sont négatifs ou négligeables et
  rien n'a été retenu (`results/r4_0_cheap_improvement_tests.json`, `LIM-16`).
  La variante surface 3D→2D avec agrégation en profondeur et pseudo-labels
  denses R4.0 est aussi clairement négative (ensemble AP 0,3984 ≈ prévalence
  0,3993 vs 0,4777 ; ΔAP apparié −0,0796 [−0,1161 ; −0,0461]) et rejetée
  (`results/r4_0_surface3d2d_variant.json`, `LIM-17`). Ces résultats sont
  publics dans `v1.0.1` ; le texte du formulaire reste centré sur le cœur R4.0
  et ne les surévalue pas.
  Le baseline public `stos` a vu les labels de validation PHerc1667 et n'est pas
  une comparaison externe propre.
- **v1.1.0 (publié le 21/12/2026 UTC)** : R4.2, fine-tune long pré-enregistré depuis
  R4.0 (8 000 updates, vue 128³), atteint les critères internes pré-enregistrés
  (AP moyenne 0,5478 ± 0,0059 ≥ 0,5000 ; ΔAP +0,0750 ± 0,0201 ≥ +0,0200) sur la
  même validation interne PHerc1667 ; 3 poids R4.2 vérifiés. R4.1 reste partiel
  2/3 (exploratoire, sans poids, sans promotion). L'évaluation externe zéro-shot
  PHerc0841 donne ΔAP +0,0235 [0,0081 ; 0,0401] et ΔAUROC +0,0136
  [−0,0006 ; +0,0278] vs R4.0 ; la décision pré-enregistrée est
  **NOT_ESTABLISHED** (IC95 ΔAUROC inclut 0) : aucun gain externe revendiqué.
  Le texte du formulaire reste centré sur R4.0/R4.2 interne et ne surrevendique
  pas PHerc0841.
- Il est **publiable tôt** : les poids finaux R4.0 sont prêts ; ne pas attendre
  R4.1 pour publier une première version conforme. Si R4.1 confirme un gain, une
  mise à jour ou une soumission ultérieure pourra l'ajouter proprement.

## 2. Publications effectuées le 16/12/2026 (commandes de référence)

```bash
cd <public-repo-clone>
python repro/verify_release.py
python repro/smoke_weights_cpu.py --weights-dir weights

git init -b main
git add -A
git commit -m "Island 1 R4.0 Progress Prize package: 3D ink detector + open weights + validation"
# Dépôt public créé vide au préalable :
# gh repo create toskaman/vesuvius-progress-2026-island1-r4 --public --description "R4.0 3D ink detector for Vesuvius Challenge Progress Prizes: open weights, internal validation, limits"
git remote add origin https://github.com/toskaman/vesuvius-progress-2026-island1-r4.git
git push -u origin main
# Téléverser les 3 poids comme assets de release (ils sont ignorés par git) :
gh release create v1.0.0 weights/r4_0_seed13_teacher.pt weights/r4_0_seed27_teacher.pt weights/r4_0_seed42_teacher.pt \
  --title "R4.0 3D ink detector — 3 seeds (internal PHerc1667 validation)" \
  --notes "Compact EMA teacher weights (97.7 MiB each). See README.md and CHECKSUMS.sha256."
```

Ces commandes ont été exécutées le 16/12/2026 ; ne pas les relancer sur le dépôt
publié. Vérifier que les liens de téléchargement dans `README.md` et
`weights/README.md` fonctionnent.

### Release `v1.0.1` (ajouts post-`v1.0.0`, poids identiques)

```bash
cd <public-repo-clone>
python repro/verify_release.py
git add -A
git commit -m "Publish post-v1.0.0 follow-ups: qualitative example, 3-seed ensemble, negative tests and docs"
git push origin main
gh release create v1.0.1 weights/r4_0_seed13_teacher.pt weights/r4_0_seed27_teacher.pt weights/r4_0_seed42_teacher.pt \
  --target main \
  --title "R4.0 follow-ups: qualitative example, 3-seed ensemble and negative tests (weights unchanged)" \
  --notes "Post-v1.0.0 additions with identical R4.0 weights; see README.md and CHECKSUMS.sha256."
```

Puis vérifier sur un clone public neuf de `v1.0.1` avec les poids téléchargés
dans `weights/` : `python repro/verify_release.py` et
`python repro/smoke_weights_cpu.py --weights-dir weights`.

Pour une nouvelle version, mettre à jour `README.md`, `SUBMISSION_GUIDE.md`,
`FINAL_SUBMISSION_DOSSIER.md`, `DISCORD_POST.md` et `THIRD_PARTY_NOTICES.md`,
re-sceller le manifeste, puis pousser. Ne pas modifier le dépôt public scellé
`vesuvius-progress-2026-island4`.

## 3. Champs du formulaire et texte exact à coller

Le formulaire actuel comporte 7 champs : Email, nom complet, description
d'équipe, pseudo Discord facultatif, URL des contributions, description de la
contribution en 4 points, puis accord aux Terms and Conditions.

**Source unique du texte exact :** `FINAL_SUBMISSION_DOSSIER.md`, section 3
(libellés exacts, blocs URL et Contribution à coller mot pour mot, et checklist).
Le texte principal décrit le cœur public R4.0 (`v1.0.0`, toujours identiques dans
`v1.0.1`) ; la section 3 contient aussi les **blocs v1.1.0 utilisables pour la
soumission, la publication effective du 21/12/2026 UTC et la vérification de
`v1.1.0` étant faites** (R4.2,
R4.1 partiel non revendiqué, PHerc0841 `NOT_ESTABLISHED`). Les suivis déjà
publiés dans `v1.0.1` (exemple qualitatif, évaluation de l'ensemble, tests
négatifs) sont documentés séparément sans être surrevendiqués dans le formulaire.

## 4. Contrôles finaux avant soumission (lecture seule)

Sur un clone public avec les poids téléchargés dans `weights/` :

```bash
python repro/verify_release.py                 # attendu : RELEASE_VERIFY_PASS
python repro/smoke_weights_cpu.py --weights-dir weights   # attendu : WEIGHTS_VERIFICATION_PASS
```

Ne pas lancer `repro/seal_manifest.py` ni `repro/build_figures.py` sur le clone
public : ils réécrivent des fichiers scellés. Ces scripts sont réservés aux
mises à jour du paquet avant un nouveau scellement et une nouvelle publication.
Vérifier visuellement `results/figures/validation_summary.svg` et
`results/figures/patch_sensitivity.svg` avant de soumettre le formulaire. Les
quatre figures, dont `results/figures/qualitative_example.svg` et
`results/figures/ensemble_summary.svg`, sont publiées dans `v1.0.1`. Ne jamais publier de données brutes, de labels, de
coordonnées ou de prédictions par point issues de PHerc1667/PHerc0139. Aucun
texte caché n'est publié.

## 5. Après soumission

- Conserver l'e-mail de confirmation du formulaire.
- Publier éventuellement `DISCORD_POST.md` sur le Discord officiel avec le lien
  du dépôt public.
- Si R4.1 se termine et confirme un gain apparié, mettre à jour le paquet avec
  les nouveaux résultats (et les poids R4.1) ou préparer une soumission séparée
  clairement distincte ; ne pas mélanger R4.0 et R4.1 sans libellés explicites.
- Ne pas publier de texte caché ni de scan brut sans accord écrit de Vesuvius.
