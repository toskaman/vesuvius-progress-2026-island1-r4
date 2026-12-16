# Guide de publication et de soumission — Progress Prizes, décembre 2026

**État réel :** paquet publié sur GitHub le 16/12/2026 et release `v1.0.0` avec
les trois poids téléversés ; formulaire de soumission non envoyé.
La soumission au formulaire reste à faire par l'auteur avant la date limite.

- Règles officielles : <https://scrollprize.org/prizes>
- FAQ : <https://scrollprize.org/faq>
- Formulaire **December 2026 Progress Prizes** :
  <https://docs.google.com/forms/d/e/1FAIpQLSf79zOCx905RYLP0LnlKZpOrlQfCu1oI7hApFwiQAPDJSwiew/viewform>
- Date limite : **31/12/2026 23:59 Pacific** = **01/01/2027 08:59 CET**.
- Dépôt public :
  `https://github.com/toskaman/vesuvius-progress-2026-island1-r4`
  (le dépôt `vesuvius-progress-2026-island4` existant n'est pas modifié).

Les règles autorisent plusieurs soumissions et plusieurs prix par mois. Cette
contribution est distincte du paquet Îlot 4 (calibration OOD papyrus nu) : ici il
s'agit d'un **détecteur d'encre 3D réel avec poids ouverts et validation interne
PHerc1667**, pas d'un outil d'audit.

## 1. Pourquoi ce paquet est aligné sur les critères Progress Prizes

- Il avance directement la **détection d'encre** (méthode, modèle, poids ouverts),
  pas seulement l'analyse ou l'évaluation.
- Il fournit un **gain quantitatif réel mesurable** : AP 0,4728 ± 0,0146,
  F0.5 0,4981 ± 0,0144 sur 1 891 tuiles / 158 385 points PHerc1667, 3 seeds.
- Il est **reproductible hors ligne** (`verify_release.py`, test CPU des poids,
  figures depuis JSON) et documenté (rapport technique, limites, manifeste).
- Il est honnête : validation interne uniquement, pas de holdout, R4.1 non
  revendiqué, sensibilité secondaire signalée comme non comparable.
- Il est **publiable tôt** : les poids finaux R4.0 sont prêts ; ne pas attendre
  R4.1 pour publier une première version conforme. Si R4.1 confirme un gain, une
  mise à jour ou une soumission ultérieure pourra l'ajouter proprement.

## 2. Publication effectuée le 16/12/2026 (commandes de référence)

```bash
cd G:/Papyrus/vesuvius-progress-2026-island1-r4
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
`weights/README.md` fonctionnent, puis refaire `python repro/verify_release.py`
sur un clone public où les poids ont été téléchargés dans `weights/`.

Pour une nouvelle version, mettre à jour `README.md`, `SUBMISSION_GUIDE.md`,
`DISCORD_POST.md` et `THIRD_PARTY_NOTICES.md`, re-sceller le manifeste, puis
pousser. Ne pas modifier le dépôt public scellé `vesuvius-progress-2026-island4`.

## 3. Champs du formulaire — texte anglais prêt à adapter

1. **Email** : compte Google de l'auteur.
2. **Nom complet / équipe** : à remplir par l'auteur.
3. **Nom d'affichage Discord** : facultatif.
4. **URL de la contribution open source / publique** :
   `https://github.com/toskaman/vesuvius-progress-2026-island1-r4`.
5. **Description (anglais)** :

> **Which scroll data did you work on?**
> Public PHerc1667 CT volume (`20251217075048-2.399um-0.2m-78keV-masked.zarr`)
> and public STOS ink scribbles. Training uses PHerc1667 seed-only scribbles
> (5,081 rows / 776,978 points); validation is the frozen PHerc1667 internal
> validation partition (1,119 rows / 158,385 points / 1,891 tiles at patch 128).
> No PHerc0139 holdout data was evaluated or opened, and no `PHerc. Paris. 4`
> data was accessed.
>
> **How does it increase the probability of reading the scrolls?**
> It contributes a reproducible, open-weight 3D ink detector that predicts ink
> directly inside small CT cubes (96³ view, 128³ = 0.307 mm evaluation patch, far
> below the 2.5 mm limit) without surface segmentation or 2D render at inference.
> Three seeds and the full evaluation/audit protocol are released so the model
> can be scored consistently on public data and used as a 3D building block in
> reading pipelines. This is a direct ink-detection contribution, not an audit
> tool alone.
>
> **What evidence is provided?**
> Real 3-seed internal PHerc1667 validation: AP 0.4728 ± 0.0146 and best F0.5
> 0.4981 ± 0.0144 across 1,891/1,891 tiles and 158,385/158,385 finite points
> (63,249 positive / 95,136 negative); spatial block bootstrap with 2.5 mm blocks
> (1,043 vox, 229 blocks, 1,000 draws, seed 13); F0.5@0.5 = 0.4930 ± 0.0097.
> Three compact EMA-teacher weight files are released; each was verified bitwise
> equal (319/319 tensors) to the original teacher state dict, with a CPU synthetic
> forward test. Offline package verification and checksums pass. A secondary
> 32-tile top-ink patch-size sensitivity is reported separately and explicitly
> marked as non-comparable and non-holdout.
>
> **What are the limitations?**
> Internal validation on one scroll only, not holdout and not cross-scroll; no
> readable-text claim; best-F0.5 threshold is selected in-sample; top-ink
> sensitivity tiles have inflated prevalence; R4.1 (seed+grown) is pre-registered
> but was not complete at this release snapshot and is not claimed. No raw CT
> scans, labels, coordinates or per-point predictions are redistributed; original
> code, documentation, aggregate results and exported model weights are MIT,
> while the underlying Vesuvius Challenge data (not redistributed) remain
> CC BY-NC 4.0 with attribution. This matches public Vesuvius Challenge model
> releases such as `scrollprize/ink_canonical_2um` (MIT weights, CC BY-NC 4.0
> CT data). No prize outcome is claimed.

6. **Conditions** : cocher l'accord. En cas de gain, fournir les informations de
   paiement sous 30 jours et rendre le paquet ouvert selon les règles.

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
`results/figures/patch_sensitivity.svg` avant de soumettre le formulaire. Ne
jamais publier de données brutes, de labels, de coordonnées ou de prédictions
par point issues de PHerc1667/PHerc0139. Aucun texte caché n'est publié.

## 5. Après soumission

- Conserver l'e-mail de confirmation du formulaire.
- Publier éventuellement `DISCORD_POST.md` sur le Discord officiel avec le lien
  du dépôt public.
- Si R4.1 se termine et confirme un gain apparié, mettre à jour le paquet avec
  les nouveaux résultats (et les poids R4.1) ou préparer une soumission séparée
  clairement distincte ; ne pas mélanger R4.0 et R4.1 sans libellés explicites.
- Ne pas publier de texte caché ni de scan brut sans accord écrit de Vesuvius.
