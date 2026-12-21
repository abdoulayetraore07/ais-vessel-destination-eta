# Guide de l'équipe 12 : le challenge « Port Oracle »

Ce guide sert à toute l'équipe et peut aussi être donné tel quel à un agent
IA. Il dit ce qu'est le challenge, pourquoi chaque choix a été fait, où en
sont les scores, comment lancer le code et ce qu'il reste à faire. Les
chiffres viennent des exécutions du dépôt (version Sea-Lane, 21 décembre
2026). Les
détails sont dans les fichiers cités.

> Pour un agent IA : la source de vérité est le code et les fichiers cités
> ici. Ne modifie ni le découpage des données, ni la métrique, ni les entrées
> sans relire la section « Pourquoi ces choix » et `docs/red_team.md`. Ne
> publie rien sur Codabench et ne rends pas le dépôt public : ces deux étapes
> sont décidées par l'équipe.

## 1. Le cours et ce qu'on doit rendre

- Cours DataCamp 2026, M2 Data Science IP Paris (Thomas Moreau, Pedro
  Rodrigues). La partie de groupe compte pour 50 % de la note.
- On doit rendre un challenge Codabench qui fonctionne, construit à partir du
  [template officiel](https://github.com/x-datascience-datacamp/template_codabench).
  Le livrable comprend le dépôt GitHub, le `starting_kit.ipynb` exécuté avec
  ses sorties, et la compétition en ligne avec au moins une soumission notée.
- La note porte sur trois points, et seul ce que le starting kit montre
  compte (voir la section « DataCamp course » du `README.md`) :
  1. les données sont intéressantes ;
  2. la question est intéressante et ces données peuvent y répondre ;
  3. l'évaluation répond à la question : métrique, découpage, absence de
     fuite, accord entre les scores public et privé.
- Date limite : 1er février 2027.

## 2. Le challenge en une minute

À un instant donné, un navire de commerce est en mer dans les eaux danoises.
Le participant voit :

- la trace AIS parcourue jusque-là (positions en km, vitesse, cap, statut) ;
- les caractéristiques du navire ;
- la destination et l'ETA que l'équipage a tapées, telles qu'elles étaient
  à cet instant.

Il doit prédire **où sera le navire dans 1, 2, 4, 8, 16 et 24 heures**,
sous la forme de **25 scénarios** : 25 trajectoires possibles de 6
positions chacune, en km (`predict` renvoie `(n, 25, 6, 2)`). Un navire à
l'entrée du Grand Belt part au nord ou au sud : les scénarios disent quelles
routes, avec quelle probabilité (combien des 25 prennent chaque route) et à
quelle vitesse. Une fois arrivé (à quai, ou sorti de la zone), le navire
reste à son point d'arrivée.

Le score est l'**energy score** (`benchmark/benchmark_utils/metric.py`),
une règle strictement propre pour une prévision jointe : on gagne en
moyenne en tirant les scénarios dans la loi qu'on croit vraiment. Chaque
horizon est divisé par la distance typique parcourue à cet horizon (21, 38,
68, 116, 172, 199 km, mesurées sur l'entraînement), pour qu'aucun horizon ne
domine. Plus bas = mieux.

En option, le modèle peut aussi fournir `predict_proba` : la table de
probabilités du prochain port (82 classes : 69 ports, 12 sorties, «
ailleurs ») × heures restantes (13 tranches), notée par la NLL. Elle est
affichée mais ne classe pas.

La question : **lire le mouvement pour les premières heures, deviner la
destination pour la journée, et savoir quand croire l'équipage.**

## 3. Les données

- **Source** : messages AIS de l'Autorité maritime danoise (DMA), sur
  <http://aisdata.ais.dk/>, de juin à décembre 2026, réutilisés selon les
  conditions des données publiques danoises, avec attribution. La page des
  conditions de la DMA ne cite pas l'AIS explicitement ; on applique
  l'attribution demandée pour les données publiques danoises.
- **Volume** : 3,9 milliards de messages bruts, transformés en 41 522
  échantillons de 6 661 navires.
  - Entraînement : 38 242 échantillons de 5 590 navires.
  - Test public : 1 670 navires, un échantillon chacun.
  - Test privé : 1 610 navires, un échantillon chacun.
- **Coordonnées** : UTM zone 32N (EPSG:25832) en km, moins (500, 6 200).
  Erreur de distance au pire 0,31 % sur toute la zone (0,21 % à Bornholm),
  contre 9,6 % avec l'ancienne échelle locale (`r5_proj.json`).
- **Cibles** : position à min(coupe + h, arrivée), interpolée entre les
  deux messages qui l'entourent. Si ces messages sont à plus de 2 h l'un de
  l'autre (trou radio, 3 % des labels), le label est marqué `pos_ok =
  False` et sorti du score.
- **Pipeline** (`pipeline/`) : arrêts, ports, sorties de zone, trajets port
  à port. En entraînement, chaque trajet est coupé une fois, uniformément.
  En test, on tire des **instants de calendrier** (198, environ un toutes
  les 4 h du 2 novembre au 4 décembre) et on photographie les navires en
  mer sur un trajet, un seul échantillon par navire. Les instants s'arrêtent
  7 jours avant la fin des données. Tout est seedé (`SEED = 2026`).
- **Hygiène** : seulement les navires de commerce avec un IMO valide ;
  identifiants anonymisés par un hachage salé (le sel n'est jamais
  commité) ; au plus 2 trajets par navire et par semaine.
- Les participants reçoivent un zip préparé, sans les labels privés, dans
  `data_release/ais_where_when_data.zip`.

## 4. Pourquoi ces choix

| Choix | Pourquoi |
|---|---|
| **Positions à +1..+24 h en 25 scénarios** (tour 4, validé le 21/12) | Une table « port × heure » ne dit pas où est le navire entre-temps, et un point moyen tombe entre deux routes. Mesuré au tour 4 : prendre de vrais trajets passés (B4b) bat la prévision ponctuelle HGB de 22 % (z = 17). |
| **Energy score**, horizons divisés par la distance typique | Strictement propre pour une prévision jointe. Sans échelle, +16 h et +24 h font 77 % du score ; avec, chaque horizon pèse 16 à 18 %. La règle a été écrite avant de classer quoi que ce soit (`round5/PREREG_weighting.md`) et appliquée telle quelle. Le score en km est affiché à côté. |
| Pas minADE (erreur du meilleur scénario) | Il récompense les scénarios éparpillés partout (démonstration au §4 du kit). |
| Labels dans un trou radio > 2 h sortis | Une interpolation sur des heures de silence est une ligne droite, souvent sur terre (48 % des cas au-delà de 2 h). Le classement ne change pas avec un masque à 1 h ou 2 h. |
| **Instants de test jusqu'à 7 jours avant la fin des données** | Avant, la dernière semaine ne gardait que 5 % des navires éligibles (les trajets devaient finir dans les données) : biais vers les trajets courts. Corrigé au tour 5. |
| Entraînement de juin à octobre, test en novembre-décembre | On prédit le futur, comme en déploiement. |
| 15 % des navires gardés hors de l'entraînement | Un tiers des échantillons de test sont des navires jamais vus. Le classement les montre à part (`es_public_B`). |
| Public et privé séparés par navire, au hasard | Deux échantillons indépendants des mêmes mois : même ordre des baselines sur les deux. |
| **Un seul échantillon de test par navire** | Corrige une fuite de la version 1 (détails sous le tableau). |
| **Validation croisée « forward chaining »**, puis un entraînement sur tout le train | Chaque pli valide sur un bloc de jours plus tardif, avec des navires tenus à l'écart, comme le test. Le modèle entraîné sur tout le train fait seul les prédictions de test (4 répétitions sur Codabench). |
| **Destination et ETA de l'équipage en entrée** | Dernière valeur diffusée avant la coupe ; chiffres retirés de la destination ; ETA en heures après la coupe (sinon elle donnerait la date). |
| **Table port + ETA optionnelle** | Gardée comme sortie secondaire (validé le 21/12) : utile pour les ports, et B4/B5 s'en servent en interne. Sans table, la table uniforme est notée (6,97) dans une colonne non classante. |
| Phase unique, limite d'1 h, 5 soumissions par jour, du 1er février au 31 mars 2027 | Voir `competition.yaml`. |
| **Capsule temporelle = classement officiel** | Les données AIS brutes sont publiques : 290 échantillons de test sur 300 se ré-identifient par leur dernier point. Le classement officiel re-note chaque soumission, telle quelle, sur des instants d'avril 2027 (`docs/time_capsule.md`, règle 7 de `pages/terms.md`). Testé de bout en bout le 21/12 sur une fenêtre fictive. |

**La fuite corrigée (`analysis/experiments/chain_leak.py`).** En version 1, un
même navire avait plusieurs trajets de test. Pour 63 % des trajets de test
publics, la destination figurait parmi les ports de départ des autres
trajets de test du même navire. En exploitant cette information, on gagnait
0,25 de NLL.

**Les vérifications du tour 5** (`analysis/experiments/r5_*.json`,
scripts dans `analysis/experiments/round5/`) :

- deux bons modèles se séparent : B4 − B5 = 0,103 en public, erreur
  standard 0,006 (par navire comme par instant), z = 18,5 ;
- le bruit de tirage des 25 scénarios (20 graines) vaut 3 % de cet écart ;
- casser le lien entre horizons (permutation) dégrade l'energy score avec
  z ≈ 20 à 30 : le score récompense des trajectoires cohérentes ;
- même ordre des baselines sur public, privé et chaque mois d'août à
  décembre (modèles entraînés sur juin-juillet) ; les scores dérivent
  d'environ 10 % en quatre mois, les écarts non ;
- calibration : B5 met 90 % des vérités dans ses 80 % centraux (un peu trop
  large : de la marge pour faire mieux) ;
- sélection : 75 % des navires en mouvement sont éligibles ; les navires à
  passagers passent de 12 % à 7 % (sous l'alerte de 10 points).

**Ce qui a été testé puis écarté** dans les versions précédentes
(`analysis/experiments/README.md`) : trafic voisin, météo ECMWF, fraîcheur
du message de l'équipage, coupes multiples par trajet (fuite), acquisition
active de l'équipage (gain non distinguable du hasard pondéré par
l'entropie).

L'audit des attaques possibles (20 lignes) est dans `docs/red_team.md`.

## 5. Scores des baselines (energy score, plus bas = mieux)

| Modèle | Valid. croisée | Public | Privé | km (privé) | Nouveaux navires (privé) |
|---|---|---|---|---|---|
| B0-static (le navire ne bouge pas) | 2,335 | 2,277 | 2,308 | 279 | 2,259 |
| B1-dead-reckoning (ligne droite) | 2,010 | 2,131 | 2,125 | 363 | 2,185 |
| B2-hgb-point (un point par horizon) | 0,759 | 0,710 | 0,684 | 96 | 0,709 |
| B3-knn-wake (traces des navires passés ici) | 0,692 | 0,634 | 0,622 | 92 | 0,610 |
| B4-port-then-track (port prédit, puis vrais trajets) | 0,728 | 0,670 | 0,650 | 80 | 0,665 |
| **B5-sea-lane (exemple de soumission)** | 0,644 | 0,566 | 0,556 | 71 | 0,568 |

Ce qu'il faut retenir :

- En km, ne pas bouger bat la ligne droite (les navires tournent, ralentissent
  et accostent) ; avec les horizons à l'échelle, c'est l'inverse, car la
  ligne droite est bonne les premières heures.
- B3 (kNN) est le meilleur de 1 à 4 h, B4 bat B3 à 16 et 24 h, B5 est le
  meilleur à partir de 8 h et au total.
- B5 = HGB du port (comme la v3) + trajets réels choisis sur le mouvement
  (vitesse, cap), alignés sur le navire (l'écart s'efface avec un temps de
  8 h), et tirages stratifiés.
- NLL de la table optionnelle (privé) : B4 et B5 2,635 ; sans table 6,972.
- Le bundle complet (ingestion et notation, 4 entraînements) tourne en
  2 min 38 s sur CPU, loin de la limite d’1 h.

## 6. Installer et lancer

Python 3.12 (c'est la version de la CI) :

```bash
git clone https://github.com/abdoulayetraore07/ais-vessel-destination-eta
cd ais-vessel-destination-eta
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
benchopt prepare benchmark -d Real          # extrait data_release/*.zip
benchopt run benchmark --config local_config.yml    # les 6 baselines
benchopt run benchmark -d Simulated         # test rapide sans données
benchopt test benchmark --skip-install      # vérifications de design
```

- Pour lancer une baseline précise : `-s B3-knn-wake`, `-s B5-sea-lane`,
  etc.
- Le starting kit se trouve dans `starting_kit.ipynb`, généré depuis
  `starting_kit.py` : modifie le `.py`, puis lance
  `jupytext --to notebook starting_kit.py -o starting_kit.ipynb` et
  ré-exécute le notebook.
- Le visualiseur est `viz/viewer.html`, à ouvrir dans un navigateur. Il
  rejoue 40 navires et leurs 25 scénarios heure par heure.

**Écrire une soumission** (`benchmark/benchmark_utils/base_solver.py`) :

- Un dossier contient `submission.py` avec `class Solver(CompetSolver)`. Tout
  le code Python doit tenir dans ce fichier.
- `get_model(meta)` construit le modèle. `meta` contient les classes, les
  lieux, `time_edges` et `submission_dir`.
- `fit(model, train)` est optionnel.
- `model.predict(data)` doit renvoyer un tableau `(n, 25, 6, 2)` de
  positions en km. `model.predict_proba(data)`, optionnel, renvoie
  `(n, 82, 13)`.
- On ne peut pas installer de paquet supplémentaire ni utiliser de données
  externes.
- Pour tester une soumission en local, ajoute son chemin dans
  `local_config.yml`, sous `solver`.

**Ce que seul l'organisateur peut faire.** Le zip des participants ne contient
pas les labels privés. Le vrai `bundle.zip` pour Codabench, avec
`reference_data`, et la reconstruction complète des données (environ 40 Go,
3 à 4 h) se font avec les données de l'organisateur. Une sauvegarde de ces
données est gardée hors du dépôt. Si tu as besoin du bundle, demande-le à
Abdoulaye.

**Contribuer.**

1. Crée une branche et ouvre une pull request vers `main`.
2. La CI (`.github/workflows/test.yml`) lance `flake8`, `benchopt test`, un
   essai des baselines sur `Simulated`, et le chemin bundle → ingestion →
   notation sur des données synthétiques. Elle doit rester verte.
3. Ne commite jamais de gros fichiers de données (hors `data_release/`) ni de
   secret.

## 7. Ce qu'il reste à faire

1. **Relire en équipe** le starting kit, `pages/participate.md`,
   `pages/data.md` et `docs/red_team.md`. Cherchez une fuite qu'on aurait
   ratée et signalez tout ce qui n'est pas clair : c'est la meilleure aide
   possible.
2. **Essayer de battre l'exemple de soumission** (0,566 en public). Ça
   vérifie que le challenge laisse une vraie marge de progression. Voici
   des pistes :
   - resserrer les scénarios (B5 couvre 90 % au lieu de 80 %) ;
   - combiner le kNN (meilleur à 1-4 h) et B5 (meilleur à 8-24 h) ;
   - un graphe des routes, ou un modèle génératif de trajectoires ;
   - mieux apprendre quand croire l'équipage.
3. **Le dépôt est public** (décidé le 21/12) : les participants y
   téléchargent les données (`data_release/`) et le starting kit, et les
   profs y ont accès. Pas de page github.io : la démo est
   `viz/viewer.html`, à télécharger et ouvrir dans un navigateur.
4. **Mettre la compétition en ligne sur Codabench**, seulement quand toute
   l'équipe est d'accord : envoyer le bundle (`python
   tools/create_bundle.py`, avec les données de l'organisateur, que seul
   Abdoulaye a), puis faire au moins une soumission notée.
5. **Remplir le tableur du cours** avec les pseudos GitHub et Codabench, puis
   envoyer le lien du dépôt et celui de la compétition aux enseignants.
