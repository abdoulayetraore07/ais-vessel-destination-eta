# Guide de l'équipe 12 : le challenge « Port Oracle »

Ce guide sert à toute l'équipe et peut aussi être donné tel quel à un agent
IA. Il dit ce qu'est le challenge, pourquoi chaque choix a été fait, où en
sont les scores, comment lancer le code et ce qu'il reste à faire. Les
chiffres viennent des exécutions du dépôt (version 3, décembre 2026). Les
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

Un navire de commerce est pris en plein trajet dans les eaux danoises. Le
participant voit :

- la trace AIS parcourue jusque-là ;
- les caractéristiques du navire ;
- la destination et l'ETA que l'équipage a tapées, telles qu'elles étaient
  au moment de la coupe.

Il doit prédire, sous la forme d'**une seule table de probabilités jointe** :

- **où** le navire s'arrêtera ensuite, parmi 82 classes : 69 ports, 12 sorties
  de la zone couverte, ou « ailleurs » ;
- **quand**, parmi 13 tranches d'heures restantes, bornées par
  `[0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 36, 48, 72, ∞]`.

Le score est la log-vraisemblance négative (NLL) de ce qui s'est vraiment
passé, avec un plancher `P_MIN = 1e-6`. Elle se décompose exactement en une
partie *où* et une partie *quand*
(`benchmark/benchmark_utils/metric.py`). Plus le score est bas, mieux c'est.

La vraie question scientifique est celle-ci : **quand faut-il croire ce que
l'équipage a tapé, et quand faut-il le contredire avec la trace ?**

## 3. Les données

- **Source** : messages AIS de l'Autorité maritime danoise (DMA), sur
  <http://aisdata.ais.dk/>, de juin à décembre 2026. Ils sont réutilisables
  selon les conditions des données publiques danoises, avec attribution.
- **Volume** : 3,9 milliards de messages bruts, transformés en 41 467
  échantillons de 6 638 navires.
  - Entraînement : 38 264 trajets de 5 589 navires.
  - Test public : 1 629 navires, un échantillon chacun.
  - Test privé : 1 574 navires, un échantillon chacun.
- **Hygiène** :
  - on garde seulement les navires de commerce avec un IMO valide (pas de
    plaisance) ;
  - les identifiants sont anonymisés par un hachage salé, dont le sel reste
    chez l'organisateur et n'est jamais commité ;
  - on plafonne à 2 trajets par navire et par semaine.
- **Pipeline** (`pipeline/`) : on détecte les arrêts, on regroupe les ports
  et les sorties de zone, on extrait des trajets port à port. En
  entraînement, chaque trajet est coupé une fois, uniformément entre 15 min
  après le départ et l'arrivée. En test, on tire des **instants de
  calendrier** (environ un toutes les 4 h, 211 au total) et on photographie
  les navires en mer à cet instant, un seul par navire. Tout est seedé
  (`SEED = 2026`).
- Les participants reçoivent un zip préparé de 21 Mo, sans les labels privés.
  Il est dans `data_release/ais_where_when_data.zip`.

## 4. Pourquoi ces choix

| Choix | Pourquoi |
|---|---|
| Entraînement de juin à octobre, test en novembre-décembre | On prédit le futur, comme en déploiement. |
| 15 % des navires gardés hors de l'entraînement | Environ 33 % des trajets de test sont faits par des navires jamais vus. Le classement les montre à part (`nll_public_B`). |
| Public et privé séparés par navire, au hasard | Ce sont deux échantillons indépendants des mêmes mois. Les deux jeux classent les baselines dans le même ordre. |
| **Un seul trajet de test par navire** | Corrige une fuite trouvée en version 1, détaillée sous ce tableau. |
| **Test = instants de calendrier** (version 3) | L'ancienne coupe entre 10 % et 90 % du trajet bornait le temps restant entre e/9 et 9e (e = temps écoulé) : un masque gagnait 0,03 nat pour HGB et 0,21 pour l'équipage. Avec des instants de calendrier, 20 % des vérités sortent de cette borne et le masque coûte 1,57 nat. C'est aussi la question réelle : « à cet instant, où vont les navires en mer ? ». Plusieurs coupes par trajet restent exclues : une coupe tardive révèle le futur d'une coupe précoce. |
| **Table de congestion retirée** (version 3) | Le trafic voisin permettait de retrouver la date de la coupe à 3,3 h près (voisin le plus proche à 0,1 h), et il n'apportait aucun gain mesurable. |
| **Validation croisée pondérée par la durée** | Le test favorise les longs trajets (on les croise plus souvent en mer). Pondérer chaque échantillon d'entraînement par sa durée aligne `nll_cv` sur le test. |
| **Destination et ETA de l'équipage en entrée** (`crew_dest`, `crew_eta_h`) | Mesuré en version 2 : le modèle de mouvement combiné à l'équipage passe de 2,75 à 2,31 en NLL, et le top-1 de 63 % à 73 %. On prend la dernière valeur diffusée avant la coupe (jointure « as-of »). On retire les chiffres de la destination, et l'ETA est convertie en heures après la coupe, sinon elle révélerait la date. |
| Table jointe où × quand et NLL | Elle évalue l'incertitude et pas seulement le meilleur choix. Elle punit l'excès de confiance, et elle se découpe exactement en *où* + *quand*. |
| Validation croisée en 3 plis groupés par navire (GroupKFold) sur la plateforme | Le modèle est entraîné sur Codabench. `nll_cv` vérifie qu'il ne surapprend pas les navires. |
| Phase unique, limite d'1 h, 5 soumissions par jour, du 1er février au 31 mars 2027 | Voir `competition.yaml`. |
| **Capsule temporelle = classement officiel** | Les données AIS brutes sont publiques : 290 échantillons de test sur 300 se ré-identifient par leur dernier point, et arrondir les positions à 1 km ne suffit pas (le vrai navire reste toujours parmi les candidats). Aucun découpage ne bloque ça. Le classement officiel est donc la re-notation de chaque soumission, telle quelle, sur des trajets d'avril 2027, qui n'existent pas encore pendant la compétition (`docs/time_capsule.md`, règle 7 de `pages/terms.md`). |
| Scores secondaires | `brier_crew` : le modèle sait-il quand l'équipage se trompe ? `port_mse` (privé) : erreur sur le nombre d'arrivées par port dans les 24 h, la vue du capitaine de port. Ils ne changent pas le classement. |

**La fuite corrigée (`analysis/experiments/chain_leak.py`).** En version 1, un
même navire avait plusieurs trajets de test. Pour 63 % des trajets de test
publics, la destination figurait parmi les ports de départ des autres
trajets de test du même navire. En exploitant cette information, on gagnait
0,25 de NLL (de 2,79 à 2,54).

**Ce qui a été testé puis écarté** (`analysis/experiments/README.md`,
bootstrap apparié par navire, IC à 95 %) :

- le trafic autour du navire au moment de la coupe : −0,006 [−0,015 ; +0,003],
  donc pas de gain mesurable ;
- la météo prévue ECMWF (vent et houle) : +0,002 [−0,009 ; +0,014], donc pas
  de gain ;
- l'équipage « frais » (âge et nombre de changements du message) :
  −0,006 [−0,014 ; +0,001] ;
- tout est rejouable dans `analysis/experiments/` (`audit_v3.json` réunit
  les chiffres de l'audit de la version 3).

On ajoute une entrée seulement si elle apporte un gain mesurable.

L'audit des attaques possibles (16 attaques, dont les fuites corrigées) est dans
`docs/red_team.md`.

## 5. Scores des baselines (NLL, plus bas = mieux)

| Modèle | Validation croisée | Public | Privé | Nouveaux navires (public) | Top-1 |
|---|---|---|---|---|---|
| Dummy (loi a priori) | 5,66 | 5,43 | 5,33 | 5,32 | 21 % |
| Crew-only (croire l'équipage) | 4,09 | 4,01 | 4,00 | 3,95 | 53 % |
| kNN-wake (navires passés ici) | 3,87 | 3,48 | 3,30 | 3,39 | 50 % |
| GRU-joint (réseau récurrent sur la trace) | 3,82 | 3,29 | 3,16 | 3,20 | 54 % |
| **HGB-factorized (exemple de soumission)** | 2,95 | 2,66 | 2,62 | 2,61 | 69 % |
| Ensemble | 2,93 | 2,64 | 2,60 | 2,59 | 70 % |

Ce qu'il faut retenir :

- Les scores sont plus hauts qu'en version 2 : le test penche vers les longs
  trajets, plus durs, et la borne d'horizon a disparu. C'est voulu.
- Combiner la trace et l'équipage fait gagner 0,63 nat sur le meilleur modèle
  qui n'utilise que la trace, et 1,35 nat sur l'équipage seul.
- `brier_crew` (public) : HGB 0,13 contre 0,19 pour l'équipage seul.
  `port_mse` (privé) : HGB 0,029 contre 0,049.
- L'erreur standard du score public est d'environ 0,045. L'écart entre HGB et
  Ensemble (0,02) est donc dans le bruit.
- Le bundle complet (ingestion et notation) tourne en 1 min 38 s sur CPU,
  loin de la limite d'1 h.

## 6. Installer et lancer

Python 3.12 (c'est la version de la CI) :

```bash
git clone https://github.com/abdoulayetraore07/ais-vessel-destination-eta
cd ais-vessel-destination-eta
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt torch       # torch sert au GRU
benchopt prepare benchmark -d Real          # extrait data_release/*.zip
benchopt run benchmark --config local_config.yml    # Dummy + HGB, 3 plis
benchopt run benchmark -d Simulated         # test rapide sans données
benchopt test benchmark --skip-install      # vérifications de design
```

- Pour lancer une baseline précise : `-s Crew-only`, `-s kNN-wake`,
  `-s GRU-joint`, `-s Ensemble`.
- Le starting kit se trouve dans `starting_kit.ipynb`, généré depuis
  `starting_kit.py` : modifie le `.py`, puis lance
  `jupytext --to notebook starting_kit.py -o starting_kit.ipynb` et
  ré-exécute le notebook.
- Le visualiseur est `viz/viewer.html`, à ouvrir dans un navigateur. Il
  rejoue 40 trajets avec les paris du modèle.

**Écrire une soumission** (`benchmark/benchmark_utils/base_solver.py`) :

- Un dossier contient `submission.py` avec `class Solver(CompetSolver)`. Tout
  le code Python doit tenir dans ce fichier.
- `get_model(meta)` construit le modèle. `meta` contient les classes, les
  lieux, `time_edges` et `submission_dir`.
- `fit(model, train)` est optionnel.
- `model.predict(data)` doit renvoyer un tableau `(n, 82, 13)` de
  probabilités.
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
2. **Essayer de battre l'exemple de soumission** (2,66 en public). Ça
   vérifie que le challenge laisse une vraie marge de progression. Voici
   des pistes :
   - un modèle de séquence sur la trace avec l'équipage en entrée ;
   - un apprentissage de la fiabilité de l'équipage par type de navire ;
   - un graphe des routes ;
   - un recalibrage.
3. **Rendre le dépôt public.** C'est nécessaire pour que le lien de
   téléchargement des données marche pour les participants. La décision
   revient à l'équipe.
4. **Mettre la compétition en ligne sur Codabench** : envoyer le bundle et
   faire au moins une soumission notée. La décision revient aussi à
   l'équipe.
5. **Page github.io** avec le visualiseur, pour présenter le projet, à faire
   à la fin.
6. **Remplir le tableur du cours** avec les pseudos GitHub et Codabench, puis
   envoyer le lien du dépôt et celui de la compétition aux enseignants.
