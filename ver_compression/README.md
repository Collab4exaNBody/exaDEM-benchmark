# ver_compression : weak scaling d'une compression œdométrique fragmentée

L'échantillon de base contient **1 610 400 fragments** polyédriques, collés par 50 dans des clusters. Il est périodique
en x, y et z, et comprimé en z à vitesse imposée (0,2). Le calcul repart du pas 100 000, réplique l'échantillon N fois
en x avec ses interfaces, puis fait **1000 pas** sans sortie ParaView. Le travail par copie reste constant.

## Contenu

| Fichier | Rôle |
|---|---|
| `init/reprise.dump` | état au pas 100 000 (6,0 Go) : particules, interfaces, domaine. **Non versionné** |
| `init/reprise.shp` | les formes des fragments |
| `init/init.msp` | jeu de données qui a produit la reprise ; `generate.py` y lit la physique |
| `operator/replicate_domain_interaction.cpp` | opérateur exaDEM nécessaire, à placer dans `src/interaction/` |
| `generate.py` | écrit `<machine>_<N>/ws.msp` ; appelé par les scripts de lancement |
| `run_topaze.sh`, `run_adastra.sh` | lancement des cas |
| `collect.py` | tableau des résultats à partir de `logs/` |
| `logs/`, `results.txt`, `results.csv` | journaux et résultats actuels |

## Préparer exaDEM

`replicate_domain` ne copie que les particules. `replicate_domain_interaction` copie aussi les interfaces, y compris
celles qui traversent un bord périodique. Copier le fichier dans `src/interaction/`, relancer `cmake`, compiler, puis
supprimer les anciens `plugins.db`. Les résultats ci-dessous viennent d'exaDEM `4962347` avec cet opérateur.

## Lancer

```bash
./run_topaze.sh a100 1 2          # N = 1 et 2 seulement
./run_topaze.sh milan             # N = 1, 2, 4, ..., 64
./run_adastra.sh mi300a           # aussi mi250x et genoa
DRY_RUN=1 ./run_adastra.sh genoa  # écrit les batchs sans soumettre
python3 collect.py
```

| Machine | N = nombre de | MPI × OpenMP par unité |
|---|---|---|
| `a100` | GPU | 1 × 32 |
| `milan` | nœuds | 16 × 8 |
| `mi300a` | APU | 1 × 24 |
| `mi250x` | cartes (2 GCD chacune) | 2 × 8 |
| `genoa` | nœuds | 24 × 8 |

`EXADEM=/chemin/exaDEM` permet de choisir un autre binaire.

## Résultats actuels (Topaze)

Temps de la boucle en secondes pour 1000 pas, sans l'initialisation. Efficacité par rapport à N = 1.

| N | Fragments | A100 (s) | Efficacité | Milan (s) | Efficacité |
|---:|---:|---:|---:|---:|---:|
| 1 | 1 610 400 | 49,2 | 100,0 % | 129,4 | 100,0 % |
| 2 | 3 220 800 | 56,9 | 86,6 % | 131,2 | 98,6 % |
| 4 | 6 441 600 | 60,2 | 81,7 % | 134,8 | 96,0 % |
| 8 | 12 883 200 | 60,6 | 81,2 % | 143,7 | 90,0 % |
| 16 | 25 766 400 | 61,4 | 80,1 % | 137,0 | 94,5 % |
| 32 | 51 532 800 | pas encore lancé | – | 136,4 | 94,9 % |
| 64 | 103 065 600 | pas encore lancé | – | échec mémoire | – |

- **Contrôle** : la colonne `itf/N` de `collect.py` (interfaces par copie au dernier pas) ne doit pas dépendre de N.
  Elle vaut 6 569 103 pour tous les calculs terminés.
- **Milan, N = 64** : mémoire insuffisante pendant l'initialisation. La reprise ne contient que 32 blocs, donc seuls
  32 rangs lisent et répliquent tout l'échantillon. Les cas d'Adastra équilibrent les particules entre les rangs avant
  la réplication pour l'éviter ; les cas de Topaze ne le font pas encore.
- **Lecture de la reprise** : les journaux actuels ont été obtenus avec l'opérateur `restart`. Les cas générés ici
  lisent `reprise.dump` directement. Les deux donnent les mêmes résultats physiques sur un échantillon de 4500
  fragments (CPU, 1 et 3 copies) ; ce n'est pas encore vérifié sur GPU.
- **Adastra** : rien n'a encore été lancé sur MI250X, MI300A et Genoa.
