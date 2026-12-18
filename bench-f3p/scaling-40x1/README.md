# scaling-40x1 — campagnes de scaling F3P 40x1 (Topaze, Adastra, ...)

Tout part de la solution initiale **40x1** : 400 000 fragments, une poutre 40 × 2 × 10 mm périodique en y.

| Dossier / fichier | Rôle |
|---|---|
| `init_40x1/` | solution initiale : `beam.conf`, `block.shp`, les tubes (`punch.shp`, `support_*.shp`, longs de ±128.3 en y, donc valables jusqu'à 64 copies) et `reference_f3p1gpu.msp` (le `.msp` de `case_40x1x16`, gardé comme référence) |
| `make_scaling_runs.py` | génère les `.msp` et les commandes de lancement d'une machine |
| `weak_20k/` | weak scaling sur 20 000 pas, de 1 à 64 GPU, avec 400 000 fragments par GPU (`replicate_domain` vaut `[1, N, 1]`) |
| `node1_100k/` | comparaison sur un nœud, 100 000 pas, 400 000 fragments |

`--exadem` (ou `--exe`) indique le chemin d'exaDEM **sur la machine cible**. Par défaut, le script prend `$EXADEM`, et sinon `exaDEM` du `PATH`. Sur Topaze, les commandes `ccc_mprun` contiennent `-m scratch,work` (champ `launcher_opts` du profil).

Les `.msp` sont **identiques quelle que soit la machine**. Seules les commandes changent : elles sont dans `commands_<machine>_*.sh` et écrivent leurs logs dans `logs/<machine>/`. Les dossiers générés contiennent des liens symboliques vers `init_40x1/`. Chaque run écrit dans son propre `dir_name`, ce qui permet de tous les lancer depuis le même dossier.

## Utilisation

```bash
python3 make_scaling_runs.py --machine topaze  -A <projet> --exadem /chemin/build-exaDEM/exaDEM   # ccc_mprun
python3 make_scaling_runs.py --machine adastra -A <compte> --only weak                            # srun
python3 make_scaling_runs.py --help
```

## Profils machine (`MACHINES` dans le script)

| | GPU par nœud | threads par GPU | cœurs par nœud CPU | équivalent CPU d'1 GPU | GPU du test 1 nœud |
|---|---|---|---|---|---|
| topaze (`a100` / `milan`) | 4 A100 | 32 | 128 | 32 cœurs | 1, 4 |
| adastra (`MI250` / `GENOA`) | 8 GCD | 8 | 192 | 24 cœurs | 1, 4, 8 |

Sur les deux machines, l'équivalence vient de la même règle : un nœud GPU équivaut à un nœud CPU. On peut la changer avec `--cpu-cores-per-gpu`.

## weak_20k

| Fichier | Calcul |
|---|---|
| `f3p<N>gpu-rcb.msp` | N GPU (un rang MPI par GPU), `load_balance_rcb` (le défaut d'exaDEM) |
| `f3p<N>gpu-slab.msp` | N GPU, `load_balance_slab` le long de y, avec le modèle de coût |
| `f3p<N>gpu-rcb-cpu.msp` | équivalent CPU, avec des rangs de 8 threads (`--cpu-threads`) |
| `f3p<N>gpu-slab-cpu.msp` | pareil en slab. Une copie n'a que 6 cellules en y, donc un déséquilibre est attendu (`--no-cpu-slab` pour ne pas générer ces fichiers) |

## node1_100k

Le même cas (40x1) sur un nœud, en RCB, dans ces configurations :

- full OpenMP 1×C ;
- full MPI C×1 ;
- hybride (C/8)×8 ;
- 1 GPU ;
- 4 GPU ;
- 8 GPU (Adastra uniquement).

C est le nombre de cœurs d'un nœud CPU : 128 sur Topaze, 192 sur Adastra.

## Cohérence CPU / GPU

Un `.msp` CPU et le `.msp` GPU correspondant sont produits par le même gabarit. Ils ne diffèrent que par :

- la config incluse : `proto_config_fragmentation_gpu.msp` pour le GPU, `config_fragmentation.msp` pour le CPU (modifiable avec `--cpu-config`) ;
- `dir_name`.

Le reste est identique : la physique, le domaine, `replicate_domain` et le nombre de pas. La physique est celle de `reference_f3p1gpu.msp`.
