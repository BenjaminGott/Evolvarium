# Evolvarium

**Un écosystème qui apprend tout seul.** Des lapins et des renards, chacun piloté par un minuscule réseau de neurones. Aucune stratégie n'est codée : fuir, chasser, attendre à l'affût… tout émerge de la sélection naturelle et des mutations.

![Evolvarium : la carte vivante après plus de 550 générations](assets/hero.gif)

<sub>Lapins crème aux longues oreilles, renards roux à queue blanche, tous orientés selon leur cap. L'herbe passe du beige (rasée) à l'olive puis au vert sapin (dense) ; le gris pierre est de la roche stérile.</sub>

🎬 **Vidéo (48 s)** : [`assets/evolvarium.mp4`](assets/evolvarium.mp4), génération 1 puis génération 510, avec les courbes de population en direct.

---

## En bref

| | |
|---|---|
| Monde | carte torique 160 × 100, herbe qui repousse (logistique), 12 % de roche |
| Animaux | lapins (mangent l'herbe) et renards (mangent les lapins), jusqu'à ~1 100 individus |
| Cerveau | MLP 12 → 8 → 2 (lapins) et 11 → 8 → 2 (renards), `tanh`, ~120 poids par animal |
| Apprentissage | neuroévolution pure : l'enfant hérite du génome du parent + mutations gaussiennes |
| Stack | Python + NumPy (tous les cerveaux en un seul `einsum`), Pygame, matplotlib, imageio |
| Run de référence | 130 000 ticks, graine 42, ~19 min sur un cœur CPU, 141 685 naissances de lapins |

## Ce qui a émergé

Pour comparer sans biais, on place des cerveaux dans une **arène** : même carte, mêmes positions de départ, 300 lapins et 30 renards, 600 ticks, reproduction coupée, moyenne sur 3 graines. Les cerveaux de **génération 1** sont aléatoires ; ceux de **génération 510** sont tirés de la population du run de référence au tick 115 000.

![Génération 1 vs génération 510](assets/before_after.png)

![Avant / après : mêmes conditions de départ, cerveaux aléatoires à gauche, évolués à droite](assets/avant_apres.gif)

**Les lapins ont appris à fuir.**
- Face aux mêmes renards de génération 1, seuls **16 %** des lapins évolués se font manger en 600 ticks, contre **55 %** des lapins aléatoires (**−70 %**).
- Quand un renard est en vue, le nouveau cap d'un lapin évolué s'aligne avec la direction opposée au renard : cos moyen **+0,24**, contre **0,00** au hasard.
- Ils tournent vers la sonde d'herbe la plus verte **56 %** du temps (contre 42 %).
- Leur « solution » pour la vitesse est brutale : ils courent à **98-99 %** de la vitesse max en permanence, menace ou pas. Courir coûte de l'énergie, mais l'herbe rapporte assez pour que ce soit rentable.

**Les renards ont appris à chasser… et à attendre.**
- Face aux mêmes lapins de génération 1, un renard évolué attrape **15,5** proies / 1 000 ticks contre **9,4** (**+65 %**), et ils vident **93 %** de la population en 600 ticks.
- Quand un lapin est en vue, leur nouveau cap pointe vers lui : cos moyen **+0,55** (contre 0,03).
- **Affût** : sans proie en vue, un renard évolué **s'arrête** (vitesse moyenne **0 %**, contre 75 % au hasard). Il économise son énergie et laisse les lapins, qui courent tout le temps, venir dans son champ de vision. Personne n'a codé ce comportement.

**Course aux armements.** Renards évolués contre lapins évolués : 41 % de lapins mangés, entre les deux extrêmes (16 % et 93 %). Chaque espèce s'adapte à l'autre.

**Ce qui n'a *pas* émergé (dans ce run).**
- *Troupeaux* : l'indice de Clark-Evans des lapins reste à **0,97** (1 = répartition aléatoire, < 1 = groupés), contre 0,96 en génération 1. Pas de regroupement mesurable.
- *Encerclement* : quand ≥ 2 renards entourent un lapin, leurs directions sont plutôt *moins* réparties autour de lui qu'au hasard (indice 0,27 contre 0,34). Les renards chassent en solo.

Toutes ces valeurs sont dans [`assets/metrics.json`](assets/metrics.json) et se régénèrent avec une commande (voir plus bas).

## Les populations

![Populations au fil du temps](assets/populations.png)

Deux rythmes se superposent :

- **Un cycle rapide lapins / herbe / renards** de **~1 060 ticks** (autocorrélation 0,93 à cette période). Les lapins explosent quand l'herbe est haute, rasent la prairie, s'effondrent, l'herbe repousse… Les renards suivent avec **~340 ticks de retard** (corrélation 0,62 après filtrage des tendances lentes), soit un tiers de période : la signature de Lotka-Volterra.
- **Des vagues lentes de renards** de 10 000 à 30 000 ticks, irrégulières : des phases où les renards prospèrent (jusqu'à 250) alternent avec des phases où ils survivent à peine.

![Zoom sur 30 000 ticks : les deux espèces indexées sur leur moyenne](assets/cycles.png)

| | min | moyenne | max |
|---|---|---|---|
| lapins | 30 | 436 | 1 122 |
| renards | 6 | 66 | 250 |

<img src="assets/phase.png" width="440" alt="Portrait de phase : boucles lapins / renards">

**Plancher de population.** Pour qu'une extinction ne remette pas l'évolution à zéro, une espèce qui passe sous un seuil (30 lapins, 6 renards) reçoit des « immigrants » clonés (avec mutation) depuis les survivants. Sur le run de référence, cela représente **786 lapins** (0,55 % des naissances) et **57 renards** (0,6 %). Les renards sont restés à 8 individus ou moins 12 % du temps. Mettre `min_population: 0` dans le YAML désactive ce filet.

![Générations écoulées](assets/generations.png)

Les lapins vivent vite (âge max 700 ticks) : génération moyenne **510** au tick 115 000 et **578** au maximum en fin de run. Les renards, plus lents à se reproduire, atteignent la génération **169**.

## Le cerveau d'un champion

![Réseaux du lapin et du renard champions](assets/brains.png)

Le lapin champion (génération 508, 5 petits) et le renard champion (génération 153, 16 proies dans sa vie) au tick 115 000. Vert = poids positif, rouge = négatif, épaisseur = intensité. Les liaisons faibles sont masquées.

## Comment ça marche

### Le monde
- **Carte torique** (on sort à droite, on rentre à gauche), ou bornée avec `torus: false`.
- **Herbe** sur une grille 160 × 100 : repousse logistique `g += fertilité × (r·g·(1−g) + s)`. La fertilité est un bruit lissé ; les 12 % les moins fertiles sont de la roche.
- **Énergie** : chaque tick coûte `base + coût_mouvement × (v/vmax)²`. Brouter rapporte `5 × herbe mangée`. Un renard qui attrape un lapin gagne `17 + 30 % de l'énergie du lapin`, puis digère 25 ticks.
- **Mort** à énergie nulle ou à l'âge max. **Reproduction** asexuée au-dessus d'un seuil d'énergie : le parent garde 50 %, l'enfant reçoit 40 % (le reste est perdu), et hérite du génome avec des mutations gaussiennes (15 % des poids, σ = 0,25).

### Les sens (tous égocentrés)
Une cible est codée par `(proximité, sin(angle), cos(angle))`, où l'angle est relatif au cap de l'animal et la proximité vaut 1 au contact et 0 au bord du champ de vision.

| Lapin (12 entrées, vision 13) | Renard (11 entrées, vision 18) |
|---|---|
| herbe sous lui + 3 sondes à gauche / devant / à droite | lapin le plus proche (3) |
| renard le plus proche (3) | barycentre des lapins visibles + densité (3) |
| barycentre du troupeau visible + densité (3) | renard voisin le plus proche (3) |
| énergie, biais | énergie, biais |

### Le cerveau
Un MLP `entrées → 8 → 2` en `tanh`. Sorties : **rotation** (× rotation max) et **vitesse** (ramenée dans [0, 1] × vitesse max).

Tous les génomes d'une espèce sont dans une matrice `(N, G)`. Un tick évalue **tous les cerveaux d'un coup** :

```python
hidden = np.tanh(np.einsum("ni,nih->nh", inputs, W1) + b1)
out    = np.tanh(np.einsum("nh,nho->no", hidden, W2) + b2)
```

Les distances entre animaux (avec repliement torique) sont aussi calculées en matrices, sans boucle Python sur les individus.

## Lancer

```bash
git clone https://github.com/BenjaminGott/Evolvarium && cd Evolvarium
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m evolvarium live                    # fenêtre Pygame
python -m evolvarium run --out runs/default  # run de référence sans affichage (~20 min)
python -m evolvarium assets runs/default     # régénère tout le dossier assets/
```

**Commandes de la fenêtre live** : `Espace` pause · `+` / `-` vitesse (jusqu'à 64 ticks par image) · `Clic` sélectionner un animal (affiche son champ de vision, son énergie, sa génération) · `S` capture PNG · `C` checkpoint · `Échap` quitter.

Autres commandes :

```bash
python -m evolvarium live --checkpoint runs/default/checkpoints/tick_0115000.npz  # reprendre un monde évolué
python -m evolvarium run --out runs/default --resume --ticks 50000                 # prolonger un run
python -m evolvarium gif --checkpoint <fichier.npz> --out film.mp4 --panel          # GIF ou MP4 selon l'extension
python -m evolvarium run --seed 7 --out runs/seed7                                 # autre graine
python -m evolvarium live --skin simple                                            # points et triangles au lieu des sprites
pytest                                                                             # 17 tests
```

## Configuration et reproductibilité

Tout est dans [`configs/default.yaml`](configs/default.yaml) : taille du monde, vitesse de repousse, vision, coûts, seuils, taux de mutation… Une clé inconnue lève une erreur, pour ne jamais lancer un run avec une faute de frappe silencieuse.

Un run est entièrement déterminé par `(config, seed)` : un seul générateur NumPy, des checkpoints `.npz` qui incluent l'état du générateur, et un test qui vérifie que deux mondes de même graine restent identiques.

## Structure

```
evolvarium/
  config.py      dataclasses + chargement YAML
  world.py       herbe, naissance, broutage, chasse, mort, reproduction, un tick
  sensors.py     sens vectorisés (plus proche voisin, barycentre, sondes d'herbe)
  brain.py       génomes, MLP batché, mutations
  population.py  stockage struct-of-arrays d'une espèce
  render.py      rendu Pygame (fenêtre ou hors écran)
  sprites.py     lapins et renards dessinés en polygones, pré-tournés sur 64 caps
  live.py        fenêtre interactive
  run.py         runs sans affichage, checkpoints
  stats.py       séries temporelles (CSV)
  behavior.py    mesures de comportement et arènes
  plots.py       figures matplotlib
  export.py      GIF (palette partagée + deltas transparents) et MP4
  assets.py      pipeline qui produit tout le dossier assets/
configs/default.yaml
tests/
```

## Pistes

- **Cœur Rust** (PyO3) : le calcul des voisins en O(N²) domine ; une grille spatiale en Rust permettrait 10× plus d'animaux.
- **Démo web** via WebAssembly.
- **Mutations de topologie** (NEAT) au lieu d'un MLP fixe.
- **Reproduction sexuée** et coût de la vision, pour voir si des troupeaux finissent par émerger.
