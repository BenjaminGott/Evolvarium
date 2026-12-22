# Evolvarium

**Un écosystème qui apprend tout seul.** Deux mondes : une prairie avec des lapins et des renards, et [un océan](#deuxième-monde--locéan-à-trois-espèces) avec des sardines, des thons et des requins. Chaque animal est piloté par un minuscule réseau de neurones. Aucune stratégie n'est codée : fuir, chasser, attendre à l'affût… tout émerge de la sélection naturelle et des mutations.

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

## Deuxième monde : l'océan à trois espèces

![L'océan : sardines, thons et requins après plus de 600 générations de sardines](assets/ocean/hero.gif)

<sub>Petites sardines argentées, thons dorés à nageoires jaunes, grands requins violet ardoise (les mêmes couleurs que leurs courbes). Le plancton va du bleu abysse (rasé) au turquoise (dense). Les bancs de sable beige n'ont pas de plancton et sont trop peu profonds pour les thons et les requins.</sub>

🎬 **Vidéo (48 s)** : [`assets/ocean/evolvarium.mp4`](assets/ocean/evolvarium.mp4), génération 1 puis l'océan évolué à partir du tick 122 450, jusqu'au boom des thons et des requins vers 129 000, avec les trois courbes de population en direct.

Même moteur, une autre config ([`configs/ocean.yaml`](configs/ocean.yaml)) : une chaîne alimentaire à trois niveaux, **plancton → sardines → thons → requins**. Le thon est à la fois chasseur et chassé, ses entrées voient donc les sardines *et* les requins.

| | Mange | Entrées du cerveau | Vision | Vitesse max |
|---|---|---|---|---|
| Sardine | plancton | 12 (plancton, thon le plus proche, son banc, énergie, biais) | 12 | 1,0 |
| Thon | sardines | 14 (sardine la plus proche, banc de sardines, requin le plus proche, son banc, énergie, biais) | 18 | 1,1 |
| Requin | thons | 11 (thon le plus proche, groupe de thons, requin voisin, énergie, biais) | 22 | 1,2 |

Deux règles ajoutées au moteur pour ce monde, toutes deux dans le YAML :
- **Bancs de sable refuges** (`avoids_barren: true`) : thons et requins ne peuvent pas y entrer, les sardines si. Rien n'y pousse, donc s'y cacher coûte de la nourriture.
- **Immigration plafonnée** (`immigration_cooldown: 300`) : quand une espèce passe sous son plancher, des individus arrivent (copies mutées des survivants), mais au plus une fois tous les 300 ticks. Sans ce délai, le plancher nourrissait les requins à l'infini.

### Ce qui a émergé dans l'océan

Arène : même carte, 400 sardines, 60 thons, 12 requins, 600 ticks, reproduction coupée, 3 graines. Pour isoler ce que chaque espèce a appris, on fait évoluer **une seule espèce à la fois** face aux deux autres en génération 1. Les cerveaux évolués viennent du tick 110 000 (générations moyennes : sardines 525, thons 212, requins 54).

![Génération 1 vs cerveaux évolués, océan](assets/ocean/before_after.png)

![Avant / après dans l'océan : cerveaux aléatoires à gauche, évolués à droite](assets/ocean/avant_apres.gif)

**Ce qui est apparu**

- **Les sardines fuient et sprintent.** Face à des thons de génération 1, elles sont mangées à **12 %** au lieu de **60 %**. Leur cap s'aligne sur la direction opposée au thon (cos = **+0,49** contre −0,01), et elles nagent à **91 %** de leur vitesse max quand un thon est en vue, contre 80 % au calme (génération 1 : 46 % dans les deux cas).
- **Les sardines broutent mieux** : 64 % se dirigent vers le plancton le plus dense, contre 44 %.
- **Les thons apprennent deux métiers à la fois.** Comme chasseurs, leur cap vise la sardine (cos = **+0,68** contre +0,02) et ils mangent 86 % des sardines naïves en 600 ticks, contre 60 %. Comme proies, ils fuient les requins (cos = +0,28) et ne sont plus mangés qu'à **16 %** contre **47 %**.
- **Les thons nagent en bancs.** L'indice de Clark-Evans (1 = placement aléatoire, plus bas = plus groupé) passe de 0,94 à **0,54**. C'est le seul regroupement net du projet : les lapins de la prairie ne l'ont jamais fait.
- **Une course aux armements visible.** Quand sardines *et* thons sont évolués, 53 % des sardines sont mangées, presque autant qu'entre deux générations 1 (60 %). Chaque camp a progressé, et les deux progrès s'annulent.

**Ce qui n'est pas apparu**

- **Le refuge sur les bancs de sable.** Quand un thon est en vue, 10 % des sardines évoluées sont sur un banc, contre 15 % en génération 1. Elles ont préféré la fuite en eau libre, où le plancton est.
- **Des requins chasseurs.** Leur cap ne vise pas mieux les thons (cos = −0,07 contre +0,05), ils attrapent 4,1 thons par requin et par 1 000 ticks contre 3,9, et nagent à fond en permanence. Il y a eu seulement **436 naissances de requins** en 130 000 ticks (contre 150 833 pour les sardines) et 341 immigrants : la sélection a eu trop peu de matière, et pendant ce temps les thons, 4 fois plus rapides à évoluer, apprenaient à fuir.

### Les populations de l'océan

![Populations des trois espèces](assets/ocean/populations.png)

| Après les 19 500 premiers ticks | Moyenne | Min - max | Temps passé au plancher (± 2) |
|---|---|---|---|
| Sardines | 475 | 0 - 1 406 | 15 % |
| Thons | 63 | 0 - 284 | 19 % |
| Requins | 4,5 | 1 - 34 | 82 % |

- **Sardines et thons oscillent** avec une période d'environ **1 110 ticks** ; le pic des thons suit celui des sardines d'environ **350 ticks** (corrélation 0,47).
- **Les requins suivent les thons de loin** : décalage d'environ 440 ticks mais corrélation faible (0,29). Ils restent au plancher 82 % du temps et ne décollent que lors de grosses vagues de thons (vers 64 000, 101 000 et 129 000 ticks).
- **Entre 30 000 et 48 000 ticks**, les thons sont restés rares et les sardines se sont stabilisées autour de 350 avec des oscillations amorties, avant que les thons ne reviennent.

![Zoom sur les cycles, en indice 100 = moyenne de chaque espèce](assets/ocean/cycles.png)

![Portraits de phase : thons contre sardines, requins contre thons](assets/ocean/phase.png)

![Générations moyennes des trois espèces](assets/ocean/generations.png)

Les sardines vivent vite (âge max 600 ticks) et atteignent la génération 613 ; les thons 233 ; les requins seulement 58.

### Les champions de l'océan

![Réseaux de la sardine, du thon et du requin champions](assets/ocean/brains.png)

Sardine de génération 520 (11 petits), thon de génération 231 (11 sardines attrapées), requin de génération 56 (15 thons attrapés, 4 petits).

## Comment ça marche

### Le monde
- **Carte torique** (on sort à droite, on rentre à gauche), ou bornée avec `torus: false`.
- **Herbe** sur une grille 160 × 100 : repousse logistique `g += fertilité × (r·g·(1−g) + s)`. La fertilité est un bruit lissé ; les 12 % les moins fertiles sont de la roche.
- **Énergie** : chaque tick coûte `base + coût_mouvement × (v/vmax)²`. Brouter rapporte `5 × herbe mangée`. Un renard qui attrape un lapin gagne `17 + 30 % de l'énergie du lapin`, puis digère 25 ticks.
- **Mort** à énergie nulle ou à l'âge max. **Reproduction** asexuée au-dessus d'un seuil d'énergie : le parent garde 50 %, l'enfant reçoit 40 % (le reste est perdu), et hérite du génome avec des mutations gaussiennes (15 % des poids, σ = 0,25).

### Les sens (tous égocentrés)
Une cible est codée par `(proximité, sin(angle), cos(angle))`, où l'angle est relatif au cap de l'animal et la proximité vaut 1 au contact et 0 au bord du champ de vision.

Les entrées sont construites automatiquement à partir du réseau trophique déclaré dans le YAML (`eats: [...]`) : sondes de nourriture pour les brouteurs, plus proche individu + barycentre de chaque espèce-proie, plus proche individu de chaque espèce-prédateur, puis ses congénères, son énergie et un biais. Le même moteur fait tourner la prairie (2 espèces) et l'océan (3 espèces).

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
python -m evolvarium live --config configs/ocean.yaml                              # l'océan à trois espèces
python -m evolvarium run --config configs/ocean.yaml --out runs/ocean              # son run de référence (~30 min)
python -m evolvarium assets runs/ocean --out assets/ocean                          # ses visuels
pytest                                                                             # 20 tests
```

## Configuration et reproductibilité

Tout est dans [`configs/default.yaml`](configs/default.yaml) (la prairie) et [`configs/ocean.yaml`](configs/ocean.yaml) (l'océan) : qui mange qui, taille du monde, vitesse de repousse, vision, coûts, seuils, taux de mutation… Une clé inconnue lève une erreur, pour ne jamais lancer un run avec une faute de frappe silencieuse.

Un run est entièrement déterminé par `(config, seed)` : un seul générateur NumPy, des checkpoints `.npz` qui incluent l'état du générateur, et des tests qui vérifient que deux mondes de même graine restent identiques, et qu'un run repris depuis un checkpoint suit exactement le run d'origine.

## Structure

```
evolvarium/
  config.py      dataclasses + chargement YAML (N espèces, réseau trophique)
  world.py       ressource, naissance, broutage, chasse, mort, reproduction, un tick
  sensors.py     sens vectorisés (plus proche voisin, barycentre, sondes d'herbe)
  brain.py       génomes, MLP batché, mutations
  population.py  stockage struct-of-arrays d'une espèce
  render.py      rendu Pygame (fenêtre ou hors écran)
  sprites.py     lapins, renards, sardines, thons et requins dessinés en polygones, pré-tournés sur 64 caps
  live.py        fenêtre interactive
  run.py         runs sans affichage, checkpoints
  stats.py       séries temporelles (CSV)
  behavior.py    mesures de comportement et arènes
  plots.py       figures matplotlib
  export.py      GIF (palette partagée + deltas transparents) et MP4
  assets.py      pipeline qui produit tout le dossier assets/
configs/default.yaml   la prairie : lapins, renards
configs/ocean.yaml     l'océan : sardines, thons, requins
tests/
```

## Pistes

- **Cœur Rust** (PyO3) : le calcul des voisins en O(N²) domine ; une grille spatiale en Rust permettrait 10× plus d'animaux.
- **Démo web** via WebAssembly.
- **Mutations de topologie** (NEAT) au lieu d'un MLP fixe.
- **Reproduction sexuée** et coût de la vision, pour voir si des troupeaux finissent par émerger.
