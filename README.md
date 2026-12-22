# Evolvarium

**Des animaux qui naissent idiots et finissent par inventer la fuite, la chasse, l'affût et les bancs de poissons. Sans qu'une seule ligne de code ne leur dise quoi faire.**

<p align="center">
  <img src="assets/hero.gif" width="49%" alt="La prairie : lapins et renards après 550 générations">
  <img src="assets/ocean/hero.gif" width="49%" alt="L'océan : sardines, thons et requins après 600 générations de sardines">
</p>

Chaque animal a un cerveau minuscule (une centaine de poids). En génération 1, ces poids sont tirés au hasard : les lapins tournent en rond, les renards passent à côté de leurs proies. Ceux qui mangent survivent, ceux qui survivent font des petits, et les petits héritent du cerveau de leur parent avec quelques mutations. Quelques centaines de générations plus tard, on regarde ce qui est apparu.

Deux mondes tournent sur le même moteur :

| | La prairie | L'océan |
|---|---|---|
| Chaîne alimentaire | herbe → lapins → renards | plancton → sardines → thons → requins |
| Générations en fin de run | 570 pour les lapins, 168 pour les renards | 613 pour les sardines, 233 pour les thons, 58 pour les requins |
| Moment fort | les renards inventent l'affût | les thons apprennent à chasser et à fuir en même temps |
| Vidéo (48 s) | [`assets/evolvarium.mp4`](assets/evolvarium.mp4) | [`assets/ocean/evolvarium.mp4`](assets/ocean/evolvarium.mp4) |

## Ce qu'on voit évoluer

Chaque chiffre ci-dessous vient d'une arène : même carte, mêmes positions de départ, reproduction coupée, 600 ticks, moyenne sur 3 graines. On met face à face des cerveaux de génération 1 et des cerveaux évolués, et on mesure.

### La prairie : lapins et renards

![Mêmes conditions de départ : cerveaux aléatoires à gauche, évolués à droite](assets/avant_apres.gif)

- **Les lapins ont appris à fuir.** Face aux mêmes renards, 16 % des lapins évolués se font manger, contre 55 % en génération 1. Quand un renard approche, ils partent dans la direction opposée.
- **Les renards ont appris à chasser.** Un renard évolué attrape 65 % de proies en plus et vise le lapin le plus proche dès qu'il le voit.
- **Puis ils ont inventé l'affût.** Quand aucun lapin n'est en vue, un renard évolué s'arrête net (vitesse 0 %, contre 75 % au hasard). Il économise son énergie et laisse les lapins, qui courent en permanence, venir à lui. Personne n'a codé ce comportement.
- **Une course aux armements.** Renards évolués contre lapins évolués : 41 % de lapins mangés. Chaque espèce a progressé, et chacune rattrape une partie des progrès de l'autre.

### L'océan : sardines, thons et requins

![Mêmes conditions de départ dans l'océan : cerveaux aléatoires à gauche, évolués à droite](assets/ocean/avant_apres.gif)

- **Les sardines fuient et sprintent.** Face à des thons de génération 1, 12 % se font manger, contre 60 %. Quand un thon est en vue, elles accélèrent à 91 % de leur vitesse max.
- **Les thons font deux métiers à la fois.** Prédateurs des sardines et proies des requins, ils ont appris à viser les unes et à fuir les autres. Les requins de génération 1 n'en attrapent plus que 16 %, contre 47 %.
- **Les thons nagent en bancs.** Un thon évolué est presque deux fois plus près de son voisin que s'ils étaient placés au hasard (indice de Clark-Evans de 0,94 à 0,54). C'est le seul vrai groupe apparu dans le projet.
- **La Reine Rouge.** Sardines évoluées contre thons évolués : 53 % de sardines mangées, presque autant qu'au départ. Les deux camps courent de plus en plus vite pour rester à la même place.

### Ce qui n'est pas apparu

L'évolution ne donne pas tout ce qu'on espère, et c'est aussi ce qui la rend intéressante à regarder.

- Les lapins ne forment pas de troupeaux, et les renards ne chassent pas en meute.
- Les sardines ne se cachent pas sur les bancs de sable où les gros poissons ne vont pas : elles préfèrent fuir en eau libre, là où est le plancton.
- Les requins n'ont rien appris. Avec 436 naissances en 130 000 ticks (contre 150 833 pour les sardines), la sélection n'a pas eu assez de matière, et pendant ce temps les thons apprenaient à leur échapper.

<details>
<summary>Tous les chiffres avant / après</summary>

![Génération 1 contre génération 510, prairie](assets/before_after.png)
![Génération 1 contre cerveaux évolués, océan](assets/ocean/before_after.png)

Les valeurs brutes sont dans [`assets/metrics.json`](assets/metrics.json) et [`assets/ocean/metrics.json`](assets/ocean/metrics.json).
</details>

## Des cycles qui ressemblent à la vraie nature

<p align="center">
  <img src="assets/cycles.png" width="49%" alt="Cycles lapins et renards">
  <img src="assets/ocean/cycles.png" width="49%" alt="Cycles sardines, thons et requins">
</p>

Les populations oscillent toutes seules, comme dans les manuels d'écologie. Dans la prairie, les lapins explosent, rasent l'herbe, s'effondrent, et les renards suivent avec environ 340 ticks de retard, sur un cycle de 1 060 ticks. Dans l'océan, le même motif se répète entre sardines et thons (cycle de 1 110 ticks, retard de 350), et les requins ne décollent que lors des grosses vagues de thons.

<details>
<summary>Populations complètes, portraits de phase et générations</summary>

![Populations de la prairie](assets/populations.png)
![Populations de l'océan](assets/ocean/populations.png)
![Portrait de phase de la prairie](assets/phase.png)
![Portraits de phase de l'océan](assets/ocean/phase.png)
![Générations de la prairie](assets/generations.png)
![Générations de l'océan](assets/ocean/generations.png)
</details>

## Le cerveau des champions

![Lapin et renard champions](assets/brains.png)
![Sardine, thon et requin champions](assets/ocean/brains.png)

Les meilleurs individus de chaque espèce, poids par poids : vert pour un poids positif, rouge pour un négatif, épaisseur selon l'intensité. Le renard champion a attrapé 16 lapins dans sa vie, le requin champion 15 thons.

## L'essayer

```bash
git clone https://github.com/BenjaminGott/Evolvarium && cd Evolvarium
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m evolvarium live                              # la prairie, en direct
python -m evolvarium live --config configs/ocean.yaml  # l'océan
```

Dans la fenêtre : `Espace` pause, `+` / `-` vitesse, clic sur un animal pour voir son champ de vision, son énergie et sa génération, `S` capture, `C` sauvegarde.

<details>
<summary>Autres commandes</summary>

```bash
python -m evolvarium run --out runs/default                                  # run de référence de la prairie (~20 min)
python -m evolvarium run --config configs/ocean.yaml --out runs/ocean         # celui de l'océan (~30 min)
python -m evolvarium assets runs/default                                      # régénère assets/
python -m evolvarium assets runs/ocean --out assets/ocean                     # régénère assets/ocean/
python -m evolvarium live --checkpoint runs/default/checkpoints/tick_0115000.npz  # reprendre un monde évolué
python -m evolvarium run --out runs/default --resume --ticks 50000            # prolonger un run
python -m evolvarium gif --checkpoint <fichier.npz> --out film.mp4 --panel     # GIF ou MP4 selon l'extension
python -m evolvarium live --skin simple                                       # points au lieu des sprites
pytest                                                                        # 20 tests
```
</details>

## Sous le capot

- **Le cerveau** : un réseau `entrées → 8 → 2` en `tanh`. Les deux sorties sont la rotation et la vitesse.
- **Les sens**, tous relatifs au regard de l'animal : la nourriture devant, à gauche et à droite, la proie et le prédateur les plus proches, le centre du groupe visible, son énergie. Ils sont construits automatiquement à partir de qui mange qui dans le fichier de config, ce qui permet de faire tourner deux ou trois espèces avec le même code.
- **L'évolution** : pas de rétropropagation, pas de fonction de score. Un animal qui a assez d'énergie fait un petit, qui hérite de son génome avec des mutations gaussiennes. La mort fait le reste.
- **La vitesse** : Python et NumPy, sans boucle sur les individus. Tous les cerveaux d'une espèce sont évalués en un seul `einsum`, ce qui permet de faire vivre plus de 1 000 animaux en temps réel.
- **Reproductible** : un run dépend seulement de la config et de la graine. Les sauvegardes contiennent tout l'état du monde, et un run repris depuis une sauvegarde suit exactement le run d'origine.
- **Configurable** : tout est dans [`configs/default.yaml`](configs/default.yaml) et [`configs/ocean.yaml`](configs/ocean.yaml). Une clé mal orthographiée lève une erreur.

Stack : Python, NumPy, Pygame, matplotlib, imageio, PyYAML, Pillow.

<details>
<summary>Structure du code</summary>

```
evolvarium/
  config.py      config YAML, N espèces et réseau trophique
  world.py       un tick : sens, mouvement, broutage, chasse, mort, reproduction
  sensors.py     sens vectorisés
  brain.py       génomes, réseau batché, mutations
  population.py  une espèce en struct-of-arrays
  render.py      rendu Pygame (fenêtre ou hors écran)
  sprites.py     les cinq animaux, dessinés en polygones
  live.py        fenêtre interactive
  run.py         runs sans affichage, sauvegardes
  behavior.py    arènes et mesures de comportement
  plots.py       graphiques
  export.py      GIF et MP4
  assets.py      génère tout le dossier assets/
configs/         la prairie et l'océan
tests/
```
</details>

## La suite

- Un cœur en Rust pour faire vivre dix fois plus d'animaux.
- Une démo jouable dans le navigateur avec WebAssembly.
- Des cerveaux dont la forme évolue aussi, pas seulement les poids.
- La reproduction sexuée, pour voir si les troupeaux et la chasse en meute finissent par apparaître.
