# Production d'un soft pour la génération de livres de bord associé à des routes de voiliers

Outil Python pour calculer des routes de voiliers, lancer des optimisations multi-objectifs et produire des analyses de robustesse, de Pareto et de visualisation.

## Prérequis

- Python 3.12.x est recommandé. Le projet contient déjà un environnement local dans `.venv312`, basé sur Python 3.12.10.
- `pip` à jour.
- Sous Windows, les scripts sont pensés pour être lancés depuis le dossier du projet.

## Dépendances principales

Dépendances requises par les scripts principaux :

- `numpy`
- `matplotlib`
- `xarray`
- `pymoo`
- `pandas`
- `scikit-learn`
- `global-land-mask`
- `cfgrib`
- `plotly`

Dépendances utilisées par les scripts d'analyse et de visualisation :

- `scipy`
- `geopandas`
- `shapely`

Remarques :

- `cfgrib` est nécessaire pour lire les fichiers météo au format GRIB.
- `plotly` est facultatif pour certaines visualisations 3D ; le code prévoit un mode de secours s'il n'est pas installé.
- `Basemap` est optionnel. S'il manque, le projet fournit une solution de remplacement légère pour certains tracés cartographiques.

## Installation

### 1. Créer et activer un environnement virtuel

Depuis le dossier du projet :

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Si vous préférez réutiliser l'environnement déjà fourni avec le projet, activez plutôt `.venv312` :

```powershell
.\.venv312\Scripts\Activate.ps1
```

### 2. Mettre à jour `pip`

```powershell
python -m pip install --upgrade pip
```

### 3. Installer les dépendances

Installez les bibliothèques utilisées par le projet :

```powershell
pip install numpy matplotlib xarray pymoo pandas scikit-learn global-land-mask cfgrib plotly scipy geopandas shapely
```

Si vous utilisez les visualisations cartographiques et que `Basemap` est disponible dans votre environnement, installez-le également.

### 4. Vérifier la présence des données météo

Les scripts d'optimisation et de robustesse attendent les fichiers GRIB dans le dossier `grib/`.

## Exécution

### Lancer le workflow principal d'optimisation

La façon la plus simple sous Windows est d'utiliser le fichier batch :

```powershell
.\launch_moea.bat
```

Ce script lance `main.py` avec le fichier de paramètres stocké dans `#4\params.dat`.

### Lancer manuellement

```powershell
python main.py .\#4\params.dat
```

## Scripts utiles

- `main.py` lance le workflow d'optimisation.
- `genetic.py` contient les opérateurs évolutifs et la définition du problème de routage.
- `indicateur_robustesse.py` calcule les métriques de robustesse locales et globales.
- `pareto_triple.py` compare les fronts de Pareto 2D et 3D et produit des figures.
- `display.py` et `analyse.py` génèrent des diagnostics visuels.

## Données d'entrée

Le projet s'appuie sur plusieurs fichiers et dossiers locaux :

- `#4\params.dat` pour la configuration principale d'exécution.
- `grib/` pour les fichiers météo GRIB.
- `pos_skippers_modified/` et `sol_init/` pour les entrées liées aux routes et les artefacts générés.

## Sorties

Selon le script lancé, les résultats sont écrits dans des dossiers tels que :

- `res/`
- `cache/`
- `TEMP/`

## Dépannage

- Si le chargement des GRIB échoue, vérifiez que `cfgrib` et `eccodes` sont disponibles dans l'environnement Python actif.
- Si une fenêtre de tracé ne s'ouvre pas, vérifiez si le script utilise un backend Matplotlib non interactif ou s'il génère seulement des fichiers.
- Si `Basemap` n'est pas installé, les tracés cartographiques peuvent quand même fonctionner grâce au mécanisme de secours du code, mais certaines fonctionnalités cartographiques peuvent être réduites.
