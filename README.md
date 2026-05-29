# Production-d-un-soft-pour-la-g-n-ration-de-livres-de-bord-associ-des-routes-de-voiliers

Les dossiers 'pos_skippers_modified', 'grib' et les cas #1 et autre ne sont pas ici pour raison de place sur le github


- Projet Python de generation/analyse de routes de voiliers.
- Dependances principales: numpy, matplotlib, pandas, scipy, xarray, geopandas, shapely, global-land-mask, cfgrib, plotly (optionnel).
- Lecture GRIB via xarray + cfgrib; ecCodes peut etre necessaire sur la machine.
- Scripts principaux: indicateur_robustesse.py (CLI robustesse), pareto_triple.py (CLI Pareto 3 objectifs), analyse.py (visualisation).
- Pas de requirements.txt ni pyproject.toml au moment de la creation du README.
