from model_robuste import *
from genetic import *
from sol import *

import datetime
import matplotlib.pyplot as plt
import sys
import numpy as np
import copy
import os

gribFile = "./vendeeGlobe.grb"
model = Model("./nicolas.dat",gribFile)
params = []
with open("./params.dat", 'r') as fichier:
	# Lire chaque ligne du fichier
	for ligne in fichier:
		params.append(ligne.strip().split(": ")[1])

model.define_param(	
	float(params[0]), #wakesize
	float(params[1]), #conesize
	float(params[2]), #endcone
	float(params[3]), #epsilon
	float(params[4]), #pangle
	float(params[5]), #ptime
	float(params[6]), #maxpoints
	float(params[7]), #maxfinish
	int(params[8])	  #fullangle
	)

GRIBDECALAGETEMPS = 7.0


InitPoint = Point()
InitPoint.Px_lat = 46.0
InitPoint.Py_lon = -1.0
InitPoint.t = GRIBDECALAGETEMPS

endPoint = Point()
endPoint.Px_lat = 0.0
endPoint.Py_lon = -28.0
endPoint.t = 0.0

model.definePoint(InitPoint,endPoint)
model.polar.printNbPolar()



skippers_objectifs = []
skippers_objectifs.append([])
skippers_objectifs.append([])
skippers_objectifs.append([])
skippers_objectifs.append([])
skippers_nom = []
routeSKIPPER = []

# --------------------------------------------
#
#	LECTURE DES DONNES DANS LES FICHIERS
#
# --------------------------------------------

liste_fichiers = os.listdir('./sortieChauveau')
liste_fichiers.sort()

# Parcourt tous les fichiers dans le dossier
for nom_fichier in liste_fichiers:
	chemin_fichier = os.path.join('./sortieChauveau/', nom_fichier)
	if os.path.isfile(chemin_fichier):
		with open(chemin_fichier, 'r') as fichier:
			#LECTURE DE CHAQUE FICHIER 
			routeUnique = []
			contenu = fichier.readlines()

			routeUnique.append(InitPoint)
			temps_fichier = -1.0
			for ligne in contenu:
				pointtemp = Point()
				pointtemp.Px_lat = float(ligne.split(" ")[0])
				pointtemp.Py_lon = float(ligne.split(" ")[1])
				pointtemp.t = float(ligne.split(" ")[2]) +GRIBDECALAGETEMPS
				temps_fichier = pointtemp.t + GRIBDECALAGETEMPS
				routeUnique.append(pointtemp)
			routeUnique.append(endPoint)

			_ , b = list(evaluateOneChrom(routeUnique,model))
			skippers_objectifs[0].append( temps_fichier )
			skippers_objectifs[1].append( b )
			skippers_nom.append(nom_fichier)
			routeSKIPPER.append(routeUnique)

from mpl_toolkits.basemap import Basemap
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon


LonMin = -50.0
LonMax = model.weather.WeatherLastLon
Latmin = 0.0
Latmax = model.weather.WeatherLastLat

plt.figure(figsize=(8, 6))  # Reglez la taille de la figure selon vos besoins

m = Basemap(projection='merc',
			llcrnrlat=Latmin,
			urcrnrlat=Latmax,
			llcrnrlon=LonMin,
			urcrnrlon=LonMax,
			lat_ts=20,
			resolution='i')  # 'i' pour intermediate

# Dessiner les elements de base de la carte
m.drawcoastlines()
m.drawcountries()
m.fillcontinents(color='coral', lake_color='white')
m.drawmapboundary(fill_color='white')
m.drawparallels(np.arange(-90., 91., 10.), labels=[1,0,0,0])
m.drawmeridians(np.arange(-180., 181., 10.), labels=[0,0,0,1])

import math

for i, name in zip(routeSKIPPER, skippers_nom):
	xcoord = [p.Px_lat for p in i]
	ycoord = [p.Py_lon for p in i]
	xcoord, ycoord = m(ycoord, xcoord)  # Projeter les coordonnees (attention a l'ordre)
	m.plot(xcoord, ycoord, marker='', linestyle='-', color='green', alpha=1.0)
	print("LIVRE DE BORD DE skipper " , name)
	for p in range(len(i)):
		if p < len(i)-1:
			print("x:",i[p].Px_lat," lon:",i[p].Py_lon," t:",i[p].t-GRIBDECALAGETEMPS," (windDIR,windFORCE):",model.weather.getweather(i[p])," (boatSpeed,wind2boatDIR):", model.getBoatSpeed(i[p],dirToPoint(i[p],i[p+1])) , "   distToNext:",distanceToPoint(i[p],i[p+1]) )
		else:
			print("x:",i[p].Px_lat," lon:",i[p].Py_lon," t:",i[p].t-GRIBDECALAGETEMPS," (windDIR,windFORCE):",model.weather.getweather(i[p])," (boatSpeed,wind2boatDIR):", model.getBoatSpeed(i[p],dirToPoint(i[p],model.end_point)) , "   distToNext:",distanceToPoint(i[p],model.end_point) )

plt.show()