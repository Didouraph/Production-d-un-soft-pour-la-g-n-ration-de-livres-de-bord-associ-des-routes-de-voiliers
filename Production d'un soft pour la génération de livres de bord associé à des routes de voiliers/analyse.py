from sol import *
from model_robuste import *
from model_chauveau import *

import subprocess
from pathlib import Path
import os
import matplotlib.pyplot as plt
from scipy.spatial import ConvexHull, convex_hull_plot_2d
import numpy as np
from math import radians, cos

import geopandas as gpd
from shapely.geometry import LineString
from shapely.ops import unary_union

import pandas as pd
import shutil

from datetime import datetime, timedelta

try:
	from mpl_toolkits.basemap import Basemap
except ImportError:
	class Basemap:
		def __init__(self, *args, **kwargs):
			pass

		def drawcoastlines(self, *args, **kwargs):
			pass

		def fillcontinents(self, *args, **kwargs):
			pass

		def drawmapboundary(self, *args, **kwargs):
			pass

		def __call__(self, lon, lat):
			return lon, lat

sys.setrecursionlimit(999999999)






















def fichierGribToUse(date_testcase):
	fichiers_dates = {}
	# Parcourir tous les fichiers dans le dossier
	for fichier in os.listdir("grib"):
		# Extraire la partie date du nom de fichier
		date_str2 = fichier.split(".")[0]  # Supprime l'extension et tout après
		date_grib = datetime.strptime(date_str2, "%Y_%m_%d_%H")
		if date_grib <= date_testcase:
			fichiers_dates[fichier] = date_grib
	date_plus_proche = max(fichiers_dates.values())
	fichier_plus_proche = [fichier for fichier, date in fichiers_dates.items() if date == date_plus_proche][0]
	return str(str(fichier_plus_proche))
#print(fichierGribToUse(datetime.strptime("2023_12_01_8","%Y_%m_%d_%H")))



paramFile = "./#1/params.dat"
params = []
with open(paramFile, 'r') as fichier:
	for ligne in fichier:
		if len(ligne.strip().split(": ")) > 1:
			params.append(ligne.strip().split(": ")[1])
		else:
			params.append("")

a = datetime.strptime("2023-11-30 17:00:00","%Y-%m-%d %H:%M:%S")

model = Model(str(params[9]),params[27])
model.define_param( 
	float(params[0]), #wakesize
	float(params[1]), #conesize
	float(params[2]), #endcone
	float(params[3]), #epsilon
	float(params[4]), #pangle
	float(params[5]), #ptime
	float(params[6]), #maxpoints
	float(params[7]), #maxfinish
	int(params[8]),   #fullangle
	float(params[13]),#reductiontaille
	float(params[21]),#voisinage
	str(a) #datestart
	)

InitPoint = Point()
InitPoint.Px_lat = 14.0
InitPoint.Py_lon = -61.0
InitPoint.t = 0.0
#-----------------------
endPoint = Point()
endPoint.Px_lat = 47.0
endPoint.Py_lon = -3.0
endPoint.t = 0.0
#-----------------------
model.definePoint(InitPoint,endPoint)


for fichiers in os.listdir("pos_skippers_modified"):
	#-----------------------
	LonMin = InitPoint.Py_lon -5.0
	LonMax = endPoint.Py_lon +5.0
	Latmin = InitPoint.Px_lat -5.0
	Latmax = endPoint.Px_lat +5.0
	#-----------------------
	plt.figure(figsize=(8, 6))# taille figure
	plt.xlim(LonMin, LonMax)
	plt.ylim(Latmin, Latmax)
	plt.grid(True)
	#-----------------------
	m = Basemap(projection='merc',llcrnrlat=Latmin,urcrnrlat=Latmax,llcrnrlon=LonMin,urcrnrlon=LonMax,lat_ts=20,resolution='c')
	m.drawcoastlines()
	m.fillcontinents(color='coral',lake_color='white')
	m.drawmapboundary(fill_color='white') 
	#-----------------------
	a = datetime.strptime("2023-11-30 17:00:00","%Y-%m-%d %H:%M:%S")
	#-----------------------
	print("======================== " + fichiers)
	with open("pos_skippers_modified/"+fichiers, 'r') as fichier:
		fig, ax = plt.subplots()
		scatters = []
		infobulles = []

		point_prev = None
		#-----------------------
		for ligne in fichier:
			heuresPlus = float(ligne.split("\n")[0].split(" ")[2])
			if heuresPlus < 1.0:
				heuresPlus = 1.0

			Weather_Grib_filename = fichierGribToUse(a + timedelta(hours=heuresPlus))
			print(Weather_Grib_filename)
			model.weather.readWeather("grib/"+Weather_Grib_filename)
			model.define_param( 
				float(params[0]), #wakesize
				float(params[1]), #conesize
				float(params[2]), #endcone
				float(params[3]), #epsilon
				float(params[4]), #pangle
				float(params[5]), #ptime
				float(params[6]), #maxpoints
				float(params[7]), #maxfinish
				int(params[8]),   #fullangle
				float(params[13]),#reductiontaille
				float(params[21]),#voisinage
				str(a + timedelta(hours=heuresPlus)) #datestart
				)

			point = Point()
			point.Px_lat = float(ligne.split("\n")[0].split(" ")[0])
			point.Py_lon = float(ligne.split("\n")[0].split(" ")[1])
			
			if point_prev is not None:

				boatDir = dirToPoint(point_prev,point)
				print("boat dir : " , boatDir)

				boatParams = model.getBoatSpeed(point_prev,boatDir)
				print("boat speed : " , boatParams[0])
				print("wind to boat dir : " , boatParams[1])

				windParams = model.weather.getweather(point_prev)
				print("wind dir : " , windParams[0])
				print("wind speed : " , windParams[1])







				centralPoint = Point()
				centralPoint.Px_lat = (point_prev.Px_lat+point.Px_lat) / 2
				centralPoint.Py_lon = (point_prev.Py_lon+point.Py_lon) / 2
				#-----------------------
				distance = distanceToPoint(centralPoint,point)
				angle = dirToPoint(centralPoint,point)
				#-----------------------
				p1 = Point()
				p2 = Point()
				#-----------------------
				p1.Px_lat , p1.Py_lon = arrivalPoint(centralPoint,angle+90,distance)
				p2.Px_lat , p2.Py_lon = arrivalPoint(centralPoint,angle-90,distance)
				#-----------------------
				rectangle = []
				rectangle.append(point)
				rectangle.append(p2)
				rectangle.append(point_prev)
				rectangle.append(p1)
				rectangle.append(point)
				#-----------------------
				liste_Lat = [point.Px_lat for point in rectangle]
				liste_Lon = [point.Py_lon for point in rectangle] 
				x , y = m(liste_Lon,liste_Lat)
				#-----------------------
				plt.fill(x, y, color='blue', linestyle='-', linewidth=1)
				#-----------------------
				ligne = []
				ligne.append(point_prev)
				ligne.append(point)
				#-----------------------
				liste_Lat = [point.Px_lat for point in ligne]
				liste_Lon = [point.Py_lon for point in ligne] 
				x , y = m(liste_Lon,liste_Lat)
				#-----------------------
				plt.plot(x, y, color='red', linestyle='-', linewidth=1)

				pVent = Point()
				pVent.Px_lat , pVent.Py_lon = arrivalPoint(point_prev,-1*windParams[0],windParams[1])
				#-----------------------
				ligne = []
				ligne.append(point_prev)
				ligne.append(pVent)
				#-----------------------
				liste_Lat = [point.Px_lat for point in ligne]
				liste_Lon = [point.Py_lon for point in ligne] 
				x , y = m(liste_Lon,liste_Lat)
				#-----------------------
				plt.plot(x, y, color='green', linestyle='-', linewidth=2)


				x,y = m(point_prev.Py_lon,point_prev.Px_lat)
				# Point noir visible
				ax.plot(x, y, marker='o', linestyle='-', color='black', markersize=5)
				# Scatter invisible (pour survol)
				sc = ax.scatter(x, y, s=50, color='none', edgecolors='none')  # interactif mais invisible
				scatters.append(sc)
				# Infobulle associée à ce point (vitesse du bateau)
				infobulles.append("Boat speed: " + str(boatParams[0]) + "\n" + "Boat Dir: " + str(boatDir) + "\n" + "Wind to boat dir: " + str(boatParams[1]) + "\n" + "Wind dir: " + str(windParams[0]) + "\n" + "Wind speed: " + str(windParams[1]))


			point_prev = point

	#-----------------------
	annot = ax.annotate("", xy=(0,0), xytext=(10,10), textcoords="offset points",bbox=dict(boxstyle="round", fc="w"),arrowprops=dict(arrowstyle="->"))
	annot.set_visible(False)

	def on_move(event):
		if event.inaxes == ax:
			for i, sc in enumerate(scatters):
				cont, ind = sc.contains(event)
				if cont:
					pos = sc.get_offsets()[ind["ind"][0]]
					annot.xy = pos
					annot.set_text(infobulles[i])
					annot.set_visible(True)
					fig.canvas.draw_idle()
					return
			if annot.get_visible():
				annot.set_visible(False)
				fig.canvas.draw_idle()

	fig.canvas.mpl_connect("motion_notify_event", on_move)

	#-----------------------
	plt.show()