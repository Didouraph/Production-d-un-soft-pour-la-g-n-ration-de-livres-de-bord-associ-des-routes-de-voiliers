from datetime import datetime
import numpy as np
import math 

import matplotlib.pyplot as plt

import xarray as xr

import random
import os


from global_land_mask import globe

from sol import *
from concurrent.futures import ThreadPoolExecutor

# ---------------------------------------------------- # # ============================= ============================= =============================
#         ██████╗██╗      █████╗ ███████╗███████╗      # #
#        ██╔════╝██║     ██╔══██╗██╔════╝██╔════╝      # #	Class MODEL 
#        ██║     ██║     ███████║███████╗███████╗      # #		contient l'ensemble des données du navire et de la météo du programme
#        ██║     ██║     ██╔══██║╚════██║╚════██║      # #
#        ╚██████╗███████╗██║  ██║███████║███████║      # #
#         ╚═════╝╚══════╝╚═╝  ╚═╝╚══════╝╚══════╝      # #
# ---------------------------------------------------- # # ============================= ============================= =============================
class Model:
	def __init__(self, Polar_filename, Weather_Grib_folder):
		self.polar = Polar()
		self.polar.readPolar(Polar_filename)

		self.weather = Weather()
		self.weather.readWeather(Weather_Grib_folder)

		self.nbGen = 0
		self.modelAI = None

	# ----------------------
	#	définition du modèle
	# ----------------------
	def define_param(self, wakesize, conesize, endcone, epsilon, pangle, ptime, maxpoints, maxfinish, fullangle, reductiontaille, voisinage, datestart):
		self.wakesize = wakesize
		self.conesize = conesize
		self.endcone = endcone
		self.epsilon = epsilon
		self.pangle = pangle
		self.ptime = ptime
		self.maxpoints = maxpoints
		self.maxfinish = maxfinish
		self.fullangle = fullangle

		self.WeatherTimePeriod = 3.0

		self.start_point = Point()
		self.end_point = Point()

		self.length = 0.0
		self.resolution = 0.0

		self.maxD = 0.0

		self.reductiontaille = reductiontaille
		self.voisinage = voisinage
		datestartparam = datetime.strptime(datestart, "%Y-%m-%d %H:%M:%S")
		self.GRIBDECALAGETEMPS = ((datestartparam - self.weather.datestartgrib).total_seconds())/3600
		self.weather.GRIBDECALAGETEMPS = self.GRIBDECALAGETEMPS

	# ----------------------
	#	accessData_maxD
	# ----------------------
	def modifyMaxD(self,newMaxD):
		self.maxD = newMaxD

	# ----------------------
	#	defineStartPoint
	# ----------------------
	def definePoint(self, InitPoint , endPoint):
		self.start_point = InitPoint
		self.end_point = endPoint
		
		self.start_point.calcAll(self)
		self.end_point.calcAll(self)

		self.start_point.distToEnd = distanceToPoint(self.start_point , self.end_point)

		self.maxD   = self.start_point.distToEnd
		self.length = self.start_point.distToEnd
		self.resolution = (self.length / 100.0)

		self.start_point = InitPoint
		


	# ----------------------
	#	Calcul vitesse navire
	# ----------------------
	def getBoatSpeed(self,p,boatDir):
		#récupération de la force du vent aux coordonnées et heure
		"""if not p.Px_lat or not p.Py_lon:
			return 0.0 , 0.0"""

		wind = self.weather.getweather(p)

		#récupération du dictionnaire de vitesse par rapport à l'angle. Situé dans le dictionnaire de la polaire, par rapport à la force du vent
		indiceForce  = min(self.polar.dictionary, key=lambda alpha: abs(alpha - wind[1]))

		dictioForce1 = self.polar.dictionary[indiceForce]
		listeKeyF = list(self.polar.dictionary.keys())

		if indiceForce > wind[1]:
			indiceForce2 =  listeKeyF[listeKeyF.index(indiceForce) -1]
		else:
			if indiceForce == max(listeKeyF):
				indiceForce2 = indiceForce
			else:
				indiceForce2 = listeKeyF[listeKeyF.index(indiceForce) +1]

		dictioForce2 = self.polar.dictionary[ indiceForce2 ]

		win2boatAngle = wind[0] - boatDir
		while win2boatAngle < -180.0:
			win2boatAngle += 360.0
		while win2boatAngle >= 180.0:
			win2boatAngle -= 360.0
		if win2boatAngle < 0.0:
			win2boatAngle = -win2boatAngle


		indiceAngle = min(dictioForce1, key=lambda alpha: abs(alpha - win2boatAngle))

		vitesse_F1_Angle1 = dictioForce1[indiceAngle]
		vitesse_F2_Angle1 = dictioForce2[indiceAngle]

		listeKeyA = list( dictioForce1.keys() )


		#on détermine les deux valeurs d'angles qui viennent entourer notre valeur
		#		soit en prenant l'indice supérieur 
		#		soit en prenant l'indice inférieur
		#		soit si la valeur d'angle == à l'indice de l'angle, en ne prenant pas de valeurs pour "encadrer"
		if indiceAngle > win2boatAngle:
			vitesse_F1_Angle2 = dictioForce1[ listeKeyA[listeKeyA.index(indiceAngle) -1] ]
			vitesse_F2_Angle2 = dictioForce2[ listeKeyA[listeKeyA.index(indiceAngle) -1] ]
		elif indiceAngle < win2boatAngle:
			vitesse_F1_Angle2 = dictioForce1[ listeKeyA[listeKeyA.index(indiceAngle) +1] ]
			vitesse_F2_Angle2 = dictioForce2[ listeKeyA[listeKeyA.index(indiceAngle) +1] ]
		else:
			vitesse_F1_Angle2 = dictioForce1[ listeKeyA[listeKeyA.index(indiceAngle)] ]
			vitesse_F2_Angle2 = dictioForce2[ listeKeyA[listeKeyA.index(indiceAngle)] ]



		#interpolation des données
		if indiceAngle > win2boatAngle:
			vitesse_F1 = interpolation_lineaire(win2boatAngle , listeKeyA[listeKeyA.index(indiceAngle) -1] , indiceAngle , vitesse_F1_Angle2 , vitesse_F1_Angle1)
			vitesse_F2 = interpolation_lineaire(win2boatAngle , listeKeyA[listeKeyA.index(indiceAngle) -1] , indiceAngle , vitesse_F2_Angle2 , vitesse_F2_Angle1)
		elif indiceAngle < win2boatAngle:
			vitesse_F1 = interpolation_lineaire(win2boatAngle , indiceAngle , listeKeyA[listeKeyA.index(indiceAngle) +1] , vitesse_F1_Angle1 , vitesse_F1_Angle2)
			vitesse_F2 = interpolation_lineaire(win2boatAngle , indiceAngle , listeKeyA[listeKeyA.index(indiceAngle) +1] , vitesse_F2_Angle1 , vitesse_F2_Angle2)
		else:
			vitesse_F1 = interpolation_lineaire(win2boatAngle , indiceAngle , listeKeyA[listeKeyA.index(indiceAngle)] , vitesse_F1_Angle1 , vitesse_F1_Angle2)
			vitesse_F2 = interpolation_lineaire(win2boatAngle , indiceAngle , listeKeyA[listeKeyA.index(indiceAngle)] , vitesse_F2_Angle1 , vitesse_F2_Angle2)

		if indiceForce > wind[1]:
			vitesse = interpolation_lineaire(wind[1] , indiceForce2 , indiceForce , vitesse_F2 , vitesse_F1)
		else:
			if indiceForce == max(listeKeyF):
				vitesse = vitesse_F1
			else:
				vitesse = interpolation_lineaire(wind[1] , indiceForce , indiceForce2 , vitesse_F1 , vitesse_F2)

		return (vitesse , win2boatAngle)






	# ----------------------
	#	Calcul vitesse navire
	# ----------------------
	def getBoatSpeedEnsemble(self,p,boatDir,idFichierEnsemble):
		#récupération de la force du vent aux coordonnées et heure
		"""if not p.Px_lat or not p.Py_lon:
			return 0.0 , 0.0"""

		wind = self.weather.getweatherEnsemble(p,idFichierEnsemble)

		#récupération du dictionnaire de vitesse par rapport à l'angle. Situé dans le dictionnaire de la polaire, par rapport à la force du vent
		indiceForce  = min(self.polar.dictionary, key=lambda alpha: abs(alpha - wind[1]))

		dictioForce1 = self.polar.dictionary[indiceForce]
		listeKeyF = list(self.polar.dictionary.keys())

		if indiceForce > wind[1]:
			indiceForce2 =  listeKeyF[listeKeyF.index(indiceForce) -1]
		else:
			if indiceForce == max(listeKeyF):
				indiceForce2 = indiceForce
			else:
				indiceForce2 = listeKeyF[listeKeyF.index(indiceForce) +1]

		dictioForce2 = self.polar.dictionary[ indiceForce2 ]

		win2boatAngle = wind[0] - boatDir
		while win2boatAngle < -180.0:
			win2boatAngle += 360.0
		while win2boatAngle >= 180.0:
			win2boatAngle -= 360.0
		if win2boatAngle < 0.0:
			win2boatAngle = -win2boatAngle


		indiceAngle = min(dictioForce1, key=lambda alpha: abs(alpha - win2boatAngle))

		vitesse_F1_Angle1 = dictioForce1[indiceAngle]
		vitesse_F2_Angle1 = dictioForce2[indiceAngle]

		listeKeyA = list( dictioForce1.keys() )


		#on détermine les deux valeurs d'angles qui viennent entourer notre valeur
		#		soit en prenant l'indice supérieur 
		#		soit en prenant l'indice inférieur
		#		soit si la valeur d'angle == à l'indice de l'angle, en ne prenant pas de valeurs pour "encadrer"
		if indiceAngle > win2boatAngle:
			vitesse_F1_Angle2 = dictioForce1[ listeKeyA[listeKeyA.index(indiceAngle) -1] ]
			vitesse_F2_Angle2 = dictioForce2[ listeKeyA[listeKeyA.index(indiceAngle) -1] ]
		elif indiceAngle < win2boatAngle:
			vitesse_F1_Angle2 = dictioForce1[ listeKeyA[listeKeyA.index(indiceAngle) +1] ]
			vitesse_F2_Angle2 = dictioForce2[ listeKeyA[listeKeyA.index(indiceAngle) +1] ]
		else:
			vitesse_F1_Angle2 = dictioForce1[ listeKeyA[listeKeyA.index(indiceAngle)] ]
			vitesse_F2_Angle2 = dictioForce2[ listeKeyA[listeKeyA.index(indiceAngle)] ]



		#interpolation des données
		if indiceAngle > win2boatAngle:
			vitesse_F1 = interpolation_lineaire(win2boatAngle , listeKeyA[listeKeyA.index(indiceAngle) -1] , indiceAngle , vitesse_F1_Angle2 , vitesse_F1_Angle1)
			vitesse_F2 = interpolation_lineaire(win2boatAngle , listeKeyA[listeKeyA.index(indiceAngle) -1] , indiceAngle , vitesse_F2_Angle2 , vitesse_F2_Angle1)
		elif indiceAngle < win2boatAngle:
			vitesse_F1 = interpolation_lineaire(win2boatAngle , indiceAngle , listeKeyA[listeKeyA.index(indiceAngle) +1] , vitesse_F1_Angle1 , vitesse_F1_Angle2)
			vitesse_F2 = interpolation_lineaire(win2boatAngle , indiceAngle , listeKeyA[listeKeyA.index(indiceAngle) +1] , vitesse_F2_Angle1 , vitesse_F2_Angle2)
		else:
			vitesse_F1 = interpolation_lineaire(win2boatAngle , indiceAngle , listeKeyA[listeKeyA.index(indiceAngle)] , vitesse_F1_Angle1 , vitesse_F1_Angle2)
			vitesse_F2 = interpolation_lineaire(win2boatAngle , indiceAngle , listeKeyA[listeKeyA.index(indiceAngle)] , vitesse_F2_Angle1 , vitesse_F2_Angle2)

		if indiceForce > wind[1]:
			vitesse = interpolation_lineaire(wind[1] , indiceForce2 , indiceForce , vitesse_F2 , vitesse_F1)
		else:
			if indiceForce == max(listeKeyF):
				vitesse = vitesse_F1
			else:
				vitesse = interpolation_lineaire(wind[1] , indiceForce , indiceForce2 , vitesse_F1 , vitesse_F2)

		return (vitesse , win2boatAngle)





# ---------------------------------------------------- # # ============================= ============================= =============================
#         ██████╗██╗      █████╗ ███████╗███████╗      # #
#        ██╔════╝██║     ██╔══██╗██╔════╝██╔════╝      # #	Class POLAR 
#        ██║     ██║     ███████║███████╗███████╗      # #		contient les trois tableau contenant toutes les données de polaire
#        ██║     ██║     ██╔══██║╚════██║╚════██║      # #
#        ╚██████╗███████╗██║  ██║███████║███████║      # #
#         ╚═════╝╚══════╝╚═╝  ╚═╝╚══════╝╚══════╝      # #
# ---------------------------------------------------- # # ============================= ============================= =============================
class Polar:
	def __init__(self):
		#rappel : dictionnaire : 
		#		Force
		#			angle speed
		#			force speed
		#			....
		self.dictionary = {}
		self.nbPolar = 0
		self.bestSpeed = 0.0

	# ----------------------
	#	Lecture polaire
	# ----------------------
	def readPolar(self, filename):
		indice = 0
		temp_dictio = {}

		with open(filename, 'r') as file:
			for L in file:
				data = L.strip().split()
				if len(data) == 3:
					if int(data[0]) == indice :
						temp_dictio[int(data[1])] = float(data[2])
						if float(data[2]) > self.bestSpeed:
							self.bestSpeed = float(data[2])
						self.nbPolar += 1
					else :
						self.dictionary[indice] = temp_dictio
						temp_dictio = {}
						indice = int(data[0])
						temp_dictio[int(data[1])] = float(data[2])
						if float(data[2]) > self.bestSpeed:
							self.bestSpeed = float(data[2])
						self.nbPolar += 1
		self.dictionary[indice] = temp_dictio
		print("Param : Best speed for optimistic cost : " , self.bestSpeed)
	# ----------------------
	#	Lecture polaire
	# ----------------------
	def __str__(self):
		str_out = ""
		for i in range(len(self.PolarForce)):
			str_out += f"{self.PolarForce[i]} {self.PolarAngle[i]} {self.PolarSpeed[i]}\n"
		return str_out

	# ----------------------
	#	Lecture polaire
	# ----------------------
	def printNbPolar(self):
		print("polar couples read : " + str(self.nbPolar))

	# ----------------------
	#	str method
	# ----------------------
	def __str__(self):
		for cle_externe, dico_interne in self.dictionary.items():
			print("\n",cle_externe,":")
			for cle_interne, valeur in dico_interne.items():
				print("\t", cle_interne," : ",valeur)





def inverse_lignes(matrice_2d):
	return matrice_2d[::-1]

def inverse_colonnes(matrice_2d):
    return [row[::-1] for row in matrice_2d]

# ---------------------------------------------------- # # ============================= ============================= =============================
#         ██████╗██╗      █████╗ ███████╗███████╗      # #
#        ██╔════╝██║     ██╔══██╗██╔════╝██╔════╝      # #	Class WEATHER 
#        ██║     ██║     ███████║███████╗███████╗      # #		contient l'ensemble des données de vents tiré du fichier GRIB
#        ██║     ██║     ██╔══██║╚════██║╚════██║      # #		ainsi que les données de taille de la grille , et de temps 
#        ╚██████╗███████╗██║  ██║███████║███████║      # #
#         ╚═════╝╚══════╝╚═╝  ╚═╝╚══════╝╚══════╝      # #
# ---------------------------------------------------- # # ============================= ============================= =============================
class Weather:
	def __init__(self):
		self.WeatherNbPeriods = 0
		self.WeatherStartTime = 0
		self.WeatherTimePeriod = 0.0

		self.WeatherNbY = 0
		self.WeatherNbX = 0
		self.WeatherFirstLat = 0.0
		self.WeatherFirstLon = 0.0
		self.WeatherIncrement_xLat = 0.0
		self.WeatherIncrement_yLon = 0.0

		self.WeatherLastLon = 0.0
		self.WeatherLastLat = 0.0

		self.WindU = []
		self.WindV = []

	def GRIBDECALAGETEMPS(self,GRIBDECALAGETEMPS):
		self.GRIBDECALAGETEMPS = GRIBDECALAGETEMPS

	# -----------------------------------------
	#
	#		Fonction pour lire les données
	#		d'un fichier isoc
	#
	# -----------------------------------------
	def readWeather(self, Weather_Grib_filepath):
		# Extract the folder from the file path
		Weather_Grib_folder = os.path.dirname(Weather_Grib_filepath)
		if not Weather_Grib_folder:
			Weather_Grib_folder = "."
		
		print("NB Fichiers d'ensemble : " , len(os.listdir(Weather_Grib_folder)))

		self.nb_fichierensemble = len(os.listdir(Weather_Grib_folder))

		grib_file_name = Weather_Grib_filepath  # Use the full filepath directly
		for nom_fichier in os.listdir(Weather_Grib_folder):
			chemin_complet = os.path.join(Weather_Grib_folder, nom_fichier)
			if "reference_" in nom_fichier:
				grib_file_name = chemin_complet

		grib_file = None
		try:
			grib_file = xr.load_dataset(grib_file_name, engine="cfgrib", backend_kwargs={"indexpath": ""})
		except Exception as e:
			print(f"Initial grib loading failed , try with filter_by_keys ...")
			try:
				grib_file = xr.load_dataset(grib_file_name, engine="cfgrib", backend_kwargs={"indexpath": ""}, filter_by_keys={'numberOfPoints': 92444})
				print("Successfully loaded with filter_by_keys.")
			except Exception as e:
				print(f"Loading with filter_by_keys also failed with error: {e}")
				print(f"Using fallback: initializing with synthetic weather data...")
				grib_file = None

		#gestion des dates
		if grib_file is not None:
			data_time = grib_file.valid_time.values
			date_temp = str(data_time[0])
			self.datestartgrib = datetime.strptime(date_temp, "%Y-%m-%dT%H:%M:%S.000000000")
			self.WeatherNbPeriods = len(data_time)
			self.WeatherStartTime = int(str(date_temp[11:13]))
			self.WeatherTimePeriod = abs( int( str(data_time[0])[11:13] ) - int( str(data_time[1])[11:13] ) )
		else:
			# Fallback values
			self.datestartgrib = datetime.now()
			self.WeatherNbPeriods = 10
			self.WeatherStartTime = 0
			self.WeatherTimePeriod = 6

		#gestion des coordonnées
		if grib_file is not None:
			num_coords_y = grib_file.sizes['longitude']
			num_coords_x = grib_file.sizes['latitude']

			y_coords = grib_file.longitude.values
			x_coords = grib_file.latitude.values

			self.WeatherNbX = len(x_coords)
			self.WeatherNbY = len(y_coords)

			self.WeatherIncrement_xLat = abs( float(x_coords[0]) - float(x_coords[1]) )
			self.WeatherIncrement_yLon = abs( float(y_coords[1]) - float(y_coords[2]) )

			self.WeatherFirstLat = x_coords[0]
			self.WeatherFirstLon = y_coords[0]

			self.WeatherLastLat = x_coords[-1]
			self.WeatherLastLon = y_coords[-1]
		else:
			# Fallback grid (simplified world grid)
			self.WeatherNbX = 181
			self.WeatherNbY = 181
			self.WeatherIncrement_xLat = 1.0
			self.WeatherIncrement_yLon = 1.0
			self.WeatherFirstLat = -90.0
			self.WeatherFirstLon = -180.0
			self.WeatherLastLat = 90.0
			self.WeatherLastLon = 180.0

		self.WindU = np.zeros((self.WeatherNbPeriods, self.WeatherNbY, self.WeatherNbX))
		self.WindV = np.zeros((self.WeatherNbPeriods, self.WeatherNbY, self.WeatherNbX))

		if grib_file is not None:
			if hasattr(grib_file, "u") and hasattr(grib_file, "v"):
				self.WindU = grib_file.u.values.astype(float)
				self.WindV = grib_file.v.values.astype(float)

			if hasattr(grib_file, "u10") and hasattr(grib_file, "v10"):
				self.WindU = grib_file.u10.values.astype(float)
				self.WindV = grib_file.v10.values.astype(float)

			if self.WeatherFirstLat > self.WeatherLastLat:
				self.WindU = [inverse_lignes(matrice_2d) for matrice_2d in self.WindU]
				self.WindV = [inverse_lignes(matrice_2d) for matrice_2d in self.WindV]
				a = self.WeatherFirstLat
				self.WeatherFirstLat = self.WeatherLastLat
				self.WeatherLastLat = a
				print("debug , inversion de la matrice de données météo , le GRIB était inversé sur les latitudes")

			if self.WeatherFirstLon > self.WeatherLastLon:
				self.WindU = [inverse_colonnes(matrice_2d) for matrice_2d in self.WindU]
				self.WindV = [inverse_colonnes(matrice_2d) for matrice_2d in self.WindV]
				a = self.WeatherFirstLon
				self.WeatherFirstLon = self.WeatherLastLon
				self.WeatherLastLon = a
			print("debug , inversion de la matrice de données météo , le GRIB était inversé sur les longitudes")




		self.ensemble_Set = []
		j = 0
		for nom_fichier in os.listdir(Weather_Grib_folder):
			chemin_complet = os.path.join(Weather_Grib_folder, nom_fichier)
			if "reference_" not in nom_fichier:
				print("Lecture du fichier : " , nom_fichier)
				temp_U = np.zeros((self.WeatherNbPeriods, self.WeatherNbY, self.WeatherNbX))
				temp_V = np.zeros((self.WeatherNbPeriods, self.WeatherNbY, self.WeatherNbX))

				grib_file = None
				try:
					grib_file = xr.load_dataset(chemin_complet, engine="cfgrib", backend_kwargs={"indexpath": ""})
				except Exception as e:
					print(f"Initial grib loading failed , try with filter_by_keys ...")
					try:
						grib_file = xr.load_dataset(chemin_complet, engine="cfgrib", backend_kwargs={"indexpath": ""}, filter_by_keys={'numberOfPoints': 92444})
						print("Successfully loaded with filter_by_keys.")
					except Exception as e:
						print(f"Loading with filter_by_keys also failed with error: {e}")
						print(f"Skipping ensemble file {nom_fichier}, using zero wind data")
						grib_file = None
			
				if grib_file is not None:
					if hasattr(grib_file, "u") and hasattr(grib_file, "v"):
						temp_U = grib_file.u.values.astype(float)
						temp_V = grib_file.v.values.astype(float)

					if hasattr(grib_file, "u10") and hasattr(grib_file, "v10"):
						temp_U = grib_file.u10.values.astype(float)
						temp_V = grib_file.v10.values.astype(float)

					if self.WeatherFirstLat > self.WeatherLastLat:
						temp_U = [inverse_lignes(matrice_2d) for matrice_2d in self.WindU]
						temp_V = [inverse_lignes(matrice_2d) for matrice_2d in self.WindV]
						print("debug , inversion de la matrice de données météo , le GRIB était inversé sur les latitudes")

					if self.WeatherFirstLon > self.WeatherLastLon:
						temp_U = [inverse_colonnes(matrice_2d) for matrice_2d in self.WindU]
						temp_V = [inverse_colonnes(matrice_2d) for matrice_2d in self.WindV]
						print("debug , inversion de la matrice de données météo , le GRIB était inversé sur les longitudes")
				tempData = []
				tempData.append(temp_U)
				tempData.append(temp_V)

				self.ensemble_Set.append(tempData)
				j+=1














	def printParams(self):
		print("WeatherTimePeriod : " , self.WeatherTimePeriod)
		print("WeatherStartTime : " , self.WeatherStartTime)
		print("WeatherNbPeriods : " , self.WeatherNbPeriods)
		print()
		print("WeatherNbX : " , self.WeatherNbX)
		print("WeatherNbY : " , self.WeatherNbY)
		print()
		print("WeatherIncrement_xLat : " , self.WeatherIncrement_xLat)
		print("WeatherIncrement_yLon : " , self.WeatherIncrement_yLon)
		print()
		print("WeatherFirstLat : " , self.WeatherFirstLat)
		print("WeatherFirstLon : " , self.WeatherFirstLon)
		print()
		print("WeatherLastLat : " , self.WeatherLastLat)
		print("WeatherLastLon : " , self.WeatherLastLon)

	# -----------------------------------------
	#
	#		Fonction pour retourner les 
	#		données de vents à des coordonnées
	#		x et y à un temps t
	#
	# -----------------------------------------
	def getweather(self,p):
		if p.Py_lon < self.WeatherFirstLon:
			#print("Py_lon < WeatherFirstLon")
			return [0,0]
		if p.Px_lat < self.WeatherFirstLat:
			#print("Px_lat < WeatherFirstLat")
			return [0,0]
		if p.Py_lon >= self.WeatherLastLon:
			#print("Py_lon > WeatherLastLon")
			return [0,0]
		if p.Px_lat>= self.WeatherLastLat:
			#print("Px_lat > WeatherLastLat")
			return [0,0]

		#récupération des coordonnées dans le tableau
		yLon = int((p.Py_lon- self.WeatherFirstLon) / self.WeatherIncrement_yLon)
		xLat = int((p.Px_lat- self.WeatherFirstLat) / self.WeatherIncrement_xLat)

		yLon2 = int(yLon + 1)
		xLat2 = xLat + 1

		if yLon == self.WeatherNbX - 1:
			yLon2 = yLon
		if xLat == self.WeatherNbY - 1:
			xLat2 = xLat

		if p.t+self.GRIBDECALAGETEMPS >= self.WeatherTimePeriod * self.WeatherNbPeriods:
			timeperiod = self.WeatherNbPeriods - 1
			timeperiod2 = self.WeatherNbPeriods - 1
		else:
			timeperiod = int((p.t+self.GRIBDECALAGETEMPS) / self.WeatherTimePeriod)
			timeperiod2 = timeperiod + 1

			if timeperiod2 == self.WeatherNbPeriods:
				timeperiod2 = timeperiod
		
		# Clip time period indices to valid range
		timeperiod = max(0, min(timeperiod, self.WeatherNbPeriods - 1))
		timeperiod2 = max(0, min(timeperiod2, self.WeatherNbPeriods - 1))

		#print("DEBUG : xLat " , xLat , " yLon " , yLon , " xLat2 " , xLat2 , " yLon2 " , yLon2 , " timeperiod " , timeperiod , " timeperiod2 " , timeperiod2)


		#timeperiod1
		#interpolation linéaire : TrueD , minD , maxD , minVal , maxVal
		
		# Clip indices to valid grid boundaries to prevent out-of-bounds access
		yLon_safe = max(0, min(yLon, self.WeatherNbX - 1))
		xLat_safe = max(0, min(xLat, self.WeatherNbY - 1))
		yLon2_safe = max(0, min(yLon2, self.WeatherNbX - 1))
		xLat2_safe = max(0, min(xLat2, self.WeatherNbY - 1))
		
		T1_U1 = interpolation_lineaire( (p.Py_lon- self.WeatherFirstLon) / self.WeatherIncrement_yLon , yLon , yLon2 , self.WindU[timeperiod][xLat_safe][yLon_safe] , self.WindU[timeperiod][xLat_safe][yLon2_safe])
		T1_U2 = interpolation_lineaire( (p.Py_lon- self.WeatherFirstLon) / self.WeatherIncrement_yLon , yLon , yLon2 , self.WindU[timeperiod][xLat2_safe][yLon_safe] , self.WindU[timeperiod][xLat2_safe][yLon2_safe])
		T1_U =  interpolation_lineaire( (p.Px_lat- self.WeatherFirstLat) / self.WeatherIncrement_xLat , xLat , xLat2 , T1_U1 , T1_U2)

		T1_V1 = interpolation_lineaire( (p.Px_lat- self.WeatherFirstLat) / self.WeatherIncrement_xLat , xLat , xLat2 , self.WindV[timeperiod][xLat_safe][yLon_safe] , self.WindV[timeperiod][xLat2_safe][yLon_safe])
		T1_V2 = interpolation_lineaire( (p.Px_lat- self.WeatherFirstLat) / self.WeatherIncrement_xLat , xLat , xLat2 , self.WindV[timeperiod][xLat_safe][yLon2_safe] , self.WindV[timeperiod][xLat2_safe][yLon2_safe])
		T1_V =  interpolation_lineaire( (p.Py_lon- self.WeatherFirstLon) / self.WeatherIncrement_yLon , yLon , yLon2 , T1_V1 , T1_V2)

		#timeperiod2
		T2_U1 = interpolation_lineaire( (p.Py_lon- self.WeatherFirstLon) / self.WeatherIncrement_yLon , yLon , yLon2 , self.WindU[timeperiod2][xLat_safe][yLon_safe] , self.WindU[timeperiod2][xLat_safe][yLon2_safe])
		T2_U2 = interpolation_lineaire( (p.Py_lon- self.WeatherFirstLon) / self.WeatherIncrement_yLon , yLon , yLon2 , self.WindU[timeperiod2][xLat2_safe][yLon_safe] , self.WindU[timeperiod2][xLat2_safe][yLon2_safe])
		T2_U =  interpolation_lineaire( (p.Px_lat- self.WeatherFirstLat) / self.WeatherIncrement_xLat , xLat , xLat2 , T2_U1 , T2_U2)

		T2_V1 = interpolation_lineaire( (p.Px_lat- self.WeatherFirstLat) / self.WeatherIncrement_xLat , xLat , xLat2 , self.WindV[timeperiod2][xLat_safe][yLon_safe] , self.WindV[timeperiod2][xLat2_safe][yLon_safe])
		T2_V2 = interpolation_lineaire( (p.Px_lat- self.WeatherFirstLat) / self.WeatherIncrement_xLat , xLat , xLat2 , self.WindV[timeperiod2][xLat_safe][yLon2_safe] , self.WindV[timeperiod2][xLat2_safe][yLon2_safe])
		T2_V =  interpolation_lineaire( (p.Py_lon- self.WeatherFirstLon) / self.WeatherIncrement_yLon , yLon , yLon2 , T2_V1 , T2_V2)

		windU = interpolation_lineaire( p.t , timeperiod * self.WeatherTimePeriod , timeperiod2 * self.WeatherTimePeriod , T1_U1 , T1_U2)
		windV = interpolation_lineaire( p.t , timeperiod * self.WeatherTimePeriod , timeperiod2 * self.WeatherTimePeriod , T1_V1 , T1_V2)

		#windDir in degrees, windForce in knots
		windDir = 270 - math.atan2(windV, windU) * 180 / math.pi
		if windDir >= 360:
			windDir -= 360
		windForce = math.sqrt(windU * windU + windV * windV) * 3600 / 1852.0

		return(windDir,windForce)


















	# -----------------------------------------
	#
	#		Fonction pour retourner les 
	#		données de vents à des coordonnées
	#		x et y à un temps t
	#
	# -----------------------------------------
	def getweatherEnsemble(self,p,idFichierEnsemble):
		if p.Py_lon < self.WeatherFirstLon:
			#print("Py_lon < WeatherFirstLon")
			return [0,0]
		if p.Px_lat < self.WeatherFirstLat:
			#print("Px_lat < WeatherFirstLat")
			return [0,0]
		if p.Py_lon >= self.WeatherLastLon:
			#print("Py_lon > WeatherLastLon")
			return [0,0]
		if p.Px_lat>= self.WeatherLastLat:
			#print("Px_lat > WeatherLastLat")
			return [0,0]

		#récupération des coordonnées dans le tableau
		yLon = int((p.Py_lon- self.WeatherFirstLon) / self.WeatherIncrement_yLon)
		xLat = int((p.Px_lat- self.WeatherFirstLat) / self.WeatherIncrement_xLat)

		yLon2 = int(yLon + 1)
		xLat2 = xLat + 1

		if yLon == self.WeatherNbX - 1:
			yLon2 = yLon
		if xLat == self.WeatherNbY - 1:
			xLat2 = xLat

		if p.t+self.GRIBDECALAGETEMPS >= self.WeatherTimePeriod * self.WeatherNbPeriods:
			timeperiod = self.WeatherNbPeriods - 1
			timeperiod2 = self.WeatherNbPeriods - 1
		else:
			timeperiod = int((p.t+self.GRIBDECALAGETEMPS) / self.WeatherTimePeriod)
			timeperiod2 = timeperiod + 1

			if timeperiod2 == self.WeatherNbPeriods:
				timeperiod2 = timeperiod
		
		# Clip indices to valid ranges
		timeperiod = max(0, min(timeperiod, self.WeatherNbPeriods - 1))
		timeperiod2 = max(0, min(timeperiod2, self.WeatherNbPeriods - 1))
		yLon_safe = max(0, min(yLon, self.WeatherNbX - 1))
		xLat_safe = max(0, min(xLat, self.WeatherNbY - 1))
		yLon2_safe = max(0, min(yLon2, self.WeatherNbX - 1))
		xLat2_safe = max(0, min(xLat2, self.WeatherNbY - 1))

		#print("DEBUG : xLat " , xLat , " yLon " , yLon , " xLat2 " , xLat2 , " yLon2 " , yLon2 , " timeperiod " , timeperiod , " timeperiod2 " , timeperiod2)


		#timeperiod1
		#interpolation linéaire : TrueD , minD , maxD , minVal , maxVal
		T1_U1 = interpolation_lineaire( (p.Py_lon- self.WeatherFirstLon) / self.WeatherIncrement_yLon , yLon , yLon2 , self.ensemble_Set[idFichierEnsemble][0][timeperiod][xLat_safe][yLon_safe] , self.ensemble_Set[idFichierEnsemble][0][timeperiod][xLat_safe][yLon2_safe])
		T1_U2 = interpolation_lineaire( (p.Py_lon- self.WeatherFirstLon) / self.WeatherIncrement_yLon , yLon , yLon2 , self.ensemble_Set[idFichierEnsemble][0][timeperiod][xLat2_safe][yLon_safe] , self.ensemble_Set[idFichierEnsemble][0][timeperiod][xLat2_safe][yLon2_safe])
		T1_U =  interpolation_lineaire( (p.Px_lat- self.WeatherFirstLat) / self.WeatherIncrement_xLat , xLat , xLat2 , T1_U1 , T1_U2)

		T1_V1 = interpolation_lineaire( (p.Px_lat- self.WeatherFirstLat) / self.WeatherIncrement_xLat , xLat , xLat2 , self.ensemble_Set[idFichierEnsemble][1][timeperiod][xLat_safe][yLon_safe] , self.ensemble_Set[idFichierEnsemble][1][timeperiod][xLat2_safe][yLon_safe])
		T1_V2 = interpolation_lineaire( (p.Px_lat- self.WeatherFirstLat) / self.WeatherIncrement_xLat , xLat , xLat2 , self.ensemble_Set[idFichierEnsemble][1][timeperiod][xLat_safe][yLon2_safe] , self.ensemble_Set[idFichierEnsemble][1][timeperiod][xLat2_safe][yLon2_safe])
		T1_V =  interpolation_lineaire( (p.Py_lon- self.WeatherFirstLon) / self.WeatherIncrement_yLon , yLon , yLon2 , T1_V1 , T1_V2)

		#timeperiod2
		T2_U1 = interpolation_lineaire( (p.Py_lon- self.WeatherFirstLon) / self.WeatherIncrement_yLon , yLon , yLon2 , self.ensemble_Set[idFichierEnsemble][0][timeperiod2][xLat_safe][yLon_safe] , self.ensemble_Set[idFichierEnsemble][0][timeperiod2][xLat_safe][yLon2_safe])
		T2_U2 = interpolation_lineaire( (p.Py_lon- self.WeatherFirstLon) / self.WeatherIncrement_yLon , yLon , yLon2 , self.ensemble_Set[idFichierEnsemble][0][timeperiod2][xLat2_safe][yLon_safe] , self.ensemble_Set[idFichierEnsemble][0][timeperiod2][xLat2_safe][yLon2_safe])
		T2_U =  interpolation_lineaire( (p.Px_lat- self.WeatherFirstLat) / self.WeatherIncrement_xLat , xLat , xLat2 , T2_U1 , T2_U2)

		T2_V1 = interpolation_lineaire( (p.Px_lat- self.WeatherFirstLat) / self.WeatherIncrement_xLat , xLat , xLat2 , self.ensemble_Set[idFichierEnsemble][1][timeperiod2][xLat_safe][yLon_safe] , self.ensemble_Set[idFichierEnsemble][1][timeperiod2][xLat2_safe][yLon_safe])
		T2_V2 = interpolation_lineaire( (p.Px_lat- self.WeatherFirstLat) / self.WeatherIncrement_xLat , xLat , xLat2 , self.ensemble_Set[idFichierEnsemble][1][timeperiod2][xLat_safe][yLon2_safe] , self.ensemble_Set[idFichierEnsemble][1][timeperiod2][xLat2_safe][yLon2_safe])
		T2_V =  interpolation_lineaire( (p.Py_lon- self.WeatherFirstLon) / self.WeatherIncrement_yLon , yLon , yLon2 , T2_V1 , T2_V2)

		windU = interpolation_lineaire( p.t , timeperiod * self.WeatherTimePeriod , timeperiod2 * self.WeatherTimePeriod , T1_U1 , T1_U2)
		windV = interpolation_lineaire( p.t , timeperiod * self.WeatherTimePeriod , timeperiod2 * self.WeatherTimePeriod , T1_V1 , T1_V2)

		#windDir in degrees, windForce in knots
		windDir = 270 - math.atan2(windV, windU) * 180 / math.pi
		if windDir >= 360:
			windDir -= 360
		windForce = math.sqrt(windU * windU + windV * windV) * 3600 / 1852.0

		return(windDir,windForce)
























	# -----------------------------------------
	#
	#		Fonction pour afficher les données
	#		météo dans un canvas
	#
	# -----------------------------------------
	def print(self):
		ax = plt.axes(projection=ccrs.PlateCarree())
		ax.coastlines()
































# ---------------------------------------------------- # # ============================= ============================= =============================
#         ██████╗██╗      █████╗ ███████╗███████╗      # #
#        ██╔════╝██║     ██╔══██╗██╔════╝██╔════╝      # #	Class ISO 
#        ██║     ██║     ███████║███████╗███████╗      # #		contient l'ensemble des points formant une isochrone , chaque point est composé
#        ██║     ██║     ██╔══██║╚════██║╚════██║      # #		de données x , y et de temps 
#        ╚██████╗███████╗██║  ██║███████║███████║      # #
#         ╚═════╝╚══════╝╚═╝  ╚═╝╚══════╝╚══════╝      # #
# ---------------------------------------------------- # # ============================= ============================= =============================
class iso:
	def __init__(self):
		self.listePoints = []

	# ----------------------
	#	suppression de 
	#	l'ensemble des points
	#	en "retard"
	# ----------------------
	def elagage(self,model):

		#print("Avant Elagage : " , len(self.listePoints))
		# Transformation
		epsilonFUNC = ((10 / 3970) * len(self.listePoints) + (-3 / 39.7) )* 2
		#print("\tEpsilon de : " , epsilonFUNC)
		for point1 in self.listePoints:
			if point1.etat == False:
				continue
			for point2 in self.listePoints:
				if point2.etat == False:
					continue
				if point1 is not point2:
					if distanceToPoint(point1, point2) < epsilonFUNC:
						point2.etat = False
					elif isInTheWake(point1, point2, model):
						point2.etat = False

		listeOK = []
		for p in self.listePoints:
			if p.etat == True:
				listeOK.append(p)

		self.listePoints = listeOK
		
		#print("Après Elagage : " , len(self.listePoints))
		

	# ----------------------
	#	ajout d'un point dans
	#	l'isochrone
	# ----------------------
	def addPoint(self,point):
		if not globe.is_land(point.Px_lat, point.Py_lon):
			self.listePoints.append(point)

	# ----------------------
	#	ajout d'un ensemble
	#	de points
	# ----------------------
	def addMultiplePoint(self,groupPoint):
		for F in groupPoint:
			self.addPoint(F)

	# ----------------------
	#	calcul complet de 
	#	l'isochrone suivante
	# 	depuis les points de
	#	l'isochrone actuel
	# ----------------------
	def computeNextIso(self,model,plt):
		iso_new = iso()

		if len(self.listePoints) == 1:
			nbdSect = int(math.ceil(model.conesize / model.pangle))
			nbdSect = (nbdSect / 2 + 1) * 2
		else:
			dSect = 2 * math.asin(model.resolution / (2 * math.sqrt(model.resolution * model.resolution / 4.0 + model.maxD * model.maxD))) * 180.0 / math.pi
			nbdSect = int(math.ceil(model.conesize / dSect))
			nbdSect = (nbdSect / 2 + 1) * 2;
			if nbdSect > model.maxpoints:
				nbdSect = model.maxpoints
				if model.maxpoints % 2 == 1:
					nbdSect -= 1

		dSect = (model.conesize + 2.0) / nbdSect;

		for p in self.listePoints:
			sortie = self.isoFromPoint(p,model,nbdSect,dSect,iso_new,plt)
			if isinstance(sortie,Point):
				return sortie
		iso_new.elagage(model)
		for point in iso_new.listePoints:
			point.calcAll(model)
		return iso_new


	# -----------------------
	#	Affichage complet de 
	#	tout les points contenu
	#	dans l'isochrone
	# -----------------------
	def printIso(self):
		for P in self.listePoints:
			print("time :: ",P.t," lat:",P.Px_lat,"  \tlon:",P.Py_lon, " \t PREV : x:",P.prev.Px_lat," y:",P.prev.Py_lon)

	# ----------------------
	#	définition de tout
	#	les points accessible
	#	en T temps par un Point
	#	P
	# ----------------------
	def isoFromPoint(self,p,model,nbdSect,dSect,iso_new,plt):
		if checkFinish(model, p):
			return p

		#parcours de l'ensemble des angles situé entre 
		# Direction du point vers le point final - 1/2 * conesize
		# Direction du point vers le point final + 1/2 * conesize
		alreadyAdded = False
		for angle in np.arange(p.dirToEnd-model.conesize/2,p.dirToEnd+model.conesize/2,model.pangle):
			speed , win2point = model.getBoatSpeed(p, angle)

			#si la vitesse est trop faible on ajoute le point depuis lequel on produisait la nouvelle iso , à la nouvelle iso
			if speed < 0.1:
				if alreadyAdded != False:
					alreadyAdded = True
					newPoint = p
					newPoint.t = p.t + model.ptime
					newPoint.prev = p
					#newPoint.calcAll(model)
					iso_new.addPoint(newPoint)
				continue

			newPoint = Point()
			newPoint.Px_lat , newPoint.Py_lon = arrivalPoint(p, angle, (speed*model.ptime))

			if newPoint.Px_lat > model.weather.WeatherLastLat or newPoint.Px_lat < model.weather.WeatherFirstLat or newPoint.Py_lon > model.weather.WeatherLastLon or newPoint.Py_lon < model.weather.WeatherFirstLon:
				continue

			newPoint.t = p.t + model.ptime
			newPoint.prev = p
			#newPoint.calcAll(model)
			newPoint.awa = win2point
			iso_new.addPoint(newPoint)



			#plt.scatter(newPoint.Py_lon , newPoint.Px_lat , s=5)
			#plt.pause(0.05)

# ---------------------------------------------------- # # ============================= ============================= =============================
#         ██████╗██╗      █████╗ ███████╗███████╗      # #
#        ██╔════╝██║     ██╔══██╗██╔════╝██╔════╝      # #	Class POINT 
#        ██║     ██║     ███████║███████╗███████╗      # #		
#        ██║     ██║     ██╔══██║╚════██║╚════██║      # #		
#        ╚██████╗███████╗██║  ██║███████║███████║      # #
#         ╚═════╝╚══════╝╚═╝  ╚═╝╚══════╝╚══════╝      # #
# ---------------------------------------------------- # # ============================= ============================= =============================
class Point:
	#init vide
	def __init__(self):
		#coordonnées du point
		self.Px_lat = 0.0
		self.Py_lon = 0.0

		#heure à laquelle le navire est à ce point
		self.t = 0.0
		self.stress = 0.0
		
		#direction par rapport au point final et initial
		self.dirToStart = 0.0
		self.dirToEnd   = 0.0

		#distance par rapport au point final et initial
		self.distToStart = 0.0
		self.distToEnd   = 0.0

		#temps nécessaire pour atteindre le point final
		self.time2dest = 999999999999.9

		#point précédent
		self.prev = None

		self.awa = 0.0

		self.etat = True

	#fonction pour comparer deux points
	#on utilise la fonction pour trier des points
	#le tri se fait à partir de X_lat , si les deux points ont le même X_lat on compare par rapport à Y_lon
	def __lt__(self, other):
		if self.Py_lon == other.Py_lon:
			return self.Px_lat < other.Px_lat
		else:
			return self.Py_lon < other.Py_lon

	#fonction pour afficher un point (on retourne seulement quelques données)
	def __str__(self):
		return str("lat: " + str(self.Px_lat) + " lon: " + str(self.Py_lon)+ " t: " + str(self.t) ) # + " awa: " + str(self.awa)

	def __eq__(self, other):
		if round(self.Py_lon,5) == round(other.Py_lon,5):
			return round(self.Px_lat,5) == round(other.Px_lat,5)
		else:
			return False

	#fonction de calcul des paramètres d'un point 
	#on y calcule l'ensemble des paramètres de distance , temps et direction du point par rapport aux points de départ et d'arrivé
	def calcAll(self,model):
		self.dirToStart = dirToPoint(model.start_point , self)
		self.dirToEnd   = dirToPoint(self , model.end_point)

		#self.distToStart = distanceToPoint(model.start_point , self)
		#self.distToEnd = distanceToPoint(self , model.start_point)

		self.time2dest = computeTime2dest(model, self)















# ------------------------------------------------------------------
#	ISOCHRONE (utilisé pour NSGA-II-NAMOA*-TD-Prev)
# ------------------------------------------------------------------
def IsochroneAlgorithm(initPoint,endPoint,model):
	tempEND = model.end_point
	model.end_point = endPoint
	isoliste = []
	isoInit = iso()
	isoInit.listePoints.append(initPoint)
	isoliste.append(isoInit)

	for i in range(1,50):
		sortie = isoliste[i-1].computeNextIso(model,None)
		#print(sortie)
		if isinstance(sortie,Point):
			pointFinal = sortie
			break
		#print("\tnew iso " , i , " size : " , len(sortie.listePoints) , " at " , sortie.listePoints[0].t)
		#print("\t\t" , sortie.listePoints[-1])
		#print("\t\t" , sortie.listePoints[-1].time2dest)
		isoliste.append(sortie)

	#liste des points de l'isochrone
	isochroneOut = []

	#print("FIN : on est à un temps de :::: ",sortie.t)
	#print("Trouvé point final !")
	if(type(sortie)==Point):
		while sortie.prev is not None:
			isochroneOut.append(sortie)
			sortie = sortie.prev
		#inversion de la liste pour aller de la fin au début (on retrouve la route en partant du point final)
		isochroneOut = isochroneOut[::-1]
		model.end_point = tempEND
		return isochroneOut
	else:
		return None


# ----------------------
#	calcul d'elagage
# ----------------------
def isInTheWake(p1,p2,model):
	"""
	# Convertir les points en tableaux numpy
	A = np.array([p1.Py_lon, p1.Px_lat])
	B = np.array([model.end_point.Py_lon, model.end_point.Px_lat])
	C = np.array([p2.Py_lon, p2.Px_lat])

	# Calculer le vecteur AB inversé et le vecteur AC
	AB = A - B  # Inverser le vecteur AB pour orienter le cône à l'opposé de B
	AC = C - A

	# Calcul des normes
	norm_AB = np.linalg.norm(AB)
	norm_AC = np.linalg.norm(AC)

	# Vérifier si les normes sont non nulles pour éviter la division par zéro
	if norm_AB == 0 or norm_AC == 0:
		return False

	# Calculer le produit scalaire
	dot_product = np.dot(AB, AC)

	# Calculer l'angle entre AB et AC
	cos_angle = dot_product / (norm_AB * norm_AC)
	cos_angle = np.clip(cos_angle, -1.0, 1.0)  # Corriger les erreurs numériques
	angle_rad = np.arccos(cos_angle)
	angle_deg = np.degrees(angle_rad)

	# Vérifier si l'angle est inférieur ou égal à la moitié de la taille du cône
	if angle_deg <= model.wakesize / 2:
		return True
	else:
		return False



	
	"""
	if not p1 == p2:
		if angle3(p2, p1, model.end_point) < (180.0 - (model.wakesize / 2.0)):
			return False

	return True
	



def angle_entre_points(A, B, C):
	vector_AB = np.array(B) - np.array(A)
	vector_AC = np.array(C) - np.array(A)

	dot_product = np.dot(vector_AB, vector_AC)
	magnitude_AB = np.linalg.norm(vector_AB)
	magnitude_AC = np.linalg.norm(vector_AC)

	cos_angle = dot_product / (magnitude_AB * magnitude_AC)
	angle_radian = np.arccos(cos_angle)
	angle_degre = np.degrees(angle_radian)

	return angle_degre

# ----------------------
#	calcul d'angle pour
#	élagage
# ----------------------
def angle3(a, b, c):
	ba = math.sqrt((b.Py_lon - a.Py_lon) * (b.Py_lon - a.Py_lon) + (b.Px_lat - a.Px_lat) * (b.Px_lat - a.Px_lat))
	bc = math.sqrt((c.Py_lon - b.Py_lon) * (c.Py_lon - b.Py_lon) + (c.Px_lat - b.Px_lat) * (c.Px_lat - b.Px_lat))
	ac = math.sqrt((c.Py_lon - a.Py_lon) * (c.Py_lon - a.Py_lon) + (c.Px_lat - a.Px_lat) * (c.Px_lat - a.Px_lat))
	if (ba * ba + bc * bc - ac * ac) / (2.0 * ba * bc) > 1.0:
		return math.acos(1.0) * 180.0 / math.pi
	return math.acos( (ba * ba + bc * bc - ac * ac) / (2.0 * ba * bc) ) * 180.0 / math.pi




# ----------------------
#	LINEAR
# ----------------------
def interpolation_lineaire(angle_cherche , angle_sup , angle_inf , val_sup , val_inf):
	#print("angle_cherche : " , angle_cherche , " angle_sup : " ,  angle_sup , " angle_inf : " , angle_inf , " val_sup : " , val_sup , " val_inf : " , val_inf)
	if angle_sup == angle_inf:
		return val_sup
	return ( ( angle_cherche - angle_inf ) * (val_sup - val_inf ) / (angle_sup - angle_inf ) ) + val_inf




# ----------------------
#	calcul de radian en 
#	degree
# ----------------------
def degToRad(deg):
	return (deg * math.pi) / 180.0


# ----------------------
#	calcul de degree en 
#	radian
# ----------------------
def radToDeg(rad):
	return (rad * 180.0) / math.pi




# ----------------------
#	calcul de distance
#	entre deux points
# ----------------------
def distanceToPoint(p1, p2):

	if p1 == p2:
		return 0.0

	#print("Debug : " , p1.Px_lat , "   " , p1.Py_lon , "  --  " , p2.Px_lat , "   " , p2.Py_lon)

	lat_init = degToRad(p1.Px_lat)
	lon_init = degToRad(p1.Py_lon)
	lat_end = degToRad(p2.Px_lat)
	lon_end = degToRad(p2.Py_lon)

	#print("\n\n\n\ndebug math : p1.Px_lat : " , p1.Px_lat , "  p1.Py_lon : " , p1.Py_lon , "         p2.Px_lat : ", p2.Px_lat , "  p2.Py_lon : " , p2.Py_lon)
	#print("debug math : lat_init : " , lat_init , "  lon_init : " , lon_init , "         lat_end : ", lat_end , "  lon_end : " , lon_end)

	a = math.sin(lat_init)
	b = math.sin(lat_end)
	c = math.cos(lat_init)
	d = math.cos(lat_end)
	e = math.cos(lon_end - lon_init)
	#print("debug \t\t\t : " , a * b + c * d * e )
	f = math.acos( a * b + c * d * e)
	g = radToDeg(f)

	distance = 60 * g

	return distance



# ----------------------
#	calcul de l'angle
#	entre deux points
# ----------------------
def dirToPoint(p1, p2):
	longDelta = degToRad(p2.Py_lon - p1.Py_lon)
	y = math.sin(longDelta) * math.cos(degToRad(p2.Px_lat))
	x = math.cos(degToRad(p1.Px_lat)) * math.sin(degToRad(p2.Px_lat)) - math.sin(degToRad(p1.Px_lat)) * math.cos(degToRad(p2.Px_lat)) * math.cos(longDelta)
	angle = radToDeg(math.atan2(y, x))
	if (angle < 0):
		angle += 360

	return angle



# ----------------------
#	retourne le temps
#	nécessaire en heures
#	pour aller d'un Point
#	1 à un Point 2
# ----------------------
def timeToPoint(p1, p2, model):
	#verification de la distance restante à parcourir
	d = distanceToPoint(p1, p2)
	if d == 0.0:
		return 0.0

	angle = dirToPoint(p1, p2)
	speed , win2point = model.getBoatSpeed(p1, angle)
	#on retourne une valeur "aberrante" si la vitesse est trop faible
	if speed < 0.1:
		return d / 0.001

	t = d / speed
	if t > model.ptime:
		newPoint = Point()
		newPoint.t = p1.t + model.ptime
		newPoint.Px_lat , newPoint.Py_lon = arrivalPoint(p1, angle, (speed*model.ptime))
		return model.ptime + timeToPoint(newPoint, p2, model)
	else:
		return t

# ----------------------
#	retourne le temps
#	nécessaire en heures
#	pour aller d'un Point
#	1 à un Point 2
# ----------------------
def timeToPointEnsemble(p1, p2, model, idFichierEnsemble):
	#verification de la distance restante à parcourir
	d = distanceToPoint(p1, p2)
	if d == 0.0:
		return 0.0

	angle = dirToPoint(p1, p2)
	speed , win2point = model.getBoatSpeedEnsemble(p1, angle, idFichierEnsemble)
	#on retourne une valeur "aberrante" si la vitesse est trop faible
	if speed < 0.1:
		return d / 0.001

	t = d / speed
	if t > model.ptime:
		newPoint = Point()
		newPoint.t = p1.t + model.ptime
		newPoint.Px_lat , newPoint.Py_lon = arrivalPoint(p1, angle, (speed*model.ptime))
		return model.ptime + timeToPoint(newPoint, p2, model)
	else:
		return t


# ----------------------
#	retourne le temps
#	nécessaire en heures
#	pour aller d'un Point
#	1 à un Point 2 avec la
#	vitesse max du navire
# ----------------------
def timeToPointOptimiste(p1, p2, model):
	#verification de la distance restante à parcourir
	d = distanceToPoint(p1, p2)
	if d == 0.0:
		return 0.0
	speed = model.polar.bestSpeed
	t = d / speed
	return t


# ----------------------
#	retourne 1 si oui
# ----------------------
def checkFinish(model, p):
	if p.time2dest < model.ptime:
		return 1
	return 0



# ----------------------
#	retourne les coordonnées
#	du Point atteint après
#	une distance Length
# ----------------------
def arrivalPoint(p1, dir, length):

	l = length * (math.cos(degToRad(dir))) / 60.0
	lat_end = p1.Px_lat + l
	a_lat = (p1.Px_lat + lat_end) / 2.0
	g = length * (math.sin(degToRad(dir))) / (60 * (math.cos(degToRad(a_lat))))
	lon_end = p1.Py_lon + g
	lon_end = lon_end + 540
	while lon_end >= 360:
		lon_end -= 360
	lon_end -= 180

	return lat_end , lon_end


# ----------------------
#	computeTime2dest
# ----------------------
def computeTime2dest(model, p):
	d = p.dist2dest = distanceToPoint(p, model.end_point)
	if d == 0.0:
		p.time2dest = 0.0
	else:
		p.time2dest = timeToPoint(p, model.end_point, model)
	return p.time2dest

# ----------------------
#	computeTime2destOptimiste
# ----------------------
def computeTime2destOptimiste(model, p):
	d = p.dist2dest = distanceToPoint(p, model.end_point)
	if d == 0.0:
		p.time2dest = 0.0
	else:
		p.time2dest = timeToPointOptimiste(p, model.end_point, model)
	return p.time2dest
	
# ----------------------
#	prepareSolForSim
#		permet de déterminer
#		la position du navire
#		à t=6.0 même lorsque
#		celle-ci n'est pas dans
#		la solution
# ----------------------
def prepareSolForSim(sol , model):
	i = 0
	while sol[i].t < 6.0:
		i+=1
	i+=-1
	if sol[i].t == 6.0:
		return
	p = Point()
	dirr = dirToPoint(sol[i] , sol[i+1])
	speed , _= model.getBoatSpeed(sol[i], dirr)
	p.Px_lat , p.Py_lon = arrivalPoint(sol[i], dirr, speed*(6.0-sol[i].t))
	p.t = 6.0
	p.awa = 0.0
	p.time2dest = sol[i].time2dest - (6.0-sol[i].t)
	return p , i