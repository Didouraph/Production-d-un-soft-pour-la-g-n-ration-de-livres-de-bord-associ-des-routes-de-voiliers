from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.problems import get_problem
from pymoo.optimize import minimize
from pymoo.core.problem import Problem
from pymoo.core.mutation import Mutation

import random
import numpy as np

from model_robuste import *
from sol import *

from concurrent.futures import ThreadPoolExecutor
num_threads = 1
import copy


import csv
try:
	from sklearn.model_selection import train_test_split
	from sklearn.ensemble import RandomForestRegressor
	from sklearn.metrics import mean_absolute_error, r2_score
except ModuleNotFoundError:
	train_test_split = None
	RandomForestRegressor = None
	mean_absolute_error = None
	r2_score = None

import numpy as np
import pandas as pd
import os

try:
	import pareto_triple as pt
except Exception:
	pt = None





# ==========================================================
#
#	  DUPLICATE ELIMINATION
#
#
# ==========================================================
from pymoo.core.duplicate import ElementwiseDuplicateElimination
class MyDuplicateElimination(ElementwiseDuplicateElimination):

	def is_equal(self, a, b):
		if len(a.X[0]) != len(b.X[0]):
			return False
		for i in range(len(a.X[0])):
			if a.X[0][i].Px_lat != b.X[0][i].Px_lat or a.X[0][i].Py_lon != b.X[0][i].Py_lon:
				return False
		return True

































import copy
# ==========================================================
#
#	  CROSSOVER
#
#
# ==========================================================
from pymoo.core.crossover import Crossover
class MyCrossover(Crossover):
	def __init__(self):
		# define the crossover: number of parents and number of offsprings
		super().__init__(2, 2, 1.0)

	def _do(self, problem, X, **kwargs):
		n_matings = len(X[0])
		Y = np.full_like(X, None, dtype=object)
		# for each mating provided
		for k in range(n_matings):
			# get the first and the second parent
			a, b = X[0, k, 0], X[1, k, 0]
			Y[0, k, 0], Y[1, k, 0] = copy.deepcopy(b), copy.deepcopy(a)
		return Y



























# ==========================================================
#
#	  MUTATION
#
#
# ==========================================================
class MyMutation(Mutation):
	def __init__(self,model):
		self.model = model
		super().__init__()


	def _do(self, problem, X, **kwargs):
		for i in range(len(X)):
			#print(len(X[i][0]))
			if len(X[i][0]) < 5:
				prob = random.randint(0, 90)
			else:
				prob = random.randint(0, 99)

			# Déterminer le mode
			#add
			if prob <= 70:
				#print("add")
				mode = 0
			#modify
			elif prob <= 90:
				#print("modify")
				mode = 1
			#delete
			else:
				#print("delete")
				mode = 2





			if len(X[i][0]) <= 2:
				operator = 0
				loc = 0
			else:
				loc = random.randint(1, len(X[i][0]) -2)



			#-------------------------------------------------
			#			   add waypoint
			#-------------------------------------------------
			if mode == 0:
				#print("debug : add")
				#print("\tloc : " , loc)
				
				angles = random.choice([-60, -45, -35, -25, -10, -5, 5, 10, 25, 30, 45, 60])
				newdir = dirToPoint(X[i][0][loc], X[i][0][loc+1]) + angles
				duration = X[i][0][loc+1].t - X[i][0][loc].t / 2

				speed , _ = self.model.getBoatSpeed(X[i][0][loc], newdir)

				newPoint = Point()
				newPoint.Px_lat , newPoint.Py_lon = arrivalPoint(X[i][0][loc], newdir, (speed*self.model.WeatherTimePeriod))

				#correctPoint(newPoint , self.model)

				newPoint.t = X[i][0][loc].t + duration
				X[i][0] = np.insert(X[i][0] , loc , newPoint)
				#print("\tnew : " , X[i][0][loc])
			#-------------------------------------------------
			#			   modify waypoint
			#-------------------------------------------------
			elif mode == 1:
				#print("debug : modify")
				#print("\tloc : " , loc)
				#print("\tbefore : " , X[i][0][loc])
				angles = random.choice([-15, -10, -5, 5, 10, 15])
				newdir = dirToPoint(X[i][0][loc-1], X[i][0][loc]) + angles
				duration = X[i][0][loc].t - X[i][0][loc - 1].t

				speed , _ = self.model.getBoatSpeed(X[i][0][loc-1], newdir)
				X[i][0][loc].Px_lat , X[i][0][loc].Py_lon = arrivalPoint(X[i][0][loc-1], newdir, speed * duration)

				correctPoint(X[i][0][loc] , self.model)
				#print("\tafter : " , X[i][0][loc])
			#-------------------------------------------------
			#			   supress waypoint
			#-------------------------------------------------
			elif mode == 2:
				#print("debug : Supress")
				#print("\tloc : " , loc)
				#print("\tremoved : " , X[i][0][loc])
				X[i][0] = np.delete(X[i][0],loc)

			

			
		return X



# -------------------------------------------------------
#				Fonction de correction
#				permet de recentrer un 
#				point dans la zone 
#				couverte par le GRIB
#
def correctPoint(point , model):
	if point.Px_lat < model.weather.WeatherFirstLat:
		point.Px_lat = copy.deepcopy(model.weather.WeatherFirstLat)
	if point.Px_lat > model.weather.WeatherLastLat:
		point.Px_lat = copy.deepcopy(model.weather.WeatherLastLat)
	if point.Py_lon < model.weather.WeatherFirstLon:
		point.Py_lon = copy.deepcopy(model.weather.WeatherFirstLon)
	if point.Py_lon > model.weather.WeatherLastLon:
		point.Py_lon = copy.deepcopy(model.weather.WeatherLastLon)

















# ==========================================================
#
#	  PROBLEM
#
#
# ==========================================================
class RoutingProblem(Problem):
	def __init__(self, model):
		super().__init__(n_var=1, n_obj=3, n_constr=1)
		self.model = model

	#Ici l'évaluation se fait élément par élément
	#la fonction est donc appelé autant de fois que la taille de la population
	def _evaluate(self, X, out, *args, **kwargs):
		g1 = [0] * len(X)
		f1 = [0] * len(X)
		f2 = [0] * len(X)
		f3 = [0] * len(X)

		for i in range(len(X)):
			temps, stress, robustesse = evaluateOneChrom(X[i][0], self.model)
			g1[i] = temps - (self.model.weather.WeatherNbPeriods * self.model.weather.WeatherTimePeriod * 2)
			f1[i] = temps
			f2[i] = stress
			f3[i] = robustesse


		out["G"] = np.column_stack([g1])
		out["F"] = np.column_stack([ f1 , f2 , f3])


# -------------------------------------------------------
#				Fonction d'évaluation
#
def evaluateOneChrom(sol , model):
	#print(nbGen)

	Sum_Wind_Strengh, Sum_Wind_Angle, Deviation_Strengh, Deviation_Angle = repairSol(sol,model)

	Stress = 0.0
	pawa = sol[0].awa
	for j in range(len(sol) -1):
		#on ne parcours pas deux points équivalent
		if sol[j].Px_lat == sol[j+1].Px_lat and sol[j].Py_lon == sol[j+1].Py_lon:
			continue
		stressTemp = getStress(sol[j] , sol[j+1] , model, pawa)[0]
		pawa = sol[j].awa
		#print("pawa: " , pawa)
		Stress += stressTemp

	robustesse = 0.0
	#
	# ====> ici on normalise le vent et l'angle separement,
	#       on calcule l'ecart type de chacun, puis on somme le tout.
	#
	for i in range(1, len(sol)):
		# On compare le point courant avec toutes les variantes de la météo d'ensemble.
		direction_errors = []
		force_errors = []

		# Météo de référence au point précédent.
		angle_ref, force_ref = model.weather.getweather(sol[i - 1])

		# Parcours des scénarios météo d'ensemble disponibles.
		for k in range(max(0, model.weather.nb_fichierensemble - 1)):
			# Météo du scénario k au même endroit.
			windDir, windForce = model.weather.getweatherEnsemble(sol[i - 1], k)

			# Écart angulaire minimal sur un cercle (en degrés [0-180]).
			delta_dir = abs(angle_ref - windDir) % 360.0
			delta_dir = min(delta_dir, 360.0 - delta_dir)
			# Conversion en radians et application du cosinus pour amplifier les erreurs.
			# Résultat : 1 - cos(angle_rad) produit des valeurs entre [0, 2]
			# 0° → 0 (identique), 90° → 1, 180° → 2 (opposé)
			delta_dir_rad = math.radians(delta_dir)
			delta_dir = 1.0 - math.cos(delta_dir_rad)

			# Écart relatif de force du vent, avec une échelle minimale de 1.
			force_scale = max(1.0, force_ref)
			# La division par la force de référence rend l'écart comparable entre vents faibles et forts.
			delta_force = abs(force_ref - windForce) / force_scale

			# On stocke les erreurs pour calculer leur dispersion.
			direction_errors.append(delta_dir)
			force_errors.append(delta_force)

		# Plus les directions varient entre scénarios, plus la robustesse augmente.
		# Avec cosinus : écart-type amplifié (valeurs ~0.5-1.0 au lieu de ~0.001)
		if direction_errors:
			robustesse += float(np.std(direction_errors))
		# Même logique pour la force du vent.
		if force_errors:
			robustesse += float(np.std(force_errors))



	return sol[len(sol) -1].t , Stress , robustesse




# ==========================================================
#
#	  SOLUTION REPARATION
#
#
# ==========================================================
def repairSol(sol,model):
	sol_temp = []
	sum_Strengh=0
	sum_Angle=0

	List_Strengh = []
	List_Angle = []

	for i in range(1,len(sol)):

		angle = dirToPoint(sol[i-1], sol[i])
		speed , win2point = model.getBoatSpeed(sol[i-1],angle)

		if speed < 0.2:
			angle += random.choice([-45, 45])
			newPoint = Point()
			newPoint.Px_lat , newPoint.Py_lon = arrivalPoint(sol[i-1] , angle , distanceToPoint(sol[i-1],sol[i]) / math.sqrt(2) )
			newPoint.t = sol[i-1].t + timeToPoint(sol[i-1] , newPoint , model)
			sol_temp.append(newPoint)
			sol[i].t = newPoint.t + timeToPoint(newPoint , sol[i] , model)
		else:
			sol[i].t = sol[i-1].t + timeToPoint(sol[i-1],sol[i],model)

		sol[i].awa, Strengh = model.weather.getweather(sol[i])
		List_Strengh.append(Strengh)
		List_Angle.append(sol[i].awa)
		sum_Strengh = sum_Strengh+Strengh
		sum_Angle = sum_Angle+sol[i].awa

		sol_temp.append(sol[i])

	return sum_Strengh,sum_Angle,np.std(List_Strengh),np.std(List_Angle)





# ---------------------------------------------------- ---------------------------------------------------- ----------------------------------------------------
#	  ███████╗ ██████╗ ███╗   ██╗ ██████╗████████╗██╗ ██████╗ ███╗   ██╗	██████╗ ███████╗	███████╗████████╗██████╗ ███████╗███████╗███████╗
#	  ██╔════╝██╔═══██╗████╗  ██║██╔════╝╚══██╔══╝██║██╔═══██╗████╗  ██║	██╔══██╗██╔════╝	██╔════╝╚══██╔══╝██╔══██╗██╔════╝██╔════╝██╔════╝
#	  █████╗  ██║   ██║██╔██╗ ██║██║		██║   ██║██║   ██║██╔██╗ ██║	██║  ██║█████╗	    ███████╗   ██║   ██████╔╝█████╗  ███████╗███████╗
#	  ██╔══╝  ██║   ██║██║╚██╗██║██║		██║   ██║██║   ██║██║╚██╗██║	██║  ██║██╔══╝	    ╚════██║   ██║   ██╔══██╗██╔══╝  ╚════██║╚════██║
#	  ██║	  ╚██████╔╝██║ ╚████║╚██████╗   ██║   ██║╚██████╔╝██║ ╚████║	██████╔╝███████╗	███████║   ██║   ██║  ██║███████╗███████║███████║
#	  ╚═╝	   ╚═════╝ ╚═╝  ╚═══╝ ╚═════╝   ╚═╝   ╚═╝ ╚═════╝ ╚═╝  ╚═══╝	╚═════╝ ╚══════╝	╚══════╝   ╚═╝   ╚═╝  ╚═╝╚══════╝╚══════╝╚══════╝
# ---------------------------------------------------- ---------------------------------------------------- ----------------------------------------------------
#
#   Produit par Goulven Guillou
#


def getStress(xyinit,xyend, model, pawa):
	#verification de la distance restante à parcourir
	d = distanceToPoint(xyinit, xyend)
	if d == 0.0:
		return 0.0, 0, 0

	angle = dirToPoint(xyinit, xyend)
	speed , win2point = model.getBoatSpeed(xyinit, angle)

	t = d / speed
	if t > model.ptime:
		newPoint = Point()
		newPoint.t = xyinit.t + model.ptime
		newPoint.Px_lat , newPoint.Py_lon = arrivalPoint(xyinit, angle, (speed*model.ptime))
		stress1 = getStressSub(xyinit,newPoint,model,xyinit.awa,d,angle,speed,win2point)
		return (stress1[0] + getStress(newPoint,xyend,model,xyinit.awa)[0]), 0, 0
	else:
		return getStressSub(xyinit,xyend,model,pawa,d,angle,speed,win2point)

def getStressSub(xyinit, xyend, model, pawa,dst,boatDir,boatSpeed,win2boatAngle):
	#dst = distanceToPoint(xyinit, xyend)
	#boatDir = dirToPoint(xyinit, xyend)
	#deltaT = timeToPoint(xyinit, xyend, model)

	if dst < 0.001:
		return 0.0, 0, 0

	windDir , windForce = model.weather.getweather(xyinit)
	#boatSpeed , win2boatAngle = model.getBoatSpeed(xyinit, boatDir)

	boatDir -= 180.0
	windDir += 180.0

	x = boatSpeed * math.sin(math.pi * boatDir / 180.0) + windForce * math.sin(math.pi * windDir / 180.0)
	y = boatSpeed * math.cos(math.pi * boatDir / 180.0) + windForce * math.cos(math.pi * windDir / 180.0)

	aws = math.sqrt(x * x + y * y)
	awa = math.atan2(y, x) * 180.0 / math.pi
	awa = 270 - awa
	boatDir += 180
	windDir -= 180
	awa -= boatDir
	awaresult = awa
	while awa > 180:
		awa -= 360
	while awa < -179:
		awa += 360
	if pawa == 0.0:
		pawa = awa

	#virement (changement de direction face au vent)
	STRESS_Ctack = 20.0
	# empanage (changement de direction vent de dos)
	STRESS_Cjibe = 60.0

	#ld = light wind
	STRESS_Cld = 5.0
	STRESS_Csu = 9.0
	STRESS_Csw = 7.0
	STRESS_Clw = 4.0
	STRESS_lw = 10.0
	STRESS_sw = 20.0
	STRESS_suw = 16.0
	STRESS_ldw = 12.0

	#STRESS_Ctack,	STRESS_Cjibe,   STRESS_Cld,  	STRESS_Csu,  	STRESS_Csw,  	STRESS_Clw,  	STRESS_lw,		STRESS_sw,	STRESS_suw,  	STRESS_ldw
	#Ctack,			Cjibe,	  		Cld,			Csu,			Csw,			Clw,			lw,				sw,			suw,			ldw

	strongWind = strongUpWind = lightWind = lightDownWind = 0.0
	tack = 0
	jibe = 0

	if aws > STRESS_sw:
		strongWind = aws - STRESS_sw

	if aws < STRESS_lw:
		lightWind = STRESS_lw - aws

	if aws > STRESS_suw:
		strongUpWind = aws - STRESS_suw

	if aws < STRESS_ldw:
		lightDownWind = STRESS_ldw - aws

	nb_jibe=0
	nb_tack=0

	if awa * pawa < 0:
		if abs(windDir - boatDir ) < 90:
			nb_tack+=1
			tack += 1
		else:
			nb_jibe+=1
			jibe += 1

	tStress = STRESS_Ctack * tack  + STRESS_Cjibe * jibe + STRESS_Cld * lightDownWind + STRESS_Csu * strongUpWind + STRESS_Csw * strongWind + STRESS_Clw * lightWind
	'''
	print("\n\n====================")
	print("Pour un stress de : " , tStress)
	print("position start : " , xyinit.Px_lat , " " , xyinit.Py_lon)
	print("position end   : " , xyend.Px_lat , " " , xyend.Py_lon)
	print("windDir : " , windDir , " windForce : " , windForce)
	print("twa : " , windDir - boatDir , "  awa : " , awa)
	print("tws : " , windForce , " aws : " , aws)
	print("boatSpeed : " , boatSpeed , " boatDir : " , boatDir)
	print("Stress : " , tStress)
	print("Temps : " , xyinit.t)
		#print("Lat:",xyinit.Px_lat," lon:" ,xyinit.Py_lon, "Stress : " , tStress , " ... Vitesse(navire) : " , boatSpeed , " Direction(navire) : " , boatDir , " Vitesse(vent) : ", windForce , " Direction(vent) : " , windDir )
	'''
	return tStress , nb_tack , nb_jibe


def auto_generate_pareto_plots_from_arrays(times, stress, robust, route_names=None, out_dir='.', z_metric='normalized_std_mean'):
	"""Generates pareto CSV, PNGs and HTML using pareto_triple helpers.

	times, stress, robust: iterables of floats (same length)
	route_names: optional list of route identifiers (strings)
	out_dir: directory where to write outputs (will be created)
	z_metric: metric name to use for the third axis inside the rows dict
	Returns True on success, False otherwise.
	"""
	if pt is None:
		return False

	os.makedirs(out_dir, exist_ok=True)

	n = len(times)
	if route_names is None:
		route_names = [f"route_{i}" for i in range(n)]

	rows = []
	for i in range(n):
		rows.append(
			{
				"route_file": str(route_names[i]),
				"time_h": float(times[i]),
				"stress": float(stress[i]),
				z_metric: float(robust[i]),
				"mean_score": 0.0,
				"mean_dir_error_deg": 0.0,
				"mean_force_error_kn": 0.0,
				"mean_std_dir_error_deg": 0.0,
				"mean_std_force_error_kn": 0.0,
				"std_sum_errors": 0.0,
				"normalized_std_mean": 0.0,
				"pareto_front_2d": False,
				"pareto_front_3d": False,
				"pareto_front": False,
			}
		)

	# If needed compute normalized metric
	try:
		if z_metric == "normalized_std_mean":
			pt.add_normalized_std_mean(rows)
	except Exception:
		pass

	out_csv = os.path.join(out_dir, "pareto_triple.csv")
	try:
		pt.save_results_csv(out_csv, rows)
		# 3 plans 2D demandes par l'utilisateur
		pt.save_projection_plot(os.path.join(out_dir, "pareto_heures_stress.png"), rows, "time_h", "stress", z_metric, "z_desc")
		pt.save_projection_plot(os.path.join(out_dir, "pareto_heures_robustesse.png"), rows, "time_h", z_metric, z_metric, "z_desc")
		pt.save_projection_plot(os.path.join(out_dir, "pareto_stress_robustesse.png"), rows, "stress", z_metric, z_metric, "z_desc")

		# Garder aussi les sorties 3D/compare pour compatibilité
		pt.save_pareto_plot(os.path.join(out_dir, "pareto_triple.png"), rows, z_metric, "z_desc")
		pt.save_front_comparison_plot(os.path.join(out_dir, "pareto_compare_2d_3d.png"), rows, z_metric)

		try:
			pt.save_pareto_plot_html(os.path.join(out_dir, "pareto_triple.html"), rows, z_metric, "z_desc")
		except Exception:
			pass
	except Exception:
		return False
	return True