import sys
sys.path.insert(1,"../")
from model_robuste import *


from genetic import *
from sol import *

#Algorithme SMSEMOA
from pymoo.algorithms.moo.sms import SMSEMOA
#Algotihme MOEAD
from pymoo.algorithms.moo.moead import MOEAD
from pymoo.optimize import minimize
from pymoo.util.ref_dirs import get_reference_directions
from pymoo.termination import get_termination

import time
import datetime
import matplotlib.pyplot as plt
import sys
import numpy as np
import copy
import os

#from mpl_toolkits.basemap import Basemap

sys.setrecursionlimit(99999)

import warnings
warnings.filterwarnings("ignore")

start_time = time.time()
#input_data = input("Générer une nouvelle isochrone ? : Y / N")
input_data = "Y"

#		██╗███╗   ██╗██╗████████╗██╗ █████╗ ██╗     ██╗███████╗ █████╗ ████████╗██╗ ██████╗ ███╗   ██╗
#		██║████╗  ██║██║╚══██╔══╝██║██╔══██╗██║     ██║██╔════╝██╔══██╗╚══██╔══╝██║██╔═══██╗████╗  ██║
#		██║██╔██╗ ██║██║   ██║   ██║███████║██║     ██║███████╗███████║   ██║   ██║██║   ██║██╔██╗ ██║
#		██║██║╚██╗██║██║   ██║   ██║██╔══██║██║     ██║╚════██║██╔══██║   ██║   ██║██║   ██║██║╚██╗██║
#		██║██║ ╚████║██║   ██║   ██║██║  ██║███████╗██║███████║██║  ██║   ██║   ██║╚██████╔╝██║ ╚████║
#		╚═╝╚═╝  ╚═══╝╚═╝   ╚═╝   ╚═╝╚═╝  ╚═╝╚══════╝╚═╝╚══════╝╚═╝  ╚═╝   ╚═╝   ╚═╝ ╚═════╝ ╚═╝  ╚═══╝
if len(sys.argv) != 2:
	print("Usage: python3 main.py <param.file>")
else:
	paramFile = sys.argv[1]

#LECTURE PARAMS
params = []
with open(paramFile, 'r') as fichier:
	# Lire chaque ligne du fichier
	for ligne in fichier:
		if len(ligne.strip().split(": ")) > 1:
			params.append(ligne.strip().split(": ")[1])
		else:
			params.append("")

# S'assure que les dossiers de sortie existent avant toute ecriture.
os.makedirs(params[25], exist_ok=True)
os.makedirs(params[26], exist_ok=True)

model = Model(str(params[9]),str(params[27]))

model.define_param(	
	float(params[0]), #wakesize
	float(params[1]), #conesize
	float(params[2]), #endcone
	float(params[3]), #epsilon
	float(params[4]), #pangle
	float(params[5]), #ptime
	float(params[6]), #maxpoints
	float(params[7]), #maxfinish
	int(params[8]),	  #fullangle
	float(params[13]),#reductiontaille
	float(params[21]),#voisinage
	params[23] #datestart
	)

InitPoint = Point()
InitPoint.Px_lat = float(params[18])
InitPoint.Py_lon = float(params[19])
InitPoint.t = 0.0

endPoint = Point()
endPoint.Px_lat = float(params[15])
endPoint.Py_lon = float(params[16])
endPoint.t = 0

model.definePoint(InitPoint,endPoint)
model.polar.printNbPolar()




'''
p1 = Point()
p2 = Point()
p3 = Point()

p1.Px_lat = 33.16424850040152
p1.Py_lon = -16.69567748685722

p2.Px_lat = 33.15166837702279
p2.Py_lon = -17.084611993128647

p3.Px_lat = 33.018747196485165
p3.Py_lon = -21.194082199247532

print(angle3(p2, p1, p3))
exit()
'''


#		██╗███████╗ ██████╗  ██████╗██╗  ██╗██████╗  ██████╗ ███╗   ██╗███████╗
#		██║██╔════╝██╔═══██╗██╔════╝██║  ██║██╔══██╗██╔═══██╗████╗  ██║██╔════╝
#		██║███████╗██║   ██║██║     ███████║██████╔╝██║   ██║██╔██╗ ██║█████╗  
#		██║╚════██║██║   ██║██║     ██╔══██║██╔══██╗██║   ██║██║╚██╗██║██╔══╝  
#		██║███████║╚██████╔╝╚██████╗██║  ██║██║  ██║╚██████╔╝██║ ╚████║███████╗
#		╚═╝╚══════╝ ╚═════╝  ╚═════╝╚═╝  ╚═╝╚═╝  ╚═╝ ╚═════╝ ╚═╝  ╚═══╝╚══════╝
                                                                       
if input_data == 'Y':
	isoliste = []
	isoInit = iso()
	isoInit.listePoints.append(model.start_point)
	isoliste.append(isoInit)


	LonMin = model.weather.WeatherFirstLon
	LonMax = model.weather.WeatherIncrement_yLon * model.weather.WeatherNbY + LonMin

	Latmin = model.weather.WeatherFirstLat
	Latmax = model.weather.WeatherIncrement_xLat * model.weather.WeatherNbX + Latmin
	

	# ==================== AFFICHAGE
	'''
	plt.figure(figsize=(8, 6))  # Réglez la taille de la figure selon vos besoins
	plt.xlim(LonMin, LonMax)  # Définir les limites de l'axe des x
	plt.ylim(Latmin, Latmax)  # Définir les limites de l'axe des y

	#plt.title('Graphique avec plusieurs courbes')
	#plt.xlabel('Py_Lon')
	#plt.ylabel('Px_Lat')

	plt.grid(True)  # Activer la grille si nécessaire
	
	m = Basemap(projection='merc',llcrnrlat=Latmin,urcrnrlat=Latmax,llcrnrlon=LonMin,urcrnrlon=LonMax,lat_ts=20,resolution='c')
	m.drawcoastlines()
	m.fillcontinents(color='coral',lake_color='aqua')
	m.drawparallels(np.arange(-90.,91.,30.))
	m.drawmeridians(np.arange(-180.,181.,60.))
	m.drawmapboundary(fill_color='aqua') 
	'''
	# ==================== \AFFICHAGE

	for i in range(1,500):
		sortie = isoliste[i-1].computeNextIso(model,None)
		#print(sortie)
		if isinstance(sortie,Point):
			pointFinal = sortie
			break
		print("new iso " , i , " size : " , len(sortie.listePoints) , " at " , sortie.listePoints[0].t)

		liste_Lat = [point.Px_lat for point in sortie.listePoints]
		liste_Lon = [point.Py_lon for point in sortie.listePoints] 

		# ==================== AFFICHAGE
		'''
		x , y = m(liste_Lon,liste_Lat)
		plt.scatter(x , y , s=1)
		#plt.plot(x, y, marker='o', linestyle='-',  linewidth=2, markersize=1)
		plt.pause(0.1)
		'''
		# ==================== \AFFICHAGE
		
		isoliste.append(sortie)


	#liste des X et Y pour l'affichage sur le graphique
	liste_x_ligne_final = []
	liste_y_ligne_final = []

	#liste des points de l'isochrone
	sampling_isochrone_init = []

	#récupération du point final de l'isochrone
	p = sortie

	print("FIN : on est à un temps de :::: ",sortie.t)
	print("Trouvé point final !")

	# -------------------------------------------------------------
	#	écriture sortie isochrone
	# -------------------------------------------------------------
	#ecriture dans un fichier, 
	#recherche des différents points composant la solution
	#ajout de ces points dans la solution initial
	while p.prev is not None:
		liste_x_ligne_final.append(p.Py_lon)
		liste_y_ligne_final.append(p.Px_lat)
		sampling_isochrone_init.append(p)
		p = p.prev
	sampling_isochrone_init.append(InitPoint)
	#inversion de la liste pour aller de la fin au début (on retrouve la route en partant du point final)
	sampling_isochrone_init = sampling_isochrone_init[::-1]
	sampling_isochrone_init.insert(0,copy.deepcopy(model.start_point))
	model.end_point.t = sampling_isochrone_init[-1].t + sampling_isochrone_init[-1].time2dest
	sampling_isochrone_init.append(copy.deepcopy(model.end_point))

	writeSol(str(params[26]+"/iso.out") , sampling_isochrone_init, 0.0)

	# ==================== AFFICHAGE
	'''
	x , y = m(liste_y_ligne_final , liste_x_ligne_final)
	#Affichage de la solution finale
	#plt.scatter(x, y, s=3, color='black')
	plt.plot(x, y, marker='o', linestyle='-', color='black', linewidth=2, markersize=1)
	plt.pause(1.0)
	'''
	# ==================== \AFFICHAGE

elif input_data == 'N':
	sampling_isochrone_init = []
	with open(str(params[26]+"/iso.out"), "r") as file:
		for line in file:
			x, y, awa, t, time2dest = map(float, line.split())
			p = Point()
			p.Px_lat = x
			p.Py_lon = y
			p.awa = awa
			p.t = t
			p.time2dest = time2dest
			sampling_isochrone_init.append(p)
	

else:
	print("Indiquez N ou Y ...")
	exit()

#		 █████╗ ██╗      ██████╗  ██████╗          ██████╗ ███████╗███╗   ██╗███████╗████████╗██╗ ██████╗ ██╗   ██╗███████╗
#		██╔══██╗██║     ██╔════╝ ██╔═══██╗        ██╔════╝ ██╔════╝████╗  ██║██╔════╝╚══██╔══╝██║██╔═══██╗██║   ██║██╔════╝
#		███████║██║     ██║  ███╗██║   ██║        ██║  ███╗█████╗  ██╔██╗ ██║█████╗     ██║   ██║██║   ██║██║   ██║█████╗  
#		██╔══██║██║     ██║   ██║██║   ██║        ██║   ██║██╔══╝  ██║╚██╗██║██╔══╝     ██║   ██║██║▄▄ ██║██║   ██║██╔══╝  
#		██║  ██║███████╗╚██████╔╝╚██████╔╝        ╚██████╔╝███████╗██║ ╚████║███████╗   ██║   ██║╚██████╔╝╚██████╔╝███████╗
#		╚═╝  ╚═╝╚══════╝ ╚═════╝  ╚═════╝          ╚═════╝ ╚══════╝╚═╝  ╚═══╝╚══════╝   ╚═╝   ╚═╝ ╚══▀▀═╝  ╚═════╝ ╚══════╝
                                                                                                                   

from pymoo.core.population import Population
from pymoo.core.evaluator import Evaluator

# -----------------------------------
#		Solution basé sur l'isochrone
#transformation en np.array pour des raisons de performances
sampling_isochrone_init = np.array(sampling_isochrone_init)
#repairSol(sampling_isochrone_init , model)
print("sol init")
printSol(sampling_isochrone_init,0.0)

if False:
	pop_size=0
	folder = "./sol_init"
	if not os.listdir(folder):
		print("error initialisation folder empty")
		print("exit")
		exit()
	else:
		# Parcourir chaque fichier dans le folder
		sampling = []
		for nom_fichier in os.listdir(folder):
			chemin_complet = os.path.join(folder, nom_fichier)
			print("Lecture du fichier : " , nom_fichier)
			with open(chemin_complet, 'r', encoding='utf-8') as fichier:
				routetemp = []
				for ligne in fichier:
					pointTemp = Point()
					pointTemp.Px_lat = float(ligne.strip().split(" ")[0])
					pointTemp.Py_lon = float(ligne.strip().split(" ")[1])
					pointTemp.t = float(ligne.strip().split(" ")[2])
					routetemp.append(pointTemp)
			routetemp.append(endPoint)
			print("\tétat : " , pointTemp.t)
			sampling.append(routetemp)
			pop_size=pop_size+1
		#
		#	INITIALISATION DE LA POPULATION INITIAL
		#			SAMPLING
		X = np.full((pop_size, 1), None, dtype=object)
		for i in range( 0 , pop_size):
			repairSol(sampling[i],model)
			printSol(sampling[i],0.0)
			X[i , 0] = copy.deepcopy(sampling[i])
else:
	pop_size=int(params[11])
	# -----------------------------------
	#	Solution basé sur la route directe
	sampling_routeDirecte = []
	sampling_routeDirecte.append(model.start_point)

	#copie du point initial
	newpoint = model.start_point

	while newpoint.time2dest >= model.ptime:
		routeDirecte_direction = dirToPoint(newpoint , model.end_point)
		boatSpeed , _ = model.getBoatSpeed(newpoint , routeDirecte_direction)

		#création du nouveau point , ajout de ses coordonnées
		new_point = Point()
		new_point.Px_lat , new_point.Py_lon = arrivalPoint(newpoint , routeDirecte_direction , model.ptime * boatSpeed)
		new_point.t = newpoint.t + model.ptime
		new_point.calcAll(model)

		#ajout du nouveau point à la liste
		sampling_routeDirecte.append(new_point)
		newpoint = new_point

	sampling_routeDirecte.append(model.end_point)
	#transformation en np.array pour des raisons de performances
	sampling_routeDirecte = np.array(sampling_routeDirecte)
	repairSol(sampling_routeDirecte , model)

	#MULTI ISOCHRONE == == FALSE
	#SIMPLE ISOCHRONE == == TRUE
	#
	#	INITIALISATION DE LA POPULATION INITIAL
	#			SAMPLING
	
	X = np.full((pop_size, 1), None, dtype=object)

	if True:
		for i in range( 0 , pop_size , 2):
			X[i , 0] = copy.deepcopy(sampling_isochrone_init)
			X[i+1 , 0] = copy.deepcopy(sampling_routeDirecte)
	else:
		for i in range( 0 , 10 , 2):
			X[i , 0] = copy.deepcopy(sampling_isochrone_init)
			X[i+1 , 0] = copy.deepcopy(sampling_routeDirecte)


		centralPoint = Point()
		centralPoint.Px_lat = (InitPoint.Px_lat+endPoint.Px_lat) / 2
		centralPoint.Py_lon = (InitPoint.Py_lon+endPoint.Py_lon) / 2
		#-----------------------
		distance = distanceToPoint(centralPoint,InitPoint)
		angle = dirToPoint(centralPoint,InitPoint)
		#-----------------------
		p1 = Point()
		p2 = Point()
		#-----------------------
		p1.Px_lat , p1.Py_lon = arrivalPoint(centralPoint,angle+90,distance)
		p2.Px_lat , p2.Py_lon = arrivalPoint(centralPoint,angle-90,distance)

		indice = 10
		distance = distanceToPoint(p1,p2) / (pop_size-10)
		direction = dirToPoint(p1,p2)
		print(InitPoint)
		print(p1)
		print(p2)
		print(endPoint)
		while indice < pop_size:
			routetemp = []
			routetemp.append(InitPoint)
			centralIso = Point()
			if indice>10:
				centralIso.Px_lat, centralIso.Py_lon = arrivalPoint(p2,direction-180,distance*(indice-10))
			else:
				centralIso = p2
			print("\tDEBUG :: " , routetemp[-1])
			print("\tDEBUG :: " , centralIso)
			isoOut = IsochroneAlgorithm(routetemp[-1],centralIso,model)
			if(type(isoOut)==list):
				routetemp += isoOut
			centralIso.t = routetemp[-1].t + timeToPoint(routetemp[-1],centralIso,model)
			routetemp.append(centralIso)
			isoOut = IsochroneAlgorithm(routetemp[-1],endPoint,model)
			if(type(isoOut)==list):
				routetemp += isoOut
			endPoint.t = routetemp[-1].t + timeToPoint(routetemp[-1],endPoint,model)
			routetemp.append(endPoint)
			print("New Path with " , routetemp[-1].t , " time")

			X[indice, 0] = copy.deepcopy(routetemp)
			indice+=1




	
	

#creation du problme
problem = RoutingProblem(model)
#
#	INITIALISATION DE L'ALGORITHME GENETIQUE
#			
#
#termination = get_termination("time", "00:05:00")

algorithm = NSGA2(
	pop_size=pop_size,
	sampling=X,
	mutation=MyMutation(model),
	crossover=MyCrossover(),
	eliminate_duplicates=False#MyDuplicateElimination()
)


"""
algorithm = SMSEMOA(
	pop_size=int(params[11]),
	sampling=X,
	mutation=MyMutation(model),
	crossover=MyCrossover(),
	eliminate_duplicates=False#MyDuplicateElimination()
)
"""

"""
ref_dirs = get_reference_directions("uniform" , 2 , n_partitions=20)
algorithm = MOEAD(
	ref_dirs=ref_dirs,
	sampling=X,
	crossover=MyCrossover(),
	mutation=MyMutation(model),
	n_neighbors=10,
	prob_neighbor_mating=0.9,
)
"""


#
#	LANCEMENT DU PROBLEME DE MINIMISATION
#			
#
res = minimize(
	problem, 
	algorithm, 
	#termination,
	('n_gen', int(params[10])), 
	save_history=False,
	return_least_infeasible=True,
	verbose = True
)

# Affichage de la solution optimale
print("Ensemble des solutions et de ses valeurs objectifs (temps , stress)")
print("Valeur de la fonction objectif pour la meilleure solution :", res.F)

if str(params[18]) == "n":
	print("===========\nValeur de référence : ")
	temps_iso , stress_iso = evaluateOneChrom( sampling_isochrone_init , model)
	temps_dir , stress_dir = evaluateOneChrom( sampling_routeDirecte , model)

	print(" temps ligne droite : " , temps_dir , " " , stress_dir)
	print(" temps sol iso init : " , temps_iso , " " , stress_iso)

evaluation_matrix = np.array(res.F)
'''
if len(res.X) == 1:
	print("===========\nAucune sélection ! : ")
	p , i = prepareSolForSim( res.X[0][0] , model)
	res.X[0][0] = np.insert(res.X[0][0] , i+1 , p)
	writeSol("outNSAGIIrout.out" , res.X[0][0]  , 0.0)
	#writeSol("outSMSEMOArout.out" , res.X[0][0]  )
else:
	print("===========\nSélection par TOPSIS : ")
	from topsis import Topsis
	import numpy as np

	

	weights = [ float(params[12].split("|")[0]), float(params[12].split("|")[1]) ]
	print("weights : " , weights)
	
	#if higher value is preferred - True
	#if lower value is preferred - False
	
	criterias = np.array([False, False])

	t = Topsis(evaluation_matrix, weights, criterias)
	t.calc()
	print("rank_to_best_similarity\t", t.rank_to_best_similarity())

	GA_TOPSISSolution = copy.deepcopy(res.X[t.rank_to_best_similarity()[0]-1][0])

	p , i = prepareSolForSim( GA_TOPSISSolution , model)
	GA_TOPSISSolution = np.insert(GA_TOPSISSolution , i+1 , p)
	writeSolanalysis("outGA.out" , GA_TOPSISSolution , 0.0)
'''

end_time = time.time()
elapsed_time = end_time - start_time
print("Elapsed time : " , elapsed_time)
with open(params[25]+"/elapsedTime", "w") as fichier:
	fichier.write(str(elapsed_time))

# Write NSGA-II solutions with robustness (using res.F which already contains all 3 objectives)

print(f"Ecriture des solutions NSGA-II ({len(res.X)} fichiers)...", flush=True)
for i in range(len(res.X)):
	if i % max(1, len(res.X) // 10) == 0:
		print(f"  -> solution {i+1}/{len(res.X)}", flush=True)
	robustesse_sol = res.F[i][2]  # Extract robustness from 3rd objective
	writeSolanalysis(params[26]+"/routing_NSGAII_"+str(i) , res.X[i][0] , 0.0, robustesse_sol)

import matplotlib.pyplot as plt

# Extract coordinates from res.F (already contains all 3 objectives: times, stress, robustness)
x_coords = [point[0] for point in res.F]  # Temps
y_coords = [point[1] for point in res.F]  # Stress
z_coords = [point[2] for point in res.F]  # Robustesse

# Create 3D scatter plot
from mpl_toolkits.mplot3d import Axes3D
fig = plt.figure(figsize=(12, 8))
ax = fig.add_subplot(111, projection='3d')

# Plot NSGA-II solutions
ax.scatter(x_coords, y_coords, z_coords, color='red', s=50, label='NSGA-II', alpha=0.7)

iso_metrics = None

# Plot ISO point if available
if str(params[18]) == "n":
	iso_metrics = evaluateOneChrom(sampling_isochrone_init, model)
	ax.scatter(iso_metrics[0], iso_metrics[1], iso_metrics[2], color='blue', s=100, label='ISO', marker='s')

# Set labels and title
ax.set_xlabel('Temps (h)')
ax.set_ylabel('Stress')
ax.set_zlabel('Robustesse')
ax.set_title('Front Pareto 3D: Temps vs Stress vs Robustesse')

# Add legend and grid
ax.legend()
ax.grid(True)

# Save figure
plt.savefig(params[25]+"/paretoFront.png", dpi=100, bbox_inches='tight')
plt.close()

# Automatic generation of additional Pareto plots (2D projections + numbering) for setNAMOA outputs
try:
	route_names = [f"routing_NSGAII_{i}" for i in range(len(res.X))]
	# params[25] is the case folder (res) according to params.dat
	out_dir = params[25]
	# call helper from genetic if available
	if 'auto_generate_pareto_plots_from_arrays' in globals():
		auto_generate_pareto_plots_from_arrays(x_coords, y_coords, z_coords, route_names=route_names, out_dir=out_dir)
except Exception:
	pass

# ===== Création du Front Pareto 3D interactif HTML avec Plotly =====
try:
	import plotly.graph_objects as go
	
	fig_plotly = go.Figure()
	
	# Ajouter les solutions NSGA-II
	fig_plotly.add_trace(go.Scatter3d(
		x=x_coords,
		y=y_coords,
		z=z_coords,
		mode='markers',
		marker=dict(
			size=6,
			color='red',
			opacity=0.7,
			symbol='circle'
		),
		text=[f"Temps: {x:.1f}h<br>Stress: {y:.1f}<br>Robustesse: {z:.3f}" 
			  for x, y, z in zip(x_coords, y_coords, z_coords)],
		hovertemplate='<b>Solution NSGA-II</b><br>%{text}<extra></extra>',
		name='Solutions NSGA-II'
	))
	
	# Ajouter la solution ISO si disponible

	if iso_metrics is not None:
		temps_iso, stress_iso, robustesse_iso = iso_metrics
		fig_plotly.add_trace(go.Scatter3d(
			x=[temps_iso],
			y=[stress_iso],
			z=[robustesse_iso],
			mode='markers',
			marker=dict(
				size=10,
				color='blue',
				symbol='square',
				opacity=0.8
			),
			text=f"Temps: {temps_iso:.1f}h<br>Stress: {stress_iso:.1f}<br>Robustesse: {robustesse_iso:.3f}",
			hovertemplate='<b>Solution ISO</b><br>%{text}<extra></extra>',
			name='Solution ISO'
		))
	
	# Configurer le layout
	fig_plotly.update_layout(
		title='Front Pareto 3D Interactif: Temps vs Stress vs Robustesse',
		scene=dict(
			xaxis=dict(title='Temps (h)', backgroundcolor="rgb(230, 230,230)", gridcolor="white", showbackground=True),
			yaxis=dict(title='Stress', backgroundcolor="rgb(230, 230,230)", gridcolor="white", showbackground=True),
			zaxis=dict(title='Robustesse', backgroundcolor="rgb(230, 230,230)", gridcolor="white", showbackground=True)
		),
		width=1200,
		height=800,
		showlegend=True,
		hovermode='closest',
		template='plotly_white'
	)
	
	# Sauvegarder en HTML
	html_output_path = params[25]+"/paretoFront_3d_interactif.html"
	fig_plotly.write_html(html_output_path)
	print(f"\nFichier HTML interactif généré: {html_output_path}")
	
except ImportError:
	print("\nAttention: Plotly n'est pas installé. Pour générer le fichier HTML interactif, installez-le avec:")
	print("pip install plotly")
except Exception as e:
	print(f"\nErreur lors de la génération du fichier HTML interactif: {e}")













exit()
print("\n\n\n\n\n===========================\nAFFICHAGE DES SOLUTIONS\n===========================\n\n")
for i in range(len(res.X)):
	printSol(res.X[i][0],0.0)
exit()

print("\n\n\n\n\n===========================\nECRITURE DES SOLUTIONS\n===========================\n\n")
for i in range(len(res.X)):
	writeSolAsKML("out/solution_" +str(i)+".kml" , res.X[i][0])