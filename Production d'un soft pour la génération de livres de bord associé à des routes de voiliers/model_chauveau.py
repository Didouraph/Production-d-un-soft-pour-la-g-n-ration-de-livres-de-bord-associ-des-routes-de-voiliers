import time
import copy
import sys 

from model_robuste import *

from global_land_mask import globe

# Triplets
#	[ Points (Obj1 , Obj2) , (EstiObj1 , EstiObj2) ]
#	associé à un prédécesseur pour former la route
#	le nombre d'objectifs peut varier mais doit être
#	répercuté sur le reste du code
class triplet:
	def __init__(self, p):
		self.p = p
		self.cost = (0.0, 0.0)
		self.esti = (0.0, 0.0)
		self.prev = None
		self.descendant = []
		self.pawa = 0.0

	def __str__(self):
		return "Triplet : " + str(self.p.Px_lat) + " " + str(self.p.Py_lon) + " Cost : " + str(self.cost) + " Esti : " + str(self.esti)

	def kmlNameOut(self,GRIBDECALAGETEMPS):
		return str(self.cost[0]-GRIBDECALAGETEMPS) + "_" + str(self.cost[1])


	# Estimation du coût / objectif pour atteindre
	# endPoint. 
	# L'estimation est optimiste et ne reflète pas
	# la réalité
	# (sert pour les filtrages)
	def CalcOptimisticCost(self,model):
		obj1 = computeTime2destOptimiste(model,self.p) + self.cost[0]
		#print("  " , distanceToPoint(self.p , model.end_point), "   " , self.p ,end='\r')
		obj2 = getStress(self.p, model.end_point, model, self.pawa)[0] + self.cost[1]
		self.esti = (obj1 , obj2)

	# Calcul les coûts d'un triplet par rapport à son
	# prédecesseur
	def CalcCost(self,model):
		obj1 = timeToPoint(self.prev.p,self.p,model) + self.prev.cost[0]
		tempStress , self.pawa , _ = getStress(self.prev.p,self.p , model , self.prev.pawa)
		obj2 = tempStress + self.prev.cost[1]
		self.cost = (obj1 , obj2)

	#Retourne un ensemble de triplets autour d'un triplet d'origine
	def successors(self,model):
		listeSuccessors = []
		if model.voisinage == 8:
			#Dimensions (recherche des 8 points autour du triplet)
			dim_B = -1
			dim_H = 1
			dim_G = -1
			dim_D = 1
		elif model.voisinage == 16:
			#Dimensions (recherche des 16 points autour du triplet)
			dim_B = -2
			dim_H = 2
			dim_G = -2
			dim_D = 2
		elif model.voisinage == 32:
			#Dimensions (recherche des 32 points autour du triplet)
			dim_B = -3
			dim_H = 3
			dim_G = -3
			dim_D = 3
		elif model.voisinage == 48:
			#Dimensions (recherche des 48 points autour du triplet)
			dim_B = -4
			dim_H = 4
			dim_G = -4
			dim_D = 4
		elif model.voisinage == 64:
			#Dimensions (recherche des 48 points autour du triplet)
			dim_B = -5
			dim_H = 5
			dim_G = -5
			dim_D = 5
		if model.voisinage >= 64:
			#observer si le triplet est dans les limites du fichier GRIB
			if self.p.Px_lat + dim_G * model.weather.WeatherIncrement_xLat < model.weather.WeatherFirstLat:
				dim_G = -4
			if self.p.Px_lat + dim_D * model.weather.WeatherIncrement_xLat > model.weather.WeatherFirstLat+model.weather.WeatherIncrement_xLat*model.weather.WeatherNbX:
				dim_D = 4
			if self.p.Py_lon + dim_B * model.weather.WeatherIncrement_yLon < model.weather.WeatherFirstLon:
				dim_B = -4
			if self.p.Py_lon + dim_H * model.weather.WeatherIncrement_yLon > model.weather.WeatherFirstLon+model.weather.WeatherIncrement_yLon*model.weather.WeatherNbY:
				dim_H = 4
		if model.voisinage >= 48:
			#observer si le triplet est dans les limites du fichier GRIB
			if self.p.Px_lat + dim_G * model.weather.WeatherIncrement_xLat < model.weather.WeatherFirstLat:
				dim_G = -3
			if self.p.Px_lat + dim_D * model.weather.WeatherIncrement_xLat > model.weather.WeatherFirstLat+model.weather.WeatherIncrement_xLat*model.weather.WeatherNbX:
				dim_D = 3
			if self.p.Py_lon + dim_B * model.weather.WeatherIncrement_yLon < model.weather.WeatherFirstLon:
				dim_B = -3
			if self.p.Py_lon + dim_H * model.weather.WeatherIncrement_yLon > model.weather.WeatherFirstLon+model.weather.WeatherIncrement_yLon*model.weather.WeatherNbY:
				dim_H = 3
		if model.voisinage >= 32:
			#observer si le triplet est dans les limites du fichier GRIB
			if self.p.Px_lat + dim_G * model.weather.WeatherIncrement_xLat < model.weather.WeatherFirstLat:
				dim_G = -2
			if self.p.Px_lat + dim_D * model.weather.WeatherIncrement_xLat > model.weather.WeatherFirstLat+model.weather.WeatherIncrement_xLat*model.weather.WeatherNbX:
				dim_D = 2
			if self.p.Py_lon + dim_B * model.weather.WeatherIncrement_yLon < model.weather.WeatherFirstLon:
				dim_B = -2
			if self.p.Py_lon + dim_H * model.weather.WeatherIncrement_yLon > model.weather.WeatherFirstLon+model.weather.WeatherIncrement_yLon*model.weather.WeatherNbY:
				dim_H = 2
		if model.voisinage >= 16:
			#observer si le triplet est dans les limites du fichier GRIB
			if self.p.Px_lat + dim_G * model.weather.WeatherIncrement_xLat < model.weather.WeatherFirstLat:
				dim_G = -1
			if self.p.Px_lat + dim_D * model.weather.WeatherIncrement_xLat > model.weather.WeatherFirstLat+model.weather.WeatherIncrement_xLat*model.weather.WeatherNbX:
				dim_D = 1
			if self.p.Py_lon + dim_B * model.weather.WeatherIncrement_yLon < model.weather.WeatherFirstLon:
				dim_B = -1
			if self.p.Py_lon + dim_H * model.weather.WeatherIncrement_yLon > model.weather.WeatherFirstLon+model.weather.WeatherIncrement_yLon*model.weather.WeatherNbY:
				dim_H = 1
		if model.voisinage >= 8:
			#observer si le triplet est dans les limites du fichier GRIB
			if self.p.Px_lat + dim_G * model.weather.WeatherIncrement_xLat < model.weather.WeatherFirstLat:
				dim_G = 0
			if self.p.Px_lat + dim_D * model.weather.WeatherIncrement_xLat > model.weather.WeatherFirstLat+model.weather.WeatherIncrement_xLat*model.weather.WeatherNbX:
				dim_D = 0
			if self.p.Py_lon + dim_B * model.weather.WeatherIncrement_yLon < model.weather.WeatherFirstLon:
				dim_B = 0
			if self.p.Py_lon + dim_H * model.weather.WeatherIncrement_yLon > model.weather.WeatherFirstLon+model.weather.WeatherIncrement_yLon*model.weather.WeatherNbY:
				dim_H = 0

		for i in range(dim_G,dim_D+1):
			for j in range(dim_B,dim_H+1):
				if abs(i) == 1 or abs(j) == 1 or (abs(i)+abs(j))%2 == 1:
					temp_p = Point()
					temp_p.Px_lat = self.p.Px_lat + i * model.weather.WeatherIncrement_xLat * model.reductiontaille
					temp_p.Py_lon = self.p.Py_lon + j * model.weather.WeatherIncrement_yLon * model.reductiontaille
					while temp_p.Px_lat < -180:
						temp_p.Px_lat+=360
					while temp_p.Px_lat > 180:
						temp_p.Px_lat-=360
					while temp_p.Py_lon < -180:
						temp_p.Py_lon+=360
					while temp_p.Py_lon > 180:
						temp_p.Py_lon-=360
					if not globe.is_land(temp_p.Px_lat, temp_p.Py_lon):
						temp = triplet(temp_p)
						temp.prev = self
						listeSuccessors.append(temp)
		self.descendant = listeSuccessors
		#print("  " , len(listeSuccessors) , "      ")
		return listeSuccessors


	# Vérifie si la route de prédecesseurs est déjà passé par ce point
	def isNew(self):
		if self.prev == None:
			return True
		listePrev = []
		temp = self
		while temp.prev != None:
			temp = temp.prev
			listePrev.append(temp.p)
		for i in listePrev:
			if self.p.Px_lat == i.Px_lat and self.p.Py_lon == i.Py_lon:
				return False
		return True




def GPStoCOORDS(xLat,yLon,model):
	return (xLat-model.weather.WeatherFirstLat)/model.weather.WeatherIncrement_xLat , (yLon-model.weather.WeatherFirstLon)/model.weather.WeatherIncrement_yLon








#fonction de filtering 1
#	on cherche à supprimer tout les triplet dans OPEN
#	dont les estimations opitmiste sont dominé par
#	un ou plusieurs triplet dans COST
#
def filtering1(OPEN,CLOSED,COST):
	for j in COST:
		for i in OPEN:
			if i['data'].esti[0] > j.cost[0] and i['data'].esti[1] > j.cost[1]:
				clearDependance(OPEN,CLOSED,i['data'],"     ")
		


def filtered(COST,j): 
	for i in COST:
		if j.esti[0] > i.cost[0] and j.esti[1] > i.cost[1]:
			return True
	return False



def dominated(OPEN , CLOSED , triplet , model):
	#Nettoyage dans la liste OPEN
	for i in OPEN.extract_by_coords(triplet.p.Px_lat,triplet.p.Py_lon):
		if triplet.p == i['data'].p and triplet.prev.p == i['data'].prev.p :
			if i['data'].cost[0] < triplet.cost[0] and i['data'].cost[1] < triplet.cost[1] :
				#print("\t\tDominated by OPEN")
				return True
			elif i['data'].cost[0] > triplet.cost[0] and i['data'].cost[1] > triplet.cost[1] :
				clearDependance(OPEN,CLOSED,i['data'],"     ")

	#Nettoyage dans la liste CLOSED
	for i in CLOSED.extract_by_coords(triplet.p.Px_lat,triplet.p.Py_lon):
		if triplet.p == i['data'].p and i['data'].prev != None and triplet.prev.p == i['data'].prev.p :
			if i['data'].cost[0] < triplet.cost[0] and i['data'].cost[1] < triplet.cost[1] :
				#print("\t\tDominated by CLOSED")
				return True
			elif i['data'].cost[0] > triplet.cost[0] and i['data'].cost[1] > triplet.cost[1] :
				clearDependance(OPEN,CLOSED,i['data'],"     ")

	return False



def clearDependance(OPEN , CLOSED , element , debug):
	if len(element.descendant) > 0:
		for i in element.descendant:
			clearDependance(OPEN,CLOSED,i,str(debug + "     "))
		#print(debug , "clear open " , len(OPEN) , "                        ")
	OPEN.remove_by_data(element)
	CLOSED.remove_by_data(element)



#fonction A star (A*)
#	
#
def Astar(triplet_A, triplet_B, model):
	triplet_A.successors(model)
	if triplet_A.p.Px_lat == triplet_B.p.Px_lat and triplet_A.p.Py_lon == triplet_B.p.Py_lon:
		return None
	for i in triplet_A.descendant:
		if i.p.Px_lat == triplet_B.p.Px_lat and i.p.Py_lon == triplet_B.p.Py_lon:
			return None

	triplet_liste = []
	triplet_liste.append(triplet_A)

	end = False
	while not end:
		liste_successors = triplet_liste[-1].successors(model)

		bestDistance = 999999999.0
		indice = -1
		
		for i in range(len(liste_successors)):
			alreadyVisited = False
			for j in range(len(triplet_liste)):
				if liste_successors[i].p.Px_lat == triplet_liste[j].p.Px_lat and liste_successors[i].p.Py_lon == triplet_liste[j].p.Py_lon :
					alreadyVisited = True
			distanceTemp = distanceToPoint(liste_successors[i].p,triplet_B.p)
			if not alreadyVisited and distanceTemp < bestDistance:
				indice = i
				bestDistance = distanceTemp

		if indice == -1:
			temp = liste_successors.pop
			liste_successors.insert(0,temp)

		triplet_liste.append(liste_successors[indice])
		#print("debug ; " , liste_successors[indice].p.Px_lat , " " , liste_successors[indice].p.Py_lon , "            " , triplet_A.p.Px_lat , " " , triplet_A.p.Py_lon , " -- " , triplet_B.p.Px_lat , " " , triplet_B.p.Py_lon)
		if triplet_liste[-1].p.Px_lat == triplet_B.p.Px_lat and triplet_liste[-1].p.Py_lon == triplet_B.p.Py_lon:
			end = True

	triplet_liste.pop()
	triplet_liste.pop(0)
	return triplet_liste










def convertedPointOnGraph(conversionTab,pointToConvert):
	distance_minimale = float('inf')
	for i in range(len(conversionTab)):
		for j in range(len(conversionTab[i])):
			temp = Point()
			temp.Px_lat = conversionTab[i][j][0]
			temp.Py_lon = conversionTab[i][j][1]
			distance = distanceToPoint(pointToConvert, temp)
			if distance < distance_minimale:
				distance_minimale = distance
				closestPoint = temp
	return closestPoint



# -------------------------------------------------------
#				Fonction d'évaluation
#
def evaluateOneChrom(sol , model,PATH):
	repairSol(sol,model)
	Stress = 0.0
	pawa = 0.0
	for j in range(len(sol) -1):
		#on ne parcours pas deux points équivalent
		if sol[j] == sol[j+1]:
			continue
		stressTemp = getStress(sol[j] , sol[j+1] , model, pawa,PATH)[0]
		pawa = sol[j].awa
		#print("pawa: " , pawa)
		Stress += stressTemp
	return sol[len(sol) -1].t , Stress #, tackk , jibee






# ==========================================================
#
#	  SOLUTION REPARATION
#
#
# ==========================================================
def repairSol(sol,model):
	sol_temp = []
	for i in range(1,len(sol)):

		angle = dirToPoint(sol[i-1], sol[i])
		speed , win2point = model.getBoatSpeed(sol[i-1],angle)
		'''
		if speed < 0.2:
			angle += random.choice([-45, 45])
			newPoint = Point()
			newPoint.Px_lat , newPoint.Py_lon = arrivalPoint(sol[i-1] , angle , distanceToPoint(sol[i-1],sol[i]) / math.sqrt(2) )
			newPoint.t = sol[i-1].t + timeToPoint(sol[i-1] , newPoint , model)
			sol_temp.append(newPoint)
			sol[i].t = newPoint.t + timeToPoint(newPoint , sol[i] , model)
		else:
			sol[i].t = sol[i-1].t + timeToPoint(sol[i-1],sol[i],model)
		'''
		sol[i].awa = model.weather.getweather(sol[i])[0]
	
		sol_temp.append(sol[i])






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


def getStress(xyinit,xyend, model, pawa,PATH):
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
		stress1 = getStressSub(xyinit,newPoint,model,xyinit.awa,d,angle,speed,win2point,PATH)
		return (stress1[0] + getStress(newPoint,xyend,model,xyinit.awa,PATH)[0]), 0, 0
	else:
		return getStressSub(xyinit,xyend,model,pawa,d,angle,speed,win2point,PATH)

def getStressSub(xyinit, xyend, model, pawa,dst,boatDir,boatSpeed,win2boatAngle,PATH):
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
	with open(PATH, "a") as fichier:
		fichier.write("\n\n===================="+ "\n")
		fichier.write("Pour un stress de : " + str(tStress)+ "\n")
		fichier.write("position start : " + str(xyinit.Px_lat) + " " + str(xyinit.Py_lon)+ "\n")
		fichier.write("position end   : " + str(xyend.Px_lat) + " " + str(xyend.Py_lon)+ "\n")
		fichier.write("windDir : " + str(windDir) + " windForce : " + str(windForce)+ "\n")
		fichier.write("twa : " + str(windDir - boatDir) + "  awa : " + str(awa)+ "\n")
		fichier.write("tws : " + str(windForce) + " aws : " + str(aws)+ "\n")
		fichier.write("boatSpeed : " + str(boatSpeed) + " boatDir : " + str(boatDir)+ "\n")
		fichier.write("Stress : " + str(tStress)+ "\n")
		fichier.write("Temps : " + str(xyinit.t)+ "\n")

	return tStress , nb_tack , nb_jibe
