def printSol(sol):
	print("Nouvelle Sol : \n=====================")
	for i in range(len(sol)):
		print(sol[i])

	print("\n\n\n")







def writeSolAsKML(file , sol):
	entete_kml = '''<?xml version="1.0" encoding="UTF-8"?>
	<kml xmlns="http://www.opengis.net/kml/2.2">
	<Document>
	<name>Coordonnees</name>\n'''

	fin_kml = '''</Document>\n</kml>'''

	# Générer la balise KML pour la ligne
	balise_ligne_kml = '<Placemark>\n<name>Ma Ligne</name>\n<LineString>\n<coordinates>\n'
	for p in sol:
		balise_ligne_kml += f'{p.Py_lon},{p.Px_lat},0\n'
	balise_ligne_kml += '''</coordinates>\n</LineString>\n</Placemark>\n'''

	contenu_kml = entete_kml + balise_ligne_kml + fin_kml

	# Écriture du contenu dans le fichier de sortie
	with open(file, 'w') as file:
		file.write(contenu_kml)
	print(f"Le fichier KML '{file}' a été généré avec succès.")








def writeSol(file , sol):
	with open(file, 'w') as file:
		for p in sol[1:]:
			stra = str(p.Px_lat) + " " + str(p.Py_lon) + " " + str(p.awa) + " " + str(p.t) + " " + str(p.time2dest) + "\n"
			file.write(stra)



def writeSolanalysis(file , sol):
	with open(file, 'w') as file:
		for p in sol[1:]:
			stra = str(p.Px_lat) + " " + str(p.Py_lon) + " " + str(p.t) + "\n"
			file.write(stra)
