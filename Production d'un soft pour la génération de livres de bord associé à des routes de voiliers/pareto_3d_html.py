"""
Script pour générer un fichier HTML interactif 3D du Front Pareto
Utilise Plotly pour créer un graphique 3D interactif : Temps vs Stress vs Robustesse
"""

import plotly.graph_objects as go
import numpy as np
import os
import sys

def load_pareto_data(folder_path):
	"""
	Charge les données du front Pareto à partir des fichiers routing_NSGAII_*
	Retourne : listes de (temps, stress, robustesse)
	"""
	times = []
	stresses = []
	robustnesses = []
	
	# Lister tous les fichiers de solutions
	files = [f for f in os.listdir(folder_path) if f.startswith('routing_NSGAII_')]
	files.sort(key=lambda x: int(x.split('_')[-1]))
	
	for filename in files:
		filepath = os.path.join(folder_path, filename)
		try:
			with open(filepath, 'r') as f:
				lines = f.readlines()
				if len(lines) > 0:
					# Lire la dernière ligne pour récupérer les données finales
					last_line = lines[-1].strip()
					values = last_line.split()
					# Format: lat lon t robustesse
					if len(values) >= 4:
						time_val = float(values[2])
						robustesse_val = float(values[3])
						times.append(time_val)
						robustnesses.append(robustesse_val)
		except Exception as e:
			print(f"Erreur lors de la lecture de {filename}: {e}")
	
	# Charger les données de stress depuis les fichiers F du résultat NSGA-II
	# (normalement stockés après l'exécution de main.py)
	return times, stresses, robustnesses

def create_3d_pareto_html(x_coords, y_coords, z_coords, output_file, 
						  iso_data=None, direct_route_data=None):
	"""
	Crée un fichier HTML avec un graphique 3D interactif Plotly
	
	Parameters:
	- x_coords: liste des temps
	- y_coords: liste des stress
	- z_coords: liste des robustesses
	- output_file: chemin du fichier HTML de sortie
	- iso_data: tuple (temps, stress, robustesse) pour la solution ISO
	- direct_route_data: tuple (temps, stress, robustesse) pour la route directe
	"""
	
	fig = go.Figure()
	
	# Ajouter les solutions NSGA-II
	fig.add_trace(go.Scatter3d(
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
	if iso_data:
		fig.add_trace(go.Scatter3d(
			x=[iso_data[0]],
			y=[iso_data[1]],
			z=[iso_data[2]],
			mode='markers',
			marker=dict(
				size=10,
				color='blue',
				symbol='square',
				opacity=0.8
			),
			text=f"Temps: {iso_data[0]:.1f}h<br>Stress: {iso_data[1]:.1f}<br>Robustesse: {iso_data[2]:.3f}",
			hovertemplate='<b>Solution ISO</b><br>%{text}<extra></extra>',
			name='Solution ISO'
		))
	
	# Ajouter la route directe si disponible
	if direct_route_data:
		fig.add_trace(go.Scatter3d(
			x=[direct_route_data[0]],
			y=[direct_route_data[1]],
			z=[direct_route_data[2]],
			mode='markers',
			marker=dict(
				size=10,
				color='green',
				symbol='diamond',
				opacity=0.8
			),
			text=f"Temps: {direct_route_data[0]:.1f}h<br>Stress: {direct_route_data[1]:.1f}<br>Robustesse: {direct_route_data[2]:.3f}",
			hovertemplate='<b>Route Directe</b><br>%{text}<extra></extra>',
			name='Route Directe'
		))
	
	# Configurer le layout
	fig.update_layout(
		title='Front Pareto 3D: Temps vs Stress vs Robustesse',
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
	fig.write_html(output_file)
	print(f"Fichier HTML généré: {output_file}")

def main():
	"""
	Fonction principale pour générer le HTML
	Usage: python pareto_3d_html.py <dossier_résultats> <fichier_output.html>
	"""
	
	if len(sys.argv) < 2:
		print("Usage: python pareto_3d_html.py <result_folder> [output_file.html]")
		print("Exemple: python pareto_3d_html.py ./res pareto_front_3d.html")
		sys.exit(1)
	
	result_folder = sys.argv[1]
	output_file = sys.argv[2] if len(sys.argv) > 2 else os.path.join(result_folder, 'pareto_front_3d.html')
	
	if not os.path.exists(result_folder):
		print(f"Erreur: le dossier {result_folder} n'existe pas")
		sys.exit(1)
	
	# Charger les données
	times, stresses, robustnesses = load_pareto_data(result_folder)
	
	if len(times) == 0:
		print("Aucune donnée du front Pareto trouvée")
		sys.exit(1)
	
	print(f"Données chargées: {len(times)} solutions")
	
	# Générer le HTML
	create_3d_pareto_html(times, stresses, robustnesses, output_file)

if __name__ == "__main__":
	main()
