import argparse
import csv
import math
import os
import subprocess
import sys
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

try:
    import plotly.graph_objects as go
except ImportError:
    go = None

from indicateur_robustesse import (
    Waypoint,
    compute_route_robustness,
    list_reference_and_ensembles,
    load_route_points,
    normalize_datetime_str,
    open_grib_dataset,
    parse_params_file,
    resolve_relative_path,
    weather_at_waypoint,
)
from model_robuste import Point, Polar, interpolation_lineaire, dirToPoint, distanceToPoint
from model_chauveau import getStressSub
from datetime import datetime


def get_preferred_python_executable() -> str:
    """Retourne l'executable Python du venv du projet si present, sinon l'executable courant."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(script_dir, ".venv312", "Scripts", "python.exe"),
        os.path.join(script_dir, ".venv", "Scripts", "python.exe"),
    ]

    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate

    return sys.executable


def maybe_reexec_with_preferred_python() -> None:
    """Relance le script avec le venv local si l'executable courant n'est pas le bon."""
    # Sur Windows, os.execv peut mal gerer certains chemins complexes.
    # On conserve uniquement la selection d'interpreteur dans run_batch_cases.
    return


class WeatherFromDataset:
    """Adaptateur meteo: expose l'API getweather attendue par le modele de stress."""

    def __init__(self, dataset, date_start: datetime):
        """Initialise l'acces meteo a partir d'un dataset GRIB et d'une date de depart."""
        self.dataset = dataset
        self.date_start = date_start

    def getweather(self, p: Point) -> Tuple[float, float]:
        """Retourne (direction_deg, force_kn) au point/temps donne."""
        wp = Waypoint(lat=float(p.Px_lat), lon=float(p.Py_lon), t_hours=float(p.t))
        return weather_at_waypoint(self.dataset, wp, self.date_start)


class FastStressModel:
    """Version allégée du modele pour evaluer rapidement le stress des routes."""

    def __init__(self, polar_path: str, ref_dataset, date_start: datetime, ptime: float):
        """Charge la polaire et connecte la meteo de reference."""
        self.polar = Polar()
        self.polar.readPolar(polar_path)
        self.weather = WeatherFromDataset(ref_dataset, date_start)
        self.ptime = ptime

    def getBoatSpeed(self, p: Point, boatDir: float) -> Tuple[float, float]:
        """Interpole la vitesse bateau via polaire et renvoie aussi l'angle vent-bateau."""
        wind = self.weather.getweather(p)

        indiceForce = min(self.polar.dictionary, key=lambda alpha: abs(alpha - wind[1]))

        dictioForce1 = self.polar.dictionary[indiceForce]
        listeKeyF = list(self.polar.dictionary.keys())

        if indiceForce > wind[1]:
            indiceForce2 = listeKeyF[listeKeyF.index(indiceForce) - 1]
        else:
            if indiceForce == max(listeKeyF):
                indiceForce2 = indiceForce
            else:
                indiceForce2 = listeKeyF[listeKeyF.index(indiceForce) + 1]

        dictioForce2 = self.polar.dictionary[indiceForce2]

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
        listeKeyA = list(dictioForce1.keys())

        if indiceAngle > win2boatAngle:
            vitesse_F1_Angle2 = dictioForce1[listeKeyA[listeKeyA.index(indiceAngle) - 1]]
            vitesse_F2_Angle2 = dictioForce2[listeKeyA[listeKeyA.index(indiceAngle) - 1]]
        elif indiceAngle < win2boatAngle:
            vitesse_F1_Angle2 = dictioForce1[listeKeyA[listeKeyA.index(indiceAngle) + 1]]
            vitesse_F2_Angle2 = dictioForce2[listeKeyA[listeKeyA.index(indiceAngle) + 1]]
        else:
            vitesse_F1_Angle2 = dictioForce1[listeKeyA[listeKeyA.index(indiceAngle)]]
            vitesse_F2_Angle2 = dictioForce2[listeKeyA[listeKeyA.index(indiceAngle)]]

        if indiceAngle > win2boatAngle:
            vitesse_F1 = interpolation_lineaire(
                win2boatAngle,
                listeKeyA[listeKeyA.index(indiceAngle) - 1],
                indiceAngle,
                vitesse_F1_Angle2,
                vitesse_F1_Angle1,
            )
            vitesse_F2 = interpolation_lineaire(
                win2boatAngle,
                listeKeyA[listeKeyA.index(indiceAngle) - 1],
                indiceAngle,
                vitesse_F2_Angle2,
                vitesse_F2_Angle1,
            )
        elif indiceAngle < win2boatAngle:
            vitesse_F1 = interpolation_lineaire(
                win2boatAngle,
                indiceAngle,
                listeKeyA[listeKeyA.index(indiceAngle) + 1],
                vitesse_F1_Angle1,
                vitesse_F1_Angle2,
            )
            vitesse_F2 = interpolation_lineaire(
                win2boatAngle,
                indiceAngle,
                listeKeyA[listeKeyA.index(indiceAngle) + 1],
                vitesse_F2_Angle1,
                vitesse_F2_Angle2,
            )
        else:
            vitesse_F1 = interpolation_lineaire(win2boatAngle, indiceAngle, indiceAngle, vitesse_F1_Angle1, vitesse_F1_Angle2)
            vitesse_F2 = interpolation_lineaire(win2boatAngle, indiceAngle, indiceAngle, vitesse_F2_Angle1, vitesse_F2_Angle2)

        if indiceForce > wind[1]:
            vitesse = interpolation_lineaire(wind[1], indiceForce2, indiceForce, vitesse_F2, vitesse_F1)
        else:
            if indiceForce == max(listeKeyF):
                vitesse = vitesse_F1
            else:
                vitesse = interpolation_lineaire(wind[1], indiceForce, indiceForce2, vitesse_F1, vitesse_F2)

        return float(vitesse), float(win2boatAngle)


def is_dominated(candidate: Tuple[float, float, float], other: Tuple[float, float, float]) -> bool:
    """Teste si `candidate` est dominee par `other` sur les 3 objectifs (minimisation)."""
    return (
        other[0] <= candidate[0]
        and other[1] <= candidate[1]
        and other[2] <= candidate[2]
        and (other[0] < candidate[0] or other[1] < candidate[1] or other[2] < candidate[2])
    )


def compute_pareto_mask(values: List[Tuple[float, float, float]]) -> List[bool]:
    """Calcule le masque booleen du front de Pareto pour une liste de triplets."""
    # True = solution non dominee (appartient au front de Pareto).
    mask = [True] * len(values)
    for i, v_i in enumerate(values):
        for j, v_j in enumerate(values):
            if i != j and is_dominated(v_i, v_j):
                mask[i] = False
                break
    return mask


def is_dominated_2d(candidate: Tuple[float, float], other: Tuple[float, float]) -> bool:
    """Teste si `candidate` est dominee par `other` sur 2 objectifs (minimisation)."""
    return (
        other[0] <= candidate[0]
        and other[1] <= candidate[1]
        and (other[0] < candidate[0] or other[1] < candidate[1])
    )


def compute_pareto_mask_2d(values: List[Tuple[float, float]]) -> List[bool]:
    """Calcule le masque booleen du front de Pareto pour une liste de couples."""
    mask = [True] * len(values)
    for i, v_i in enumerate(values):
        for j, v_j in enumerate(values):
            if i != j and is_dominated_2d(v_i, v_j):
                mask[i] = False
                break
    return mask


def compute_2d_hypervolume(points: List[Tuple[float, float]], ref_point: Tuple[float, float]) -> float:
    """Calcule l'hypervolume exact d'un front 2D (minimisation) par balayage.

    Le domaine domine par chaque point est l'ellipse rectangulaire [t, ref_t] x [stress, ref_s].
    On integre l'enveloppe inférieure de stress sur l'axe des temps.
    """
    if not points:
        return 0.0

    ordered = sorted(points, key=lambda item: (item[0], item[1]))
    ref_t, ref_s = float(ref_point[0]), float(ref_point[1])

    hv = 0.0
    best_stress = ref_s
    prev_t = float(ordered[0][0])

    for t_value, stress_value in ordered:
        t_value = float(t_value)
        stress_value = float(stress_value)
        width = max(0.0, t_value - prev_t)
        hv += width * max(0.0, ref_s - best_stress)
        best_stress = min(best_stress, stress_value)
        prev_t = t_value

    hv += max(0.0, ref_t - prev_t) * max(0.0, ref_s - best_stress)
    return float(hv)


def compare_fronts_2d_3d(rows: List[Dict[str, float]], z_metric: str) -> Dict[str, float]:
    """Calcule un resume compare entre le front 2D (temps/stress) et le front 3D."""
    if not rows:
        return {
            "front_2d_count": 0.0,
            "front_3d_count": 0.0,
            "front_overlap_count": 0.0,
            "front_2d_only_count": 0.0,
            "front_3d_only_count": 0.0,
            "front_jaccard": 0.0,
            "front_2d_retained_in_3d": 0.0,
            "front_3d_retained_in_2d": 0.0,
            "mean_z_2d_front": 0.0,
            "mean_z_3d_front": 0.0,
            "median_z_2d_front": 0.0,
            "median_z_3d_front": 0.0,
            "hv_2d_front": 0.0,
            "hv_3d_front_projection": 0.0,
            "hv_gain_ratio": 0.0,
        }

    times = np.array([r["time_h"] for r in rows], dtype=float)
    stress = np.array([r["stress"] for r in rows], dtype=float)
    z_values = np.array([r[z_metric] for r in rows], dtype=float)

    mask_2d = np.array(compute_pareto_mask_2d(list(zip(times.tolist(), stress.tolist()))), dtype=bool)
    mask_3d = np.array(compute_pareto_mask(list(zip(times.tolist(), stress.tolist(), z_values.tolist()))), dtype=bool)

    count_2d = int(mask_2d.sum())
    count_3d = int(mask_3d.sum())
    overlap = int(np.logical_and(mask_2d, mask_3d).sum())
    only_2d = int(np.logical_and(mask_2d, np.logical_not(mask_3d)).sum())
    only_3d = int(np.logical_and(mask_3d, np.logical_not(mask_2d)).sum())
    union = int(np.logical_or(mask_2d, mask_3d).sum())

    front_2d_z = z_values[mask_2d]
    front_3d_z = z_values[mask_3d]

    time_span = float(np.max(times) - np.min(times)) if times.size else 0.0
    stress_span = float(np.max(stress) - np.min(stress)) if stress.size else 0.0
    ref_time = float(np.max(times) + max(0.05 * time_span, 1e-6))
    ref_stress = float(np.max(stress) + max(0.05 * stress_span, 1e-6))

    hv_2d_front = compute_2d_hypervolume(list(zip(times[mask_2d].tolist(), stress[mask_2d].tolist())), (ref_time, ref_stress))
    hv_3d_front_projection = compute_2d_hypervolume(
        list(zip(times[mask_3d].tolist(), stress[mask_3d].tolist())),
        (ref_time, ref_stress),
    )

    return {
        "front_2d_count": float(count_2d),
        "front_3d_count": float(count_3d),
        "front_overlap_count": float(overlap),
        "front_2d_only_count": float(only_2d),
        "front_3d_only_count": float(only_3d),
        "front_jaccard": float(overlap / union) if union > 0 else 0.0,
        "front_2d_retained_in_3d": float(overlap / count_2d) if count_2d > 0 else 0.0,
        "front_3d_retained_in_2d": float(overlap / count_3d) if count_3d > 0 else 0.0,
        "mean_z_2d_front": float(np.mean(front_2d_z)) if front_2d_z.size else 0.0,
        "mean_z_3d_front": float(np.mean(front_3d_z)) if front_3d_z.size else 0.0,
        "median_z_2d_front": float(np.median(front_2d_z)) if front_2d_z.size else 0.0,
        "median_z_3d_front": float(np.median(front_3d_z)) if front_3d_z.size else 0.0,
        "hv_2d_front": float(hv_2d_front),
        "hv_3d_front_projection": float(hv_3d_front_projection),
        "hv_gain_ratio": float(hv_3d_front_projection / hv_2d_front) if hv_2d_front > 0.0 else 0.0,
    }


def update_front_flags(rows: List[Dict[str, float]], z_metric: str) -> Dict[str, float]:
    """Marque chaque solution comme front 2D / 3D et retourne le resume compare."""
    if not rows:
        return compare_fronts_2d_3d(rows, z_metric)

    times = np.array([r["time_h"] for r in rows], dtype=float)
    stress = np.array([r["stress"] for r in rows], dtype=float)
    z_values = np.array([r[z_metric] for r in rows], dtype=float)

    mask_2d = np.array(compute_pareto_mask_2d(list(zip(times.tolist(), stress.tolist()))), dtype=bool)
    mask_3d = np.array(compute_pareto_mask(list(zip(times.tolist(), stress.tolist(), z_values.tolist()))), dtype=bool)

    for idx, row in enumerate(rows):
        row["pareto_front_2d"] = bool(mask_2d[idx])
        row["pareto_front_3d"] = bool(mask_3d[idx])
        row["pareto_front"] = bool(mask_3d[idx])

    return compare_fronts_2d_3d(rows, z_metric)


def waypoint_to_point(wp: Waypoint) -> Point:
    """Convertit un waypoint en objet Point du modele historique."""
    p = Point()
    p.Px_lat = wp.lat
    p.Py_lon = wp.lon
    p.t = wp.t_hours
    p.awa = 0.0
    return p


def evaluate_route_stress_fast(sol_points: List[Point], model: FastStressModel) -> Tuple[float, float]:
    """Evalue rapidement (temps final, stress total) pour une route."""
    if not sol_points:
        return 0.0, 0.0

    for p in sol_points:
        p.awa = model.weather.getweather(p)[0]

    stress_total = 0.0
    pawa = 0.0

    for j in range(len(sol_points) - 1):
        p0 = sol_points[j]
        p1 = sol_points[j + 1]

        if p0 == p1:
            continue

        dst = distanceToPoint(p0, p1)
        if dst < 1e-6:
            continue

        boat_dir = dirToPoint(p0, p1)
        boat_speed, win2boat = model.getBoatSpeed(p0, boat_dir)

        if boat_speed < 0.1:
            boat_speed = 0.1

        stress_segment, _, _ = getStressSub(p0, p1, model, pawa, dst, boat_dir, boat_speed, win2boat, "NUL")
        stress_total += float(stress_segment)
        pawa = p0.awa

    return float(sol_points[-1].t), float(stress_total)


def build_model_from_params(params_path: str, reference_ds) -> Tuple[FastStressModel, datetime]:
    """Construit le modele de stress a partir du params.dat et du GRIB de reference."""
    params = parse_params_file(params_path)
    date_start = datetime.strptime(normalize_datetime_str(params[23]), "%Y-%m-%d %H:%M:%S")

    polar_path = resolve_polar_file_from_params(params_path, params[9])
    model = FastStressModel(str(polar_path), reference_ds, date_start, float(params[5]))

    return model, date_start


def find_routing_files(routes_dir: str) -> List[str]:
    """Liste les fichiers de routes NSGA-II exploitables dans un dossier."""
    out: List[str] = []
    for name in sorted(os.listdir(routes_dir)):
        full = os.path.join(routes_dir, name)
        if not os.path.isfile(full):
            continue
        if not (
            name.startswith("routing_NSGAII_")
            or name.startswith("routing_robustesse_standard_")
        ):
            continue
        if name.endswith(".csv") or name.endswith(".png"):
            continue
        out.append(full)
    return out


def save_results_csv(path: str, rows: List[Dict[str, float]]) -> None:
    """Ecrit les metriques routes et l'appartenance Pareto dans un CSV."""
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "route_file",
                "time_h",
                "stress",
                "robustness_score",
                "mean_score",
                "mean_dir_error_deg",
                "mean_force_error_kn",
                "mean_std_dir_error_deg",
                "mean_std_force_error_kn",
                "std_sum_errors",
                "normalized_std_mean",
                "pareto_front_2d",
                "pareto_front_3d",
                "pareto_front",
            ]
        )
        for row in rows:
            writer.writerow(
                [
                    row["route_file"],
                    row["time_h"],
                    row["stress"],
                    row["robustness_score"],
                    row.get("mean_score", 0.0),
                    row["mean_dir_error_deg"],
                    row["mean_force_error_kn"],
                    row["mean_std_dir_error_deg"],
                    row["mean_std_force_error_kn"],
                    row["std_sum_errors"],
                    row.get("normalized_std_mean", 0.0),
                    int(row.get("pareto_front_2d", False)),
                    int(row.get("pareto_front_3d", row.get("pareto_front", False))),
                    int(row["pareto_front"]),
                ]
            )


def load_results_csv(path: str) -> List[Dict[str, float]]:
    """Charge un CSV de resultats et convertit les types numeriques."""
    rows: List[Dict[str, float]] = []
    with open(path, "r", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        for row in reader:
            rows.append(
                {
                    "route_file": row["route_file"],
                    "time_h": float(row["time_h"]),
                    "stress": float(row["stress"]),
                    "robustness_score": float(row["robustness_score"]),
                    "mean_score": float(row.get("mean_score", 0.0)),
                    "mean_dir_error_deg": float(row.get("mean_dir_error_deg", 0.0)),
                    "mean_force_error_kn": float(row.get("mean_force_error_kn", 0.0)),
                    "mean_std_dir_error_deg": float(row.get("mean_std_dir_error_deg", 0.0)),
                    "mean_std_force_error_kn": float(row.get("mean_std_force_error_kn", 0.0)),
                    "std_sum_errors": float(row.get("std_sum_errors", 0.0)),
                    "normalized_std_mean": float(row.get("normalized_std_mean", 0.0)),
                    "pareto_front_2d": bool(int(row.get("pareto_front_2d", row.get("pareto_front", 0)))),
                    "pareto_front_3d": bool(int(row.get("pareto_front_3d", row.get("pareto_front", 0)))),
                    "pareto_front": bool(int(row["pareto_front"])),
                }
            )
    return rows


def csv_has_columns(path: str, required_columns: List[str]) -> bool:
    """Verifie la presence d'un ensemble de colonnes dans un CSV."""
    with open(path, "r", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        headers = set(reader.fieldnames or [])
    return all(col in headers for col in required_columns)


def normalize_minmax(values: np.ndarray) -> np.ndarray:
    """Applique une normalisation min-max element par element."""
    # Normalisation [0, 1] pour rendre comparables des grandeurs d'unites differentes.
    if values.size == 0:
        return values
    v_min = float(np.min(values))
    v_max = float(np.max(values))
    span = v_max - v_min
    if span <= 1e-12:
        return np.zeros_like(values, dtype=float)
    return (values - v_min) / span


def add_normalized_std_mean(rows: List[Dict[str, float]]) -> None:
    """Ajoute la metrique: somme des std direction/force apres normalisation."""
    if not rows:
        return

    # Ecarts-types direction (deg) et force (kn) calcules au niveau route.
    dir_std = np.array([r["mean_std_dir_error_deg"] for r in rows], dtype=float)
    force_std = np.array([r["mean_std_force_error_kn"] for r in rows], dtype=float)

    # Somme des deux composantes apres normalisation separee.
    dir_std_norm = normalize_minmax(dir_std)
    force_std_norm = normalize_minmax(force_std)
    normalized_sum = dir_std_norm + force_std_norm

    for idx, row in enumerate(rows):
        row["normalized_std_mean"] = float(normalized_sum[idx])


def get_ordered_front_indices(
    times: np.ndarray,
    stress: np.ndarray,
    robust: np.ndarray,
    on_front: np.ndarray,
    front_order: str = "z_desc",
) -> np.ndarray:
    """Ordonne les points du front pour tracer une chaine simple (liaisons consecutives)."""
    front_indices = np.where(on_front)[0]
    if front_indices.size <= 1:
        return front_indices

    # Ordres disponibles pour une lecture visuelle controlee du front.
    if front_order == "z_asc":
        order = np.lexsort((times[front_indices], stress[front_indices], robust[front_indices]))
    elif front_order == "time_asc":
        order = np.lexsort((robust[front_indices], stress[front_indices], times[front_indices]))
    elif front_order == "time_desc":
        order = np.lexsort((robust[front_indices], stress[front_indices], -times[front_indices]))
    else:
        # Defaut: robuste elevee vers robuste faible (haut -> bas sur axe z).
        order = np.lexsort((times[front_indices], stress[front_indices], -robust[front_indices]))

    return front_indices[order]


def z_metric_to_label(z_metric: str) -> str:
    """Associe une cle metrique a un libelle lisible pour les graphes."""
    if z_metric == "normalized_std_mean":
        return "Somme normalisee std vent/angle"
    if z_metric == "std_sum_errors":
        return "Somme ecarts-types vent (deg + kn)"
    return "Robustesse (score)"


def _annotate_points_2d(ax, x_values: np.ndarray, y_values: np.ndarray) -> None:
    for idx, (x_value, y_value) in enumerate(zip(x_values, y_values), start=1):
        ax.annotate(
            str(idx),
            (x_value, y_value),
            textcoords="offset points",
            xytext=(3, 3),
            fontsize=7,
            color="#222222",
            alpha=0.9,
            bbox={"boxstyle": "round,pad=0.08", "fc": "white", "ec": "none", "alpha": 0.55},
        )


def _annotate_points_3d(ax, x_values: np.ndarray, y_values: np.ndarray, z_values: np.ndarray) -> None:
    for idx, (x_value, y_value, z_value) in enumerate(zip(x_values, y_values, z_values), start=1):
        ax.text(x_value, y_value, z_value, str(idx), fontsize=7, color="#222222")


def save_front_comparison_plot(path: str, rows: List[Dict[str, float]], z_metric: str) -> None:
    """Genere une vue 2D comparant le front Pareto 2D et le front Pareto 3D."""
    times = np.array([r["time_h"] for r in rows], dtype=float)
    stress = np.array([r["stress"] for r in rows], dtype=float)
    z_values = np.array([r[z_metric] for r in rows], dtype=float)
    on_front_2d = np.array([bool(r.get("pareto_front_2d", False)) for r in rows], dtype=bool)
    on_front_3d = np.array([bool(r.get("pareto_front_3d", False)) for r in rows], dtype=bool)
    on_both = np.logical_and(on_front_2d, on_front_3d)
    only_2d = np.logical_and(on_front_2d, np.logical_not(on_front_3d))
    only_3d = np.logical_and(on_front_3d, np.logical_not(on_front_2d))

    z_label = z_metric_to_label(z_metric)
    title = f"Comparaison front Pareto 2D / 3D: Temps / Stress / {z_label}"

    fig, ax = plt.subplots(figsize=(11, 8))

    ax.scatter(times, stress, c="#9aa0a6", s=24, alpha=0.45, label="Solutions")
    ax.scatter(times[only_2d], stress[only_2d], c="#2ca02c", s=54, alpha=0.95, edgecolors="black", linewidths=0.5, label=f"Front 2D uniquement (n={int(only_2d.sum())})")
    ax.scatter(times[only_3d], stress[only_3d], c="#ff7f0e", s=54, alpha=0.95, edgecolors="black", linewidths=0.5, label=f"Front 3D uniquement (n={int(only_3d.sum())})")
    ax.scatter(times[on_both], stress[on_both], c="#d62728", s=64, alpha=0.98, edgecolors="black", linewidths=0.7, label=f"Front commun (n={int(on_both.sum())})")

    ordered_front_indices = get_ordered_front_indices(times, stress, z_values, on_front_3d, "z_desc")
    if ordered_front_indices.size >= 2:
        ax.plot(times[ordered_front_indices], stress[ordered_front_indices], color="#8c1d18", linewidth=1.6, alpha=0.9)

    _annotate_points_2d(ax, times, stress)

    ax.set_xlabel("Temps (h)")
    ax.set_ylabel("Stress")
    ax.set_title(title)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")

    mean_z_2d = float(np.mean(z_values[on_front_2d])) if np.any(on_front_2d) else 0.0
    mean_z_3d = float(np.mean(z_values[on_front_3d])) if np.any(on_front_3d) else 0.0
    union = np.logical_or(on_front_2d, on_front_3d)
    jaccard = float(np.logical_and(on_front_2d, on_front_3d).sum() / union.sum()) if union.sum() > 0 else 0.0
    summary = (
        f"Front 2D: {int(on_front_2d.sum())} | Front 3D: {int(on_front_3d.sum())} | "
        f"Jaccard: {jaccard:.2f} | z moyen 2D: {mean_z_2d:.4f} | z moyen 3D: {mean_z_3d:.4f}"
    )
    ax.text(
        0.02,
        0.02,
        summary,
        transform=ax.transAxes,
        fontsize=10,
        va="bottom",
        ha="left",
        bbox={"boxstyle": "round", "fc": "white", "ec": "#cccccc", "alpha": 0.9},
    )

    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def save_front_comparison_html(path: str, rows: List[Dict[str, float]], z_metric: str) -> bool:
    """Genere une comparaison interactive 2D/3D si Plotly est disponible."""
    if go is None:
        return False

    times = np.array([r["time_h"] for r in rows], dtype=float)
    stress = np.array([r["stress"] for r in rows], dtype=float)
    z_values = np.array([r[z_metric] for r in rows], dtype=float)
    on_front_2d = np.array([bool(r.get("pareto_front_2d", False)) for r in rows], dtype=bool)
    on_front_3d = np.array([bool(r.get("pareto_front_3d", False)) for r in rows], dtype=bool)
    on_both = np.logical_and(on_front_2d, on_front_3d)
    only_2d = np.logical_and(on_front_2d, np.logical_not(on_front_3d))
    only_3d = np.logical_and(on_front_3d, np.logical_not(on_front_2d))
    route_names = [str(r["route_file"]) for r in rows]
    z_label = z_metric_to_label(z_metric)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter3d(
            x=times,
            y=stress,
            z=z_values,
            mode="markers",
            marker={"size": 4.5, "color": "#9aa0a6", "opacity": 0.45},
            name="Solutions",
            customdata=np.array(route_names, dtype=object),
            hovertemplate="Route: %{customdata}<br>Temps: %{x:.3f} h<br>Stress: %{y:.3f}<br>" + z_label + ": %{z:.4f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter3d(
            x=times[only_2d],
            y=stress[only_2d],
            z=z_values[only_2d],
            mode="markers",
            marker={"size": 6.5, "color": "#2ca02c", "opacity": 0.95, "line": {"color": "black", "width": 1}},
            name="Front 2D uniquement",
            customdata=np.array(route_names, dtype=object)[only_2d],
            hovertemplate="Route: %{customdata}<br>Temps: %{x:.3f} h<br>Stress: %{y:.3f}<br>" + z_label + ": %{z:.4f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter3d(
            x=times[only_3d],
            y=stress[only_3d],
            z=z_values[only_3d],
            mode="markers",
            marker={"size": 6.5, "color": "#ff7f0e", "opacity": 0.95, "line": {"color": "black", "width": 1}},
            name="Front 3D uniquement",
            customdata=np.array(route_names, dtype=object)[only_3d],
            hovertemplate="Route: %{customdata}<br>Temps: %{x:.3f} h<br>Stress: %{y:.3f}<br>" + z_label + ": %{z:.4f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter3d(
            x=times[on_both],
            y=stress[on_both],
            z=z_values[on_both],
            mode="markers",
            marker={"size": 7.5, "color": "#d62728", "opacity": 0.98, "line": {"color": "black", "width": 1.2}},
            name="Front commun",
            customdata=np.array(route_names, dtype=object)[on_both],
            hovertemplate="Route: %{customdata}<br>Temps: %{x:.3f} h<br>Stress: %{y:.3f}<br>" + z_label + ": %{z:.4f}<extra></extra>",
        )
    )

    fig.update_layout(
        title=f"Comparaison front Pareto 2D / 3D: Temps / Stress / {z_label}",
        scene={
            "xaxis_title": "Temps (h)",
            "yaxis_title": "Stress",
            "zaxis_title": z_label,
        },
        legend={"x": 0.02, "y": 0.98},
        margin={"l": 0, "r": 0, "t": 60, "b": 0},
    )
    fig.write_html(path, include_plotlyjs="cdn", full_html=True)
    return True


def _format_front_summary(summary: Dict[str, float]) -> str:
    """Retourne un resume texte compact de la comparaison front 2D / 3D."""
    return (
        "Comparaison fronts: "
        f"2D={int(summary.get('front_2d_count', 0.0))}, "
        f"3D={int(summary.get('front_3d_count', 0.0))}, "
        f"commun={int(summary.get('front_overlap_count', 0.0))}, "
        f"Jaccard={summary.get('front_jaccard', 0.0):.2f}, "
        f"retenu_2d_dans_3d={summary.get('front_2d_retained_in_3d', 0.0):.2f}, "
        f"retenu_3d_dans_2d={summary.get('front_3d_retained_in_2d', 0.0):.2f}, "
        f"HV2D={summary.get('hv_2d_front', 0.0):.3f}, "
        f"HV3Dproj={summary.get('hv_3d_front_projection', 0.0):.3f}, "
        f"ratioHV={summary.get('hv_gain_ratio', 0.0):.3f}, "
        f"z_moy_2d={summary.get('mean_z_2d_front', 0.0):.4f}, "
        f"z_moy_3d={summary.get('mean_z_3d_front', 0.0):.4f}"
    )


def replace_case_token(value: str, case_index: int) -> str:
    """Remplace le jeton de cas `#1` par `#<case_index>`."""
    return value.replace("#1", f"#{case_index}")


def run_batch_cases(args: argparse.Namespace, batch_start: int, batch_end: int) -> None:
    """Lance le script pour une plage de cas en remplaçant `#1` par `#0..#N`."""
    if batch_end < batch_start:
        raise ValueError("--batch-end doit etre superieur ou egal a --batch-start")

    script_path = os.path.abspath(__file__)
    python_executable = get_preferred_python_executable()
    for case_index in range(batch_start, batch_end + 1):
        command = [python_executable, script_path]

        for flag, value in (
            ("--params", args.params),
            ("--routes-dir", args.routes_dir),
            ("--out-csv", args.out_csv),
            ("--out-plot", args.out_plot),
            ("--out-html", args.out_html),
            ("--out-compare-plot", args.out_compare_plot),
            ("--out-compare-html", args.out_compare_html),
            ("--out-compare-csv", args.out_compare_csv),
            ("--from-csv", args.from_csv),
        ):
            if value:
                command.extend([flag, replace_case_token(value, case_index)])

        command.extend(["--z-metric", args.z_metric, "--front-order", args.front_order])
        command.extend(["--max-ensembles", str(args.max_ensembles), "--max-routes", str(args.max_routes)])

        print(f"=== Execution cas #{case_index} ===")
        try:
            subprocess.run(command, check=True)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(
                f"Batch interrompu: echec sur le cas #{case_index}. "
                f"Commande en erreur: {command}"
            ) from exc

    print("Batch termine: tous les cas ont ete traites")


def resolve_grib_folder_from_params(params_path: str, grib_value: str) -> str:
    """Resout un chemin GRIB en tolérant certains prefixes historiques non presents localement."""
    params_dir = os.path.dirname(params_path)
    resolved = resolve_relative_path(params_dir, grib_value)
    if os.path.exists(resolved):
        return resolved

    script_dir = os.path.dirname(os.path.abspath(__file__))
    case_name = os.path.basename(params_dir)

    # Cas frequent: "set_xxx/#N/..." alors que seul "#N/..." existe dans ce workspace.
    if case_name and case_name.startswith("#") and case_name in grib_value:
        idx = grib_value.find(case_name)
        candidate = os.path.normpath(os.path.join(script_dir, grib_value[idx:]))
        if os.path.exists(candidate):
            return candidate

    # Fallback plus general: prendre depuis le premier jeton #k present.
    hash_idx = grib_value.find("#")
    if hash_idx >= 0:
        candidate = os.path.normpath(os.path.join(script_dir, grib_value[hash_idx:]))
        if os.path.exists(candidate):
            return candidate

    return resolved


def resolve_polar_file_from_params(params_path: str, polar_value: str) -> str:
    """Resout un chemin polaire en appliquant des fallbacks sur les fichiers .dat disponibles."""
    params_dir = os.path.dirname(params_path)
    resolved = resolve_relative_path(params_dir, polar_value)
    if os.path.exists(resolved):
        return resolved

    script_dir = os.path.dirname(os.path.abspath(__file__))
    basename = os.path.basename(polar_value.strip())

    if basename:
        candidate_by_name = os.path.normpath(os.path.join(script_dir, basename))
        if os.path.exists(candidate_by_name):
            print(f"Polar absent dans params, fallback utilise: {candidate_by_name}")
            return candidate_by_name

    preferred = os.path.normpath(os.path.join(script_dir, "imoca2015.dat"))
    if os.path.exists(preferred):
        print(f"Polar absent dans params, fallback utilise: {preferred}")
        return preferred

    dat_candidates = [
        os.path.join(script_dir, name)
        for name in os.listdir(script_dir)
        if name.lower().endswith(".dat") and name.lower() != "params.dat"
    ]
    if len(dat_candidates) == 1:
        print(f"Polar absent dans params, fallback utilise: {dat_candidates[0]}")
        return dat_candidates[0]

    raise FileNotFoundError(
        "Aucun fichier polaire valide trouve."
        f" Chemin params: {polar_value} | Candidat resolu: {resolved}"
    )


def save_front_comparison_csv(path: str, summary: Dict[str, float], z_metric: str) -> None:
    """Ecrit une synthese 2D/3D dans un CSV a une seule ligne."""
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "z_metric",
                "front_2d_count",
                "front_3d_count",
                "front_overlap_count",
                "front_2d_only_count",
                "front_3d_only_count",
                "front_jaccard",
                "front_2d_retained_in_3d",
                "front_3d_retained_in_2d",
                "hv_2d_front",
                "hv_3d_front_projection",
                "hv_gain_ratio",
                "mean_z_2d_front",
                "mean_z_3d_front",
                "median_z_2d_front",
                "median_z_3d_front",
            ]
        )
        writer.writerow(
            [
                z_metric,
                summary.get("front_2d_count", 0.0),
                summary.get("front_3d_count", 0.0),
                summary.get("front_overlap_count", 0.0),
                summary.get("front_2d_only_count", 0.0),
                summary.get("front_3d_only_count", 0.0),
                summary.get("front_jaccard", 0.0),
                summary.get("front_2d_retained_in_3d", 0.0),
                summary.get("front_3d_retained_in_2d", 0.0),
                summary.get("hv_2d_front", 0.0),
                summary.get("hv_3d_front_projection", 0.0),
                summary.get("hv_gain_ratio", 0.0),
                summary.get("mean_z_2d_front", 0.0),
                summary.get("mean_z_3d_front", 0.0),
                summary.get("median_z_2d_front", 0.0),
                summary.get("median_z_3d_front", 0.0),
            ]
        )


def save_pareto_plot(path: str, rows: List[Dict[str, float]], z_metric: str, front_order: str = "z_desc") -> None:
    """Genere un PNG 3D Matplotlib (solutions + front Pareto)."""
    times = np.array([r["time_h"] for r in rows], dtype=float)
    stress = np.array([r["stress"] for r in rows], dtype=float)
    robust = np.array([r[z_metric] for r in rows], dtype=float)
    on_front = np.array([bool(r["pareto_front"]) for r in rows], dtype=bool)
    z_label = z_metric_to_label(z_metric)
    title = f"Pareto triple antagoniste: Temps / Stress / {z_label}"

    fig = plt.figure(figsize=(11, 8))
    ax = fig.add_subplot(111, projection="3d")

    ax.scatter(
        times[~on_front],
        stress[~on_front],
        robust[~on_front],
        c="#1f77b4",
        s=34,
        alpha=0.82,
        edgecolors="white",
        linewidths=0.4,
        label="Solutions",
    )
    ax.scatter(
        times[on_front],
        stress[on_front],
        robust[on_front],
        c="#d62728",
        s=56,
        alpha=0.98,
        edgecolors="black",
        linewidths=0.6,
        label="Front Pareto",
    )

    ordered_front_indices = get_ordered_front_indices(times, stress, robust, on_front, front_order)
    if ordered_front_indices.size >= 2:
        ax.plot(
            times[ordered_front_indices],
            stress[ordered_front_indices],
            robust[ordered_front_indices],
            color="#8c1d18",
            linewidth=1.6,
            alpha=0.9,
        )

    _annotate_points_3d(ax, times, stress, robust)

    ax.set_xlabel("Temps (h)")
    ax.set_ylabel("Stress")
    ax.set_zlabel(z_label)
    ax.set_title(title)
    ax.legend(loc="upper left")
    ax.grid(False)
    ax.minorticks_off()

    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _axis_label(metric_name: str, z_metric: str) -> str:
    if metric_name == "time_h":
        return "Temps (h)"
    if metric_name == "stress":
        return "Stress"
    if metric_name == z_metric:
        return z_metric_to_label(z_metric)
    return metric_name


def save_projection_plot(
    path: str,
    rows: List[Dict[str, float]],
    x_metric: str,
    y_metric: str,
    z_metric: str,
    front_order: str = "z_desc",
) -> None:
    """Genere une projection 2D du front avec numérotation du front 3D."""
    times = np.array([r["time_h"] for r in rows], dtype=float)
    stress = np.array([r["stress"] for r in rows], dtype=float)
    robust = np.array([r[z_metric] for r in rows], dtype=float)
    x_values = np.array([r[x_metric] for r in rows], dtype=float)
    y_values = np.array([r[y_metric] for r in rows], dtype=float)
    on_front_2d = np.array(compute_pareto_mask_2d(list(zip(x_values.tolist(), y_values.tolist()))), dtype=bool)
    on_front_3d = np.array(compute_pareto_mask(list(zip(times.tolist(), stress.tolist(), robust.tolist()))), dtype=bool)
    only_2d = np.logical_and(on_front_2d, np.logical_not(on_front_3d))
    only_3d = np.logical_and(on_front_3d, np.logical_not(on_front_2d))
    on_both = np.logical_and(on_front_2d, on_front_3d)

    z_label = z_metric_to_label(z_metric)
    x_label = _axis_label(x_metric, z_metric)
    y_label = _axis_label(y_metric, z_metric)
    title = f"Projection Pareto: {x_label} / {y_label} / {z_label}"

    fig, ax = plt.subplots(figsize=(11, 8))

    ax.scatter(x_values[~on_front_2d], y_values[~on_front_2d], c="#9aa0a6", s=24, alpha=0.42, label="Solutions")
    ax.scatter(x_values[only_2d], y_values[only_2d], c="#2ca02c", s=54, alpha=0.95, edgecolors="black", linewidths=0.5, label=f"Front 2D uniquement (n={int(only_2d.sum())})")
    ax.scatter(x_values[only_3d], y_values[only_3d], c="#ff7f0e", s=54, alpha=0.95, edgecolors="black", linewidths=0.5, label=f"Front 3D uniquement (n={int(only_3d.sum())})")
    ax.scatter(x_values[on_both], y_values[on_both], c="#d62728", s=64, alpha=0.98, edgecolors="black", linewidths=0.7, label=f"Front commun (n={int(on_both.sum())})")

    ordered_front_indices = get_ordered_front_indices(times, stress, robust, on_front_3d, front_order)
    if ordered_front_indices.size >= 2:
        ax.plot(x_values[ordered_front_indices], y_values[ordered_front_indices], color="#8c1d18", linewidth=1.6, alpha=0.9)

    _annotate_points_2d(ax, x_values, y_values)

    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.set_title(title)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")

    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def save_pareto_plot_html(path: str, rows: List[Dict[str, float]], z_metric: str, front_order: str = "z_desc") -> bool:
    """Genere un HTML 3D Plotly interactif, retourne False si Plotly indisponible."""
    if go is None:
        return False

    times = np.array([r["time_h"] for r in rows], dtype=float)
    stress = np.array([r["stress"] for r in rows], dtype=float)
    robust = np.array([r[z_metric] for r in rows], dtype=float)
    on_front = np.array([bool(r["pareto_front"]) for r in rows], dtype=bool)
    route_names = [str(r["route_file"]) for r in rows]
    z_label = z_metric_to_label(z_metric)
    point_labels = np.array([str(i + 1) for i in range(len(rows))], dtype=object)

    custom = np.array(route_names, dtype=object)

    # Trace 1: toutes les solutions evaluees.
    fig = go.Figure()
    # Trace 2: solutions non dominees (front Pareto).
    fig.add_trace(
        go.Scatter3d(
            x=times[~on_front],
            y=stress[~on_front],
            z=robust[~on_front],
            mode="markers+text",
            marker={"size": 4.5, "color": "#1f77b4", "opacity": 0.78},
            name="Solutions",
            customdata=custom[~on_front],
            text=point_labels[~on_front],
            textposition="top center",
            textfont={"size": 9, "color": "#222222"},
            hovertemplate="Route: %{customdata}<br>Temps: %{x:.3f} h<br>Stress: %{y:.3f}<br>" + z_label + ": %{z:.4f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter3d(
            x=times[on_front],
            y=stress[on_front],
            z=robust[on_front],
            mode="markers+text",
            marker={"size": 6.5, "color": "#d62728", "opacity": 0.96, "line": {"color": "black", "width": 1}},
            name="Front Pareto",
            customdata=custom[on_front],
            text=point_labels[on_front],
            textposition="top center",
            textfont={"size": 9, "color": "#222222"},
            hovertemplate="Route: %{customdata}<br>Temps: %{x:.3f} h<br>Stress: %{y:.3f}<br>" + z_label + ": %{z:.4f}<extra></extra>",
        )
    )

    ordered_front_indices = get_ordered_front_indices(times, stress, robust, on_front, front_order)
    if ordered_front_indices.size >= 2:
        fig.add_trace(
            go.Scatter3d(
                x=times[ordered_front_indices],
                y=stress[ordered_front_indices],
                z=robust[ordered_front_indices],
                mode="lines",
                line={"color": "#8c1d18", "width": 3},
                name="Liaison front Pareto",
                hoverinfo="skip",
                showlegend=False,
            )
        )

    fig.update_layout(
        title=f"Pareto triple antagoniste: Temps / Stress / {z_label}",
        scene={
            "xaxis_title": "Temps (h)",
            "yaxis_title": "Stress",
            "zaxis_title": z_label,
        },
        legend={"x": 0.02, "y": 0.98},
        annotations=[
            {
                "xref": "paper",
                "yref": "paper",
                "x": 0.02,
                "y": 0.94,
                "showarrow": False,
                "align": "left",
                "font": {"size": 12, "color": "#444"},
                "bgcolor": "rgba(255,255,255,0.8)",
                "text": "Bleu: solutions dominées | Rouge: front de Pareto (solutions non dominées)",
            }
        ],
        margin={"l": 0, "r": 0, "t": 60, "b": 0},
    )

    fig.write_html(path, include_plotlyjs="cdn", full_html=True)
    return True


def main() -> None:
    """Point d'entree CLI: calcule ou recharge les resultats puis trace le Pareto 3D."""
    parser = argparse.ArgumentParser(description="Generation front Pareto 3 objectifs: temps, stress, robustesse")
    parser.add_argument("--params", default="#1/params.dat", help="Chemin vers params.dat")
    parser.add_argument("--routes-dir", default="#1/res/out", help="Dossier contenant routing_NSGAII_*")
    parser.add_argument("--out-csv", default="#1/res/out/pareto_triple.csv", help="CSV de sortie")
    parser.add_argument("--out-plot", default="#1/res/out/pareto_triple.png", help="PNG 3D de sortie")
    parser.add_argument("--out-html", default="#1/res/out/pareto_triple.html", help="HTML 3D interactif de sortie")
    parser.add_argument(
        "--out-compare-plot",
        default="#1/res/out/pareto_compare_2d_3d.png",
        help="PNG de comparaison front 2D vs front 3D",
    )
    parser.add_argument(
        "--out-compare-plot-time-robustness",
        default="#1/res/out/pareto_compare_time_robustness.png",
        help="PNG de comparaison front Temps / Robustesse vs front 3D",
    )
    parser.add_argument(
        "--out-compare-plot-robustness-stress",
        default="#1/res/out/pareto_compare_robustness_stress.png",
        help="PNG de comparaison front Robustesse / Stress vs front 3D",
    )
    parser.add_argument(
        "--out-compare-html",
        default="#1/res/out/pareto_compare_2d_3d.html",
        help="HTML interactif de comparaison front 2D vs front 3D",
    )
    parser.add_argument(
        "--out-compare-csv",
        default="#1/res/out/pareto_compare_2d_3d.csv",
        help="CSV de synthese comparaison front 2D vs front 3D",
    )
    parser.add_argument("--from-csv", default="", help="Regenere uniquement le PNG a partir d'un CSV existant")
    parser.add_argument(
        "--z-metric",
        choices=["robustness_score", "std_sum_errors", "normalized_std_mean"],
        default="normalized_std_mean",
        help="Metrique utilisee pour le 3e axe et le tri Pareto",
    )
    parser.add_argument(
        "--front-order",
        choices=["z_desc", "z_asc", "time_asc", "time_desc"],
        default="z_desc",
        help="Ordre de liaison des points du front Pareto (z_desc = haut vers bas)",
    )
    parser.add_argument("--max-ensembles", type=int, default=0, help="Limiter nb ensembles robustesse (0=tous)")
    parser.add_argument("--max-routes", type=int, default=0, help="Limiter nb routes traitees (0=toutes)")
    parser.add_argument("--batch-start", type=int, default=None, help="Premier indice de cas a traiter")
    parser.add_argument("--batch-end", type=int, default=None, help="Dernier indice de cas a traiter")
    args = parser.parse_args()

    if args.batch_start is not None or args.batch_end is not None:
        if args.batch_start is None or args.batch_end is None:
            raise ValueError("Il faut fournir ensemble --batch-start et --batch-end")
        run_batch_cases(args, args.batch_start, args.batch_end)
        return

    params_path = os.path.abspath(args.params)
    routes_dir = os.path.abspath(args.routes_dir)
    out_csv = os.path.abspath(args.out_csv)
    out_plot = os.path.abspath(args.out_plot)
    out_html = os.path.abspath(args.out_html) if args.out_html else ""
    out_compare_plot = os.path.abspath(args.out_compare_plot) if args.out_compare_plot else ""
    out_compare_plot_time_robustness = os.path.abspath(args.out_compare_plot_time_robustness) if args.out_compare_plot_time_robustness else ""
    out_compare_plot_robustness_stress = os.path.abspath(args.out_compare_plot_robustness_stress) if args.out_compare_plot_robustness_stress else ""
    out_compare_html = os.path.abspath(args.out_compare_html) if args.out_compare_html else ""
    out_compare_csv = os.path.abspath(args.out_compare_csv) if args.out_compare_csv else ""
    z_metric = args.z_metric
    front_order = args.front_order

    if args.from_csv:
        # Mode rapide: regeneration des graphes sans recalcul GRIB/robustesse.
        from_csv_path = os.path.abspath(args.from_csv)
        if z_metric == "std_sum_errors" and not csv_has_columns(from_csv_path, ["std_sum_errors"]):
            raise ValueError(
                "Le CSV fourni ne contient pas la colonne 'std_sum_errors'. "
                "Relance sans --from-csv pour recalculer un CSV complet avec les ecarts-types."
            )
        if z_metric == "normalized_std_mean" and not csv_has_columns(
            from_csv_path, ["mean_std_dir_error_deg", "mean_std_force_error_kn"]
        ):
            raise ValueError(
                "Le CSV fourni ne contient pas les colonnes d'ecarts-types necessaires a la normalisation "
                "('mean_std_dir_error_deg' et 'mean_std_force_error_kn')."
            )

        rows = load_results_csv(from_csv_path)
        if z_metric == "normalized_std_mean":
            add_normalized_std_mean(rows)

        summary = update_front_flags(rows, z_metric)

        if out_csv:
            save_results_csv(out_csv, rows)
        if out_compare_csv:
            save_front_comparison_csv(out_compare_csv, summary, z_metric)

        save_pareto_plot(out_plot, rows, z_metric, front_order)
        if out_compare_plot:
            save_front_comparison_plot(out_compare_plot, rows, z_metric)
        if out_compare_plot_time_robustness:
            save_projection_plot(out_compare_plot_time_robustness, rows, "time_h", z_metric, z_metric, front_order)
        if out_compare_plot_robustness_stress:
            save_projection_plot(out_compare_plot_robustness_stress, rows, z_metric, "stress", z_metric, front_order)
        if out_html:
            html_ok = save_pareto_plot_html(out_html, rows, z_metric, front_order)
            if html_ok:
                if out_csv:
                    print(f"CSV ecrit depuis CSV source: {out_csv}")
                print(f"HTML interactif ecrit depuis CSV: {out_html}")
            else:
                print("Plotly non installe: HTML interactif non genere")
        if out_compare_html:
            compare_html_ok = save_front_comparison_html(out_compare_html, rows, z_metric)
            if compare_html_ok:
                print(f"HTML comparaison ecrit depuis CSV: {out_compare_html}")
            elif out_compare_html:
                print("Plotly non installe: HTML comparaison non genere")
        elif out_csv:
            print(f"CSV ecrit depuis CSV source: {out_csv}")
        if out_compare_csv:
            print(f"CSV comparaison ecrit depuis CSV: {out_compare_csv}")
        print(f"PNG ecrit depuis CSV: {out_plot}")
        if out_compare_plot:
            print(f"PNG comparaison ecrit depuis CSV: {out_compare_plot}")
        if out_compare_plot_time_robustness:
            print(f"PNG comparaison ecrit depuis CSV: {out_compare_plot_time_robustness}")
        if out_compare_plot_robustness_stress:
            print(f"PNG comparaison ecrit depuis CSV: {out_compare_plot_robustness_stress}")
        print(_format_front_summary(summary))
        return

    params = parse_params_file(params_path)
    grib_path = resolve_grib_folder_from_params(params_path, params[27])
    reference_path, ensemble_paths = list_reference_and_ensembles(grib_path)
    if args.max_ensembles > 0:
        ensemble_paths = ensemble_paths[: args.max_ensembles]

    print(f"Reference: {os.path.basename(reference_path)}")
    print(f"Ensembles lus pour robustesse: {len(ensemble_paths)}")

    # Charge en memoire pour eviter des acces disque repetes pendant l'evaluation.
    reference_ds = open_grib_dataset(reference_path).load()
    ensemble_ds_list = [open_grib_dataset(p).load() for p in ensemble_paths]
    model, date_start = build_model_from_params(params_path, reference_ds)

    try:
        route_files = find_routing_files(routes_dir)
        if not route_files:
            raise ValueError(f"Aucune route routing_NSGAII_* dans {routes_dir}")
        if args.max_routes > 0:
            route_files = route_files[: args.max_routes]

        rows: List[Dict[str, float]] = []

        for route_file in route_files:
            wps = load_route_points(route_file)
            sol_points = [waypoint_to_point(wp) for wp in wps]

            time_h, stress = evaluate_route_stress_fast(sol_points, model)
            _, global_result = compute_route_robustness(reference_ds, ensemble_ds_list, wps, date_start)

            robustness_score = float(global_result["sum_score"])
            std_sum_errors = float(global_result["std_sum_errors"])

            if z_metric == "std_sum_errors":
                z_value = std_sum_errors
            elif z_metric == "robustness_score":
                z_value = robustness_score
            else:
                # Sera remplace apres boucle une fois la normalisation globale disponible.
                z_value = 0.0
            rows.append(
                {
                    "route_file": os.path.basename(route_file),
                    "time_h": float(time_h),
                    "stress": float(stress),
                    "robustness_score": robustness_score,
                    "mean_score": float(global_result["mean_score"]),
                    "mean_dir_error_deg": float(global_result["mean_dir_error_deg"]),
                    "mean_force_error_kn": float(global_result["mean_force_error_kn"]),
                    "mean_std_dir_error_deg": float(global_result["mean_std_dir_error_deg"]),
                    "mean_std_force_error_kn": float(global_result["mean_std_force_error_kn"]),
                    "std_sum_errors": std_sum_errors,
                    "normalized_std_mean": 0.0,
                    "pareto_front_2d": False,
                    "pareto_front_3d": False,
                    "pareto_front": False,
                }
            )

        add_normalized_std_mean(rows)
        summary = update_front_flags(rows, z_metric)

        save_results_csv(out_csv, rows)
        if out_compare_csv:
            save_front_comparison_csv(out_compare_csv, summary, z_metric)
        save_pareto_plot(out_plot, rows, z_metric, front_order)
        if out_compare_plot:
            save_front_comparison_plot(out_compare_plot, rows, z_metric)
        if out_compare_plot_time_robustness:
            save_projection_plot(out_compare_plot_time_robustness, rows, "time_h", z_metric, z_metric, front_order)
        if out_compare_plot_robustness_stress:
            save_projection_plot(out_compare_plot_robustness_stress, rows, z_metric, "stress", z_metric, front_order)
        html_ok = False
        if out_html:
            html_ok = save_pareto_plot_html(out_html, rows, z_metric, front_order)
        compare_html_ok = False
        if out_compare_html:
            compare_html_ok = save_front_comparison_html(out_compare_html, rows, z_metric)

        print(f"Routes evaluees: {len(rows)}")
        print(f"Solutions Pareto 3D: {sum(1 for r in rows if r['pareto_front_3d'])}")
        print(f"Solutions Pareto 2D: {sum(1 for r in rows if r['pareto_front_2d'])}")
        print(f"Metrique 3e axe: {z_metric}")
        print(f"CSV ecrit: {out_csv}")
        if out_compare_csv:
            print(f"CSV comparaison ecrit: {out_compare_csv}")
        print(f"PNG ecrit: {out_plot}")
        if out_compare_plot:
            print(f"PNG comparaison ecrit: {out_compare_plot}")
        if out_compare_plot_time_robustness:
            print(f"PNG comparaison ecrit: {out_compare_plot_time_robustness}")
        if out_compare_plot_robustness_stress:
            print(f"PNG comparaison ecrit: {out_compare_plot_robustness_stress}")
        if out_html:
            if html_ok:
                print(f"HTML interactif ecrit: {out_html}")
            else:
                print("Plotly non installe: HTML interactif non genere")
        if out_compare_html:
            if compare_html_ok:
                print(f"HTML comparaison ecrit: {out_compare_html}")
            else:
                print("Plotly non installe: HTML comparaison non genere")
        print(_format_front_summary(summary))
    finally:
        reference_ds.close()
        for ds in ensemble_ds_list:
            ds.close()


if __name__ == "__main__":
    main()
