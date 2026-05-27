import argparse
import csv
import math
import os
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

    polar_path = resolve_relative_path(os.path.dirname(params_path), params[9])
    model = FastStressModel(str(polar_path), reference_ds, date_start, float(params[5]))

    return model, date_start


def find_routing_files(routes_dir: str) -> List[str]:
    """Liste les fichiers de routes NSGA-II exploitables dans un dossier."""
    out: List[str] = []
    for name in sorted(os.listdir(routes_dir)):
        full = os.path.join(routes_dir, name)
        if not os.path.isfile(full):
            continue
        if not name.startswith("routing_NSGAII_"):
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
    """Ajoute la metrique: moyenne des std direction/force apres normalisation."""
    if not rows:
        return

    # Ecarts-types direction (deg) et force (kn) calcules au niveau route.
    dir_std = np.array([r["mean_std_dir_error_deg"] for r in rows], dtype=float)
    force_std = np.array([r["mean_std_force_error_kn"] for r in rows], dtype=float)

    # Moyenne des deux composantes apres normalisation separée.
    dir_std_norm = normalize_minmax(dir_std)
    force_std_norm = normalize_minmax(force_std)
    normalized_mean = 0.5 * (dir_std_norm + force_std_norm)

    for idx, row in enumerate(rows):
        row["normalized_std_mean"] = float(normalized_mean[idx])


def z_metric_to_label(z_metric: str) -> str:
    """Associe une cle metrique a un libelle lisible pour les graphes."""
    if z_metric == "normalized_std_mean":
        return "Moyenne normalisee std vent/angle"
    if z_metric == "std_sum_errors":
        return "Somme ecarts-types vent (deg + kn)"
    return "Robustesse (score)"


def save_pareto_plot(path: str, rows: List[Dict[str, float]], z_metric: str) -> None:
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

    if np.count_nonzero(on_front) >= 2:
        front_order = np.argsort(times[on_front])
        ax.plot(
            times[on_front][front_order],
            stress[on_front][front_order],
            robust[on_front][front_order],
            color="#8c1d18",
            linewidth=1.6,
            alpha=0.9,
        )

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


def save_pareto_plot_html(path: str, rows: List[Dict[str, float]], z_metric: str) -> bool:
    """Genere un HTML 3D Plotly interactif, retourne False si Plotly indisponible."""
    if go is None:
        return False

    times = np.array([r["time_h"] for r in rows], dtype=float)
    stress = np.array([r["stress"] for r in rows], dtype=float)
    robust = np.array([r[z_metric] for r in rows], dtype=float)
    on_front = np.array([bool(r["pareto_front"]) for r in rows], dtype=bool)
    route_names = [str(r["route_file"]) for r in rows]
    z_label = z_metric_to_label(z_metric)

    custom = np.array(route_names, dtype=object)

    # Trace 1: toutes les solutions evaluees.
    fig = go.Figure()
    # Trace 2: solutions non dominees (front Pareto).
    fig.add_trace(
        go.Scatter3d(
            x=times[~on_front],
            y=stress[~on_front],
            z=robust[~on_front],
            mode="markers",
            marker={"size": 4.5, "color": "#1f77b4", "opacity": 0.78},
            name="Solutions",
            customdata=custom[~on_front],
            hovertemplate="Route: %{customdata}<br>Temps: %{x:.3f} h<br>Stress: %{y:.3f}<br>" + z_label + ": %{z:.4f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter3d(
            x=times[on_front],
            y=stress[on_front],
            z=robust[on_front],
            mode="lines+markers",
            marker={"size": 6.5, "color": "#d62728", "opacity": 0.96, "line": {"color": "black", "width": 1}},
            line={"color": "#8c1d18", "width": 3},
            name="Front Pareto",
            customdata=custom[on_front],
            hovertemplate="Route: %{customdata}<br>Temps: %{x:.3f} h<br>Stress: %{y:.3f}<br>" + z_label + ": %{z:.4f}<extra></extra>",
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
    parser.add_argument("--from-csv", default="", help="Regenere uniquement le PNG a partir d'un CSV existant")
    parser.add_argument(
        "--z-metric",
        choices=["robustness_score", "std_sum_errors", "normalized_std_mean"],
        default="normalized_std_mean",
        help="Metrique utilisee pour le 3e axe et le tri Pareto",
    )
    parser.add_argument("--max-ensembles", type=int, default=0, help="Limiter nb ensembles robustesse (0=tous)")
    parser.add_argument("--max-routes", type=int, default=0, help="Limiter nb routes traitees (0=toutes)")
    args = parser.parse_args()

    params_path = os.path.abspath(args.params)
    routes_dir = os.path.abspath(args.routes_dir)
    out_csv = os.path.abspath(args.out_csv)
    out_plot = os.path.abspath(args.out_plot)
    out_html = os.path.abspath(args.out_html) if args.out_html else ""
    z_metric = args.z_metric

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

        # Le front depend de la metrique z choisie, on le recalcule donc ici.
        triplets = [(float(r["time_h"]), float(r["stress"]), float(r[z_metric])) for r in rows]
        pareto_mask = compute_pareto_mask(triplets)
        for idx, is_front in enumerate(pareto_mask):
            rows[idx]["pareto_front"] = bool(is_front)

        save_pareto_plot(out_plot, rows, z_metric)
        if out_html:
            html_ok = save_pareto_plot_html(out_html, rows, z_metric)
            if html_ok:
                print(f"HTML interactif ecrit depuis CSV: {out_html}")
            else:
                print("Plotly non installe: HTML interactif non genere")
        print(f"PNG ecrit depuis CSV: {out_plot}")
        return

    params = parse_params_file(params_path)
    grib_path = resolve_relative_path(os.path.dirname(params_path), params[27])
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
        triplets: List[Tuple[float, float, float]] = []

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
            triplets.append((float(time_h), float(stress), z_value))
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
                    "pareto_front": False,
                }
            )

        add_normalized_std_mean(rows)
        if z_metric == "normalized_std_mean":
            triplets = [(float(r["time_h"]), float(r["stress"]), float(r["normalized_std_mean"])) for r in rows]

        pareto_mask = compute_pareto_mask(triplets)
        for idx, is_front in enumerate(pareto_mask):
            rows[idx]["pareto_front"] = bool(is_front)

        save_results_csv(out_csv, rows)
        save_pareto_plot(out_plot, rows, z_metric)
        html_ok = False
        if out_html:
            html_ok = save_pareto_plot_html(out_html, rows, z_metric)

        print(f"Routes evaluees: {len(rows)}")
        print(f"Solutions Pareto: {sum(1 for v in pareto_mask if v)}")
        print(f"Metrique 3e axe: {z_metric}")
        print(f"CSV ecrit: {out_csv}")
        print(f"PNG ecrit: {out_plot}")
        if out_html:
            if html_ok:
                print(f"HTML interactif ecrit: {out_html}")
            else:
                print("Plotly non installe: HTML interactif non genere")
    finally:
        reference_ds.close()
        for ds in ensemble_ds_list:
            ds.close()


if __name__ == "__main__":
    main()
