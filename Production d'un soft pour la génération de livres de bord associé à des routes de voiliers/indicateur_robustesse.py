import argparse
import csv
import os
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.ticker import MaxNLocator


def parse_params_file(path: str) -> List[str]:
    params: List[str] = []
    with open(path, "r", encoding="utf-8") as file:
        for line in file:
            # params.dat est au format "cle: valeur"; on garde seulement la valeur.
            parts = line.strip().split(": ", 1)
            if len(parts) > 1:
                params.append(parts[1])
            else:
                params.append("")
    return params


def normalize_datetime_str(value: str) -> str:
    value = value.strip()
    if len(value) == 16:
        return value + ":00"
    return value


def resolve_relative_path(base_dir: str, value: str) -> str:
    value = value.strip()
    if os.path.isabs(value):
        return value

    candidate_from_params = os.path.normpath(os.path.join(base_dir, value))
    if os.path.exists(candidate_from_params):
        return candidate_from_params

    candidate_from_cwd = os.path.normpath(os.path.join(os.getcwd(), value))
    if os.path.exists(candidate_from_cwd):
        return candidate_from_cwd

    candidate_from_parent = os.path.normpath(os.path.join(os.path.dirname(base_dir), value))
    if os.path.exists(candidate_from_parent):
        return candidate_from_parent

    return candidate_from_params


def angular_difference_deg(a_deg: float, b_deg: float) -> float:
    raw = abs(a_deg - b_deg) % 360.0
    return min(raw, 360.0 - raw)


@dataclass
class Waypoint:
    lat: float
    lon: float
    t_hours: float


def load_route_points(path: str) -> List[Waypoint]:
    points: List[Waypoint] = []
    with open(path, "r", encoding="utf-8") as file:
        for line in file:
            tokens = line.strip().split()
            if len(tokens) < 3:
                continue
            points.append(Waypoint(lat=float(tokens[0]), lon=float(tokens[1]), t_hours=float(tokens[2])))

    if not points:
        raise ValueError(f"Aucun waypoint valide trouve dans {path}")

    return points


def open_grib_dataset(path: str) -> xr.Dataset:
    try:
        # Cas standard: un seul message GRIB lisible directement.
        ds = xr.open_dataset(path, engine="cfgrib", backend_kwargs={"indexpath": ""})
    except Exception:
        # Fallback utile pour certains fichiers GRIB multi-messages.
        ds = xr.open_dataset(
            path,
            engine="cfgrib",
            backend_kwargs={"indexpath": "", "filter_by_keys": {"numberOfPoints": 92444}},
        )

    if "step" in ds.dims and "valid_time" in ds.coords:
        ds = ds.swap_dims({"step": "valid_time"})
    if "valid_time" in ds.coords:
        ds = ds.sortby("valid_time")
    return ds


def choose_wind_vars(ds: xr.Dataset) -> Tuple[str, str]:
    if "u10" in ds.data_vars and "v10" in ds.data_vars:
        return "u10", "v10"
    if "u" in ds.data_vars and "v" in ds.data_vars:
        return "u", "v"
    raise ValueError("Variables de vent u/v introuvables dans le GRIB")


def normalize_lon_to_grid(lon: float, ds: xr.Dataset) -> float:
    lon_min = float(ds.longitude.values.min())
    lon_max = float(ds.longitude.values.max())

    # Ajuste la longitude waypoint au système de la grille ([-180,180] ou [0,360]).
    candidate = lon
    if lon_min >= 0.0 and candidate < 0.0:
        candidate = candidate + 360.0
    if candidate < lon_min and (candidate + 360.0) <= lon_max:
        candidate = candidate + 360.0
    if candidate > lon_max and (candidate - 360.0) >= lon_min:
        candidate = candidate - 360.0
    return candidate


def weather_at_waypoint(ds: xr.Dataset, wp: Waypoint, date_start: datetime) -> Tuple[float, float]:
    u_var, v_var = choose_wind_vars(ds)

    lon = normalize_lon_to_grid(wp.lon, ds)
    target_time = np.datetime64(date_start + timedelta(hours=wp.t_hours))

    d = ds
    if "valid_time" in d.coords:
        d = d.sel(valid_time=target_time, method="nearest")

    d = d.sel(latitude=wp.lat, longitude=lon, method="nearest")

    wind_u = float(d[u_var].values)
    wind_v = float(d[v_var].values)

    wind_dir = 270.0 - np.degrees(np.arctan2(wind_v, wind_u))
    if wind_dir >= 360.0:
        wind_dir -= 360.0
    wind_force = float(np.sqrt(wind_u * wind_u + wind_v * wind_v) * 3600.0 / 1852.0)
    return wind_dir, wind_force


def list_reference_and_ensembles(grib_path: str) -> Tuple[str, List[str]]:
    if os.path.isdir(grib_path):
        folder = grib_path
    else:
        folder = os.path.dirname(grib_path)

    if not folder:
        folder = "."

    entries = [
        os.path.join(folder, name)
        for name in sorted(os.listdir(folder))
        if os.path.isfile(os.path.join(folder, name))
    ]

    reference = [p for p in entries if "reference_" in os.path.basename(p)]
    if reference:
        reference_path = reference[0]
    elif os.path.isfile(grib_path):
        reference_path = grib_path
    else:
        raise ValueError(f"Aucun fichier reference_ trouve dans {folder}")

    ensembles = [p for p in entries if "ensemble_" in os.path.basename(p)]
    if not ensembles:
        ensembles = [p for p in entries if p != reference_path]

    return reference_path, ensembles


def compute_local_robustness(
    reference_ds: xr.Dataset,
    ensemble_ds_list: List[xr.Dataset],
    point: Waypoint,
    date_start: datetime,
) -> Dict[str, float]:
    ref_dir, ref_force = weather_at_waypoint(reference_ds, point, date_start)

    if not ensemble_ds_list:
        return {
            "ref_dir": ref_dir,
            "ref_force": ref_force,
            "mean_dir_error": 0.0,
            "mean_force_error": 0.0,
            "std_dir_error": 0.0,
            "std_force_error": 0.0,
            "std_sum_error": 0.0,
            "score": 0.0,
            "ensemble_count": 0,
        }

    dir_errors: List[float] = []
    force_errors: List[float] = []

    for ds in ensemble_ds_list:
        ens_dir, ens_force = weather_at_waypoint(ds, point, date_start)
        dir_errors.append(angular_difference_deg(ref_dir, ens_dir))
        force_errors.append(abs(ref_force - ens_force))

    mean_dir_error = float(np.mean(dir_errors))
    mean_force_error = float(np.mean(force_errors))
    std_dir_error = float(np.std(dir_errors))
    std_force_error = float(np.std(force_errors))
    std_sum_error = float(std_dir_error + std_force_error)

    direction_component = mean_dir_error / 180.0
    force_component = mean_force_error / max(1.0, ref_force)
    score = float(np.sqrt(direction_component * direction_component + force_component * force_component))

    return {
        "ref_dir": ref_dir,
        "ref_force": ref_force,
        "mean_dir_error": mean_dir_error,
        "mean_force_error": mean_force_error,
        "std_dir_error": std_dir_error,
        "std_force_error": std_force_error,
        "std_sum_error": std_sum_error,
        "score": score,
        "ensemble_count": len(ensemble_ds_list),
    }


def compute_route_robustness(
    reference_ds: xr.Dataset,
    ensemble_ds_list: List[xr.Dataset],
    points: List[Waypoint],
    date_start: datetime,
) -> Tuple[List[Dict[str, float]], Dict[str, float]]:
    local_results: List[Dict[str, float]] = []
    for p in points:
        local_results.append(compute_local_robustness(reference_ds, ensemble_ds_list, p, date_start))

    if len(points) == 1:
        weights = np.array([1.0], dtype=float)
    else:
        # Pondération temporelle: chaque waypoint pèse selon le dt qu'il représente sur la route.
        weights_list: List[float] = []
        for idx in range(len(points)):
            if idx < len(points) - 1:
                dt = max(1e-6, points[idx + 1].t_hours - points[idx].t_hours)
            else:
                dt = max(1e-6, points[idx].t_hours - points[idx - 1].t_hours)
            weights_list.append(dt)
        weights = np.array(weights_list, dtype=float)

    mean_dir_errors = np.array([item["mean_dir_error"] for item in local_results], dtype=float)
    mean_force_errors = np.array([item["mean_force_error"] for item in local_results], dtype=float)
    std_dir_errors = np.array([item["std_dir_error"] for item in local_results], dtype=float)
    std_force_errors = np.array([item["std_force_error"] for item in local_results], dtype=float)
    scores = np.array([item["score"] for item in local_results], dtype=float)

    sum_dir_errors = float(np.sum(mean_dir_errors))
    sum_force_errors = float(np.sum(mean_force_errors))
    sum_std_dir_errors = float(np.sum(std_dir_errors))
    sum_std_force_errors = float(np.sum(std_force_errors))
    sum_score = float(np.sum(scores))

    mean_std_dir_error = float(np.average(std_dir_errors, weights=weights))
    mean_std_force_error = float(np.average(std_force_errors, weights=weights))

    global_result = {
        "local_count": float(len(local_results)),
        "mean_dir_error_deg": float(np.average(mean_dir_errors, weights=weights)),
        "mean_force_error_kn": float(np.average(mean_force_errors, weights=weights)),
        "sum_dir_error_deg": sum_dir_errors,
        "sum_force_error_kn": sum_force_errors,
        "mean_std_dir_error_deg": mean_std_dir_error,
        "mean_std_force_error_kn": mean_std_force_error,
        "sum_std_dir_error_deg": sum_std_dir_errors,
        "sum_std_force_error_kn": sum_std_force_errors,
        "std_sum_errors": float(mean_std_dir_error + mean_std_force_error),
        "mean_score": float(np.average(scores, weights=weights)),
        "sum_score": sum_score,
        "max_score": float(np.max(scores)),
    }

    return local_results, global_result


def write_local_csv(path: str, points: List[Waypoint], local_results: List[Dict[str, float]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "waypoint_idx",
                "lat",
                "lon",
                "t_h",
                "ref_wind_dir_deg",
                "ref_wind_force_kn",
                "mean_dir_error_deg",
                "mean_force_error_kn",
                "std_dir_error_deg",
                "std_force_error_kn",
                "std_sum_error",
                "robustness_score",
                "ensemble_count",
            ]
        )

        for idx, (point, metrics) in enumerate(zip(points, local_results)):
            writer.writerow(
                [
                    idx,
                    point.lat,
                    point.lon,
                    point.t_hours,
                    metrics["ref_dir"],
                    metrics["ref_force"],
                    metrics["mean_dir_error"],
                    metrics["mean_force_error"],
                    metrics["std_dir_error"],
                    metrics["std_force_error"],
                    metrics["std_sum_error"],
                    metrics["score"],
                    int(metrics["ensemble_count"]),
                ]
            )


def write_plot(path: str, points: List[Waypoint], local_results: List[Dict[str, float]]) -> None:
    times = np.array([p.t_hours for p in points], dtype=float)
    force_errors = np.array([m["mean_force_error"] for m in local_results], dtype=float)
    dir_errors = np.array([m["mean_dir_error"] for m in local_results], dtype=float)

    if len(times) >= 12:
        window = max(5, len(times) // 25)
        kernel = np.ones(window, dtype=float) / float(window)
        force_smooth = np.convolve(force_errors, kernel, mode="same")
        dir_smooth = np.convolve(dir_errors, kernel, mode="same")
    else:
        force_smooth = force_errors
        dir_smooth = dir_errors

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    ax1.plot(times, force_errors, color="tab:red", linewidth=0.8, alpha=0.35)
    ax1.scatter(times, force_errors, color="tab:red", s=18, alpha=0.65, label="Erreur brute")
    ax1.plot(times, force_smooth, color="darkred", linewidth=2.2, label="Tendance")
    ax1.set_ylabel("Erreur moyenne force (kn)")
    ax1.grid(True, alpha=0.28)
    ax1.legend(loc="upper left")

    ax2.plot(times, dir_errors, color="tab:blue", linewidth=0.8, alpha=0.35)
    ax2.scatter(times, dir_errors, color="tab:blue", marker="x", s=28, alpha=0.8, label="Erreur brute")
    ax2.plot(times, dir_smooth, color="navy", linewidth=2.2, label="Tendance")
    ax2.set_xlabel("Temps (h)")
    ax2.set_ylabel("Erreur moyenne direction (deg)")
    ax2.grid(True, alpha=0.28)
    ax2.legend(loc="upper left")

    ax2.xaxis.set_major_locator(MaxNLocator(nbins=10))
    fig.suptitle("Robustesse meteo locale par waypoint", fontsize=15)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.97))
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Calcul de robustesse meteo locale (waypoint) et globale (route)")
    parser.add_argument("--params", default="#1/params.dat", help="Fichier params.dat")
    parser.add_argument("--route", required=True, help="Fichier de waypoints: lat lon t")
    parser.add_argument("--out-csv", default="robustesse_waypoints.csv", help="Sortie CSV")
    parser.add_argument("--out-plot", default="robustesse_waypoints.png", help="Sortie graphique PNG")
    parser.add_argument("--max-ensembles", type=int, default=0, help="Limiter le nb d'ensembles (0 = tous)")
    args = parser.parse_args()

    params_path = os.path.abspath(args.params)
    route_path = os.path.abspath(args.route)
    out_csv = os.path.abspath(args.out_csv)
    out_plot = os.path.abspath(args.out_plot)

    params = parse_params_file(params_path)
    # Convention historique du params.dat du projet: index 23=date_start, 27=path GRIB.
    date_start = datetime.strptime(normalize_datetime_str(params[23]), "%Y-%m-%d %H:%M:%S")

    grib_path = resolve_relative_path(os.path.dirname(params_path), params[27])
    reference_path, ensemble_paths = list_reference_and_ensembles(grib_path)

    if args.max_ensembles > 0:
        ensemble_paths = ensemble_paths[: args.max_ensembles]

    print(f"Reference: {os.path.basename(reference_path)}")
    print(f"Ensembles lus: {len(ensemble_paths)}")

    reference_ds = open_grib_dataset(reference_path)
    ensemble_ds_list = [open_grib_dataset(path) for path in ensemble_paths]

    try:
        points = load_route_points(route_path)
        local_results, global_result = compute_route_robustness(reference_ds, ensemble_ds_list, points, date_start)

        write_local_csv(out_csv, points, local_results)
        write_plot(out_plot, points, local_results)

        print("=== Robustesse locale / globale ===")
        print(f"Waypoints evalues : {len(points)}")
        print(f"Ensembles utilises : {int(local_results[0]['ensemble_count']) if local_results else 0}")
        print(f"Erreur moyenne direction (deg) : {global_result['mean_dir_error_deg']:.3f}")
        print(f"Erreur moyenne force (kn)      : {global_result['mean_force_error_kn']:.3f}")
        print(f"Somme direction (deg)         : {global_result['sum_dir_error_deg']:.3f}")
        print(f"Somme force (kn)              : {global_result['sum_force_error_kn']:.3f}")
        print(f"Ecart-type direction (deg)     : {global_result['mean_std_dir_error_deg']:.3f}")
        print(f"Ecart-type force (kn)          : {global_result['mean_std_force_error_kn']:.3f}")
        print(f"Somme ecarts-types             : {global_result['std_sum_errors']:.3f}")
        print(f"Score moyen de robustesse      : {global_result['mean_score']:.4f}")
        print(f"Score cumule de robustesse     : {global_result['sum_score']:.4f}")
        print(f"Score local max                : {global_result['max_score']:.4f}")
        print(f"CSV local ecrit dans           : {out_csv}")
        print(f"Graphique ecrit dans           : {out_plot}")
    finally:
        reference_ds.close()
        for ds in ensemble_ds_list:
            ds.close()


if __name__ == "__main__":
    main()
