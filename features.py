"""Build the manuscript's feature blocks from caller-supplied input columns."""

import numpy as np


GEOMETRY = (
    "panel_t_s1", "panel_t_s2", "front_skin_t", "back_skin_t",
    "vertical_rib_t", "horizontal_rib_t", "strut_area_scale",
)
SIGMA = 5.670374419e-8


def engineering_features(columns):
    """Return mechanical and thermal inputs in the order expected by model.py.

    Angles are in degrees, temperatures in Celsius, and the environmental
    fluxes and heat-transfer coefficients use SI units.
    """
    p = {name: np.asarray(values, dtype=float) for name, values in columns.items()}
    pitch, azimuth, wind, solar_el, solar_az = np.radians([
        p[name] for name in ("mechanical_pitch", "mechanical_azimuth", "wind_direction",
                             "solar_elevation", "solar_azimuth")
    ])
    sin_pitch, cos_pitch = np.sin(pitch), np.cos(pitch)
    q = p["wind_speed"]**2 * np.cos(wind - azimuth)
    loads = np.column_stack((
        p["service_force_normal"], p["service_force_horizontal"], p["service_force_vertical"],
        p["weld_tensor_scale"], q, q * p["pressure_gradient_horizontal"],
        q * p["pressure_gradient_vertical"], p["density"] * cos_pitch, p["density"] * sin_pitch,
        p["payload_mass_scale"] * cos_pitch, p["payload_mass_scale"] * sin_pitch,
    ))
    incidence = np.cos(solar_el) * cos_pitch * np.cos(solar_az - azimuth) + np.sin(solar_el) * sin_pitch
    diffuse = (p["DHI"] + p["ground_albedo"] * (p["DNI"] * np.sin(solar_el) + p["DHI"])) / 2
    absorbed_front = p["front_absorptivity"] * (p["DNI"] * np.maximum(incidence, 0) + diffuse)
    absorbed_rear = p["back_absorptivity"] * (p["DNI"] * np.maximum(-incidence, 0) + diffuse)

    ambient_k = p["ambient_temperature"] + 273.15
    linear_radiation = 4 * SIGMA * ambient_k**3
    sky = SIGMA * ((p["sky_temperature"] + 273.15)**4 - ambient_k**4)
    ground = SIGMA * ((p["ground_temperature"] + 273.15)**4 - ambient_k**4)
    front = p["panel_emissivity"]
    rear = p["external_emissivity"]
    front_h = p["external_convection"] + front * linear_radiation
    rear_h = p["external_convection"] + rear * linear_radiation
    gradient = np.column_stack((p["cavity_temperature"] - p["ambient_temperature"],
                                absorbed_front / front_h, absorbed_rear / rear_h,
                                front * sky / front_h, front * ground / front_h,
                                rear * sky / rear_h, rear * ground / rear_h))
    transport = np.column_stack((
        p["thermal_conductivity"], p["external_convection"], p["internal_convection"], p["panel_convection"],
        rear, front, p["cavity_emissivity"], cos_pitch, sin_pitch, ambient_k,
    ))
    return {
        "mechanical_structure": np.column_stack([p[name] for name in (*GEOMETRY, "young_modulus", "poisson_ratio")]),
        "loads": loads,
        "thermal_structure": np.column_stack([p[name] for name in (*GEOMETRY, "poisson_ratio")]),
        "transport": transport,
        "gradient": gradient,
        "uniform": p["ambient_temperature"] - p["stress_free_temperature"],
        "expansion": p["thermal_expansion"],
    }
