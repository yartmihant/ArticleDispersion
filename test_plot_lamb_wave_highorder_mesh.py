import os
import sys
import threading
import time
from collections import deque
from queue import Queue, Empty
from typing import Dict, Any, Tuple, Optional

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

from semgpu.model.receiver import rec_steps_from_dt
from semgpu.model import SGModel, SGConditionModel, SGReceiverModel
from semgpu.solvers import SGElasticKim2DPySolver as SGSolver
from semgpu.solvers.elastic_kim_2d_py.constants import (
    COND_FAM_NODE,
    COND_FAM_ELEM_1D,
    COND_FAM_ELEM_2D,
    COND_FAM_DIRICHLET,
    COND_CODE_NN_POINT_FORCE,
    COND_CODE_NN_MASS_DAMPING,
    COND_CODE_E1N_ABC,
    COND_CODE_DN_UX,
    COND_CODE_DN_VY,
    COND_CODE_DN_UY,
    COND_CODE_E2N_POINT_PRESSURE,
    STATE_CODE_X,
    STATE_CODE_Y,
    STATE_CODE_VX,
    STATE_CODE_VY,
    STATE_CODE_KIN_ENERGY,
    STATE_CODE_F_INT_POT_ENERGY,
    STATE_CODE_F_EXT_POT_ENERGY,
    STATE_CODE_SIZE,
)

from semgpu.tools.material import build_homogeneous
from semgpu.tools.mesh import create_structured_rectangle_mesh
from semgpu.tools.seismic import mesh_sampling_receivers
from semgpu.tools.utils import drain_queue_until_solver_stops, compose_status
from semgpu.tools.lamb_conditions_common import add_source_condition_nearest_node



# ============================================================
# CONFIG
# ============================================================

N = 2
K = 6
KIM = 0

model_cfg: Dict[str, Any] = {
    "mesh": {
        "Lx": 360.0,
        "Ly": 360.0,
        "Ex": 360//K//N,
        "Ey": 360//K//N,
        "order": 3*K-1,
        "distortion": 1/6,
        # Начало координат в левом нижнем углу -> центр (Lx/2, Ly/2)
        "cx": 180.0,
        "cy": 180.0,
    },
    "material": {
        "rho": 2000.0,
        "cp": 1800.0,
        "cs": 900.0,
    },
    "solver": {"kim_beta": 1/27 if KIM else 0, "kim_gamma": 0.5},
    "time": {"t_begin": 0.0, "t_end": 0.3, "dt_safety": 0.5},
    "source": {
        "type": "E2N_POINT_PRESSURE_NEAREST", # NN_POINT_FORCE_NEAREST | NN_POINT_FORCE_SAMPLING | DN_VY_NEAREST | DN_VY_SAMPLING | DN_UY_NEAREST | DN_UY_SAMPLING | E2N_POINT_PRESSURE_NEAREST | E2N_POINT_PRESSURE_SAMPLING
        "amp": 2.0e7,
        "f0": 30.0,
        "duration": 0.1,
        "steps": 256,
        "x": 0.0,
        "y": 0.0,  # абсолютная y-координата источника (при x = x_min)
        "component": "xy",  # x | y | xy
    },
    "constraints": {
        "bottom_uy_enabled": True,
        "exclude_source_from_dirichle": False,
    },
    "damping": {
        "enabled": False,
        "layer": 30.0,
        "reflection": 4.586801e-01,
        "power": 0.8498,
    },
    "abc": {
        "enabled": False,
    },
    "receivers": {
        "energy_graph": {
            "dt_frame": 0.00,
            "qmax": 200,
        },
        "v_field": {
            "dt_frame": 0.01,
            "qmax": 32,
            "grid": {"Nx": 220, "Ny": 220},
        },
        "seismo": {
            "dt_frame": 0.001,
            "qmax": 200,
            "grid": {"n_sensors": 360},
        },
        "zone_energy_lb": {
            "dt_frame": 0.001,
            "qmax": 200,
            "radius": 120.0,
            "t_begin": 0.2,
            "t_end": 0.3,
        },
        "zone_energy_rb": {
            "dt_frame": 0.001,
            "qmax": 200,
            "radius": 120.0,
            "t_begin": 0.0,
            "t_end": 0.1,
        },
    },
}

stand_cfg: Dict[str, Any] = {
    "mode": "live",  # live | save
    "output": {
        "dir": os.path.join(os.path.dirname(__file__), f"plot_lamb_wave_highorder_mesh_{N}_{K}_{KIM}"),
        "stand_png": "stand_summary.png",
        "panels_dir": "stand_panels",
        "npz_dir": "stand_npz",
        "panel_dpi": 300,
        "panel_width": 10.0,
        "panel_height": 7.0,
    },
    "live": {
        "interval_ms": 20,
        # Диагностика падения: управление обновлением графиков в live отдельно.
        "enable_h_graph_update": True,
        "enable_dispersion_update": True,
    },
    "dispersion": {
        "enabled": True,
        "v_min": 0.0,
        "v_max": 3000.0,
        "v_steps": 360,
        "f_max": 360.0,
        "update_interval_frames": 1,
        "window_frames": 128,
        "sensor_stride": 1,
        "max_freq_bins": 0,
    },
    "axes": {
        "field_v": {
            "cmap": "viridis",
            "scale_min": 0.0,
            "scale_max": 0.001,
            "scale_from_history": False,
        },
        "seismo": {
            "component": "vx",  # vx | vy
            "cmap": "RdBu",
            "scale_min": -0.001,
            "scale_max": 0.001,
            "scale_from_history": False,
        },
        "seismo_hs": {
            "cmap": "seismic",
            "scale_min": 0,
            "scale_max": 0.5,
            "scale_from_history": False,
        },

        "field_hs_lb": {
            "cmap": "seismic",
            "scale_min": 0.0, "scale_max": 0.0001,
            "scale_from_history": False,
        },
        "field_hs_rb": {
            "cmap": "seismic",
            "scale_min": 0.0, "scale_max": 0.0001,
            "scale_from_history": False,
        },
        "H_zone_lb": {
            "window_min": 0.0, "window_max": 0.1
        },
        "H_zone_rb": {
            "window_min": 0.0, "window_max": 0.1
        },
        "E_zone_lb": {
            "window_min": 0.0, "window_max": 0.1
        },
        "E_zone_rb": {
            "window_min": 0.0, "window_max": 0.1
        },
        "H_global": {
            "window_min": 0.0, "window_max": 0.05, "window_mode": "tail_span"
        },
        "L_global": {
            "window_min": 0.0, "window_max": 0.05, "window_mode": "tail_span"
        },
        "dispersion_v": {
            "cmap": "jet",
            "scale_min": 0.0, "scale_max": 0.1,
        },
    },
}


# ============================================================
# HELPERS
# ============================================================


def _get_elastic_properties(props: Dict[str, float]) -> Dict[str, float]:
    """
    Returns {rho, E, nu, cp, cs} from (rho, cp, cs) or (rho, E, nu).
    """
    rho = float(props["rho"])

    if "cp" in props and "cs" in props:
        cp = float(props["cp"])
        cs = float(props["cs"])
        mu = rho * cs * cs
        lam = rho * cp * cp - 2.0 * mu
        if abs(lam + mu) < 1e-14:
            E = 0.0
            nu = 0.0
        else:
            E = mu * (3.0 * lam + 2.0 * mu) / (lam + mu)
            nu = lam / (2.0 * (lam + mu))
    elif "E" in props and "nu" in props:
        E = float(props["E"])
        nu = float(props["nu"])
        mu = E / (2.0 * (1.0 + nu))
        denom = (1.0 + nu) * (1.0 - 2.0 * nu)
        lam = 1e14 if abs(denom) < 1e-14 else E * nu / denom
        cp = float(np.sqrt((lam + 2.0 * mu) / rho))
        cs = float(np.sqrt(mu / rho))
    else:
        raise ValueError(f"Material props must contain (rho, cp, cs) or (rho, E, nu). Got: {list(props.keys())}")

    return {"rho": float(rho), "E": float(E), "nu": float(nu), "cp": float(cp), "cs": float(cs)}



def _build_mass_damping_layer_condition(
    *,
    mesh,
    material,
    layer: float,
    reflection: float,
    t_begin: float,
    t_end: float,
) -> Optional[SGConditionModel]:
    """
    Демпфирующий слой (sponge) как узловое mass damping:
      F = -alpha * M * v

    В этой постановке слой ставится только на правой и верхней гранях
    (левая/нижняя грани заняты Дирихле-условиями).
    """
    L = float(layer)
    R = float(reflection)
    if L <= 0.0:
        return None
    if not (0.0 < R < 1.0):
        raise ValueError(f"reflection должен быть в (0,1), получено {R}")

    nodes_coords = np.asarray(mesh.nodes_coords, dtype=float)
    x = nodes_coords[:, 0]
    y = nodes_coords[:, 1]

    x_max = float(np.max(x))
    y_max = float(np.max(y))

    l_right = np.clip(x - (x_max - L), 0.0, L)
    l_top = np.clip(y - (y_max - L), 0.0, L)

    in_layer = (l_right > 0.0) | (l_top > 0.0)
    node_ids = np.flatnonzero(in_layer).astype(int)
    if node_ids.size == 0:
        return None

    n_nodes = int(mesh.nodes_coords.shape[0])
    e2_nodes = np.asarray(mesh.elements[2]["nodes"], dtype=int).ravel()
    first_enid = np.full(n_nodes, -1, dtype=int)
    for enid, nid in enumerate(e2_nodes):
        if first_enid[int(nid)] < 0:
            first_enid[int(nid)] = int(enid)

    enid_sel = first_enid[node_ids]
    if np.any(enid_sel < 0):
        raise RuntimeError("Damping layer: не удалось сопоставить nid -> enid (first_enid содержит -1).")

    names = material.names
    try:
        idx_rho = names.index("rho")
        idx_E = names.index("E")
        idx_nu = names.index("nu")
    except ValueError as exc:
        raise RuntimeError(f"Damping layer: материал должен содержать rho, E, nu. names={names}") from exc

    rho = material.values[enid_sel, idx_rho].astype(float)
    E = material.values[enid_sel, idx_E].astype(float)
    nu = np.clip(material.values[enid_sel, idx_nu].astype(float), 0.0, 0.49)

    c_p = np.sqrt(np.maximum(E / rho * ((1.0 - nu) / (1.0 + nu) / (1.0 - 2.0 * nu)), 0.0))
    alpha_max = (2.0 * c_p / L) * float(np.log(1.0 / R))

    rr = l_right[node_ids] / L
    tt = l_top[node_ids] / L
    alpha_vals = alpha_max * (rr ** model_cfg['damping']['power'] + tt ** model_cfg['damping']['power'])
    good = np.isfinite(alpha_vals) & (alpha_vals > 0.0)
    if not np.any(good):
        return None

    node_ids = node_ids[good]
    alpha_vals = alpha_vals[good]

    data = np.zeros((node_ids.size, 1, 1), dtype=float)
    data[:, 0, 0] = alpha_vals

    return SGConditionModel(
        "boundary_mass_damping_layer_right_top",
        family_code=COND_FAM_NODE,
        type_code=COND_CODE_NN_MASS_DAMPING,
        begin=t_begin,
        end=t_end,
        domain=node_ids,
        domain_space="N",
        data=data,
        interp_degree=0,
    )


def _zone_hs_hist_to_time_max(hist):
    if not hist:
        return np.array([], dtype=float), np.array([], dtype=float)
    hist_snapshot = list(hist)
    ts = np.asarray([h[0] for h in hist_snapshot], dtype=float)
    hs_max = np.asarray([h[2] for h in hist_snapshot], dtype=float)
    return ts, hs_max


def _zone_hs_hist_to_time_integral(hist):
    if not hist:
        return np.array([], dtype=float), np.array([], dtype=float)
    hist_snapshot = list(hist)
    ts = np.asarray([h[0] for h in hist_snapshot], dtype=float)
    # Integral of Hs over the zone is represented by nodal sum(H), where H = Hs * SIZE.
    # New records store this as item[3]; keep a safe fallback for older in-memory tuples.
    vals = []
    for h in hist_snapshot:
        if len(h) >= 4:
            vals.append(float(h[3]))
        else:
            hs = np.asarray(h[1], dtype=float)
            vals.append(float(np.nansum(hs)) if hs.size else 0.0)
    hs_int = np.asarray(vals, dtype=float)
    return ts, hs_int


def _graph_hist_to_h(hist):
    if not hist:
        return np.array([], dtype=float), np.array([], dtype=float)
    ts = np.asarray([h[0] for h in hist], dtype=float)
    ekin = np.asarray([h[1] for h in hist], dtype=float)
    eint = np.asarray([h[2] for h in hist], dtype=float)
    eext = np.asarray([h[3] for h in hist], dtype=float)
    h = ekin + eint + eext
    return ts, h


def _graph_hist_to_l(hist):
    if not hist:
        return np.array([], dtype=float), np.array([], dtype=float)
    ts = np.asarray([h[0] for h in hist], dtype=float)
    ekin = np.asarray([h[1] for h in hist], dtype=float)
    eint = np.asarray([h[2] for h in hist], dtype=float)
    eext = np.asarray([h[3] for h in hist], dtype=float)
    l = ekin - (eint + eext)
    return ts, l


def _compute_dispersion_image(times, data_vals, sensor_x, disp_cfg):
    times = np.asarray(times, dtype=np.float64)
    data = np.asarray(data_vals, dtype=np.float32)
    x = np.asarray(sensor_x, dtype=np.float64)

    if times.size < 4 or data.size == 0:
        return None, None, None
    if data.ndim != 2 or x.ndim != 1:
        return None, None, None
    nt, nx = data.shape
    if x.size != nx:
        return None, None, None

    # Ensure deterministic left->right sensor order.
    order = np.argsort(x)
    x = x[order]
    data = data[:, order]

    # Optional spatial decimation for robust live performance.
    sensor_stride = max(1, int(disp_cfg.get("sensor_stride", 1)))
    if sensor_stride > 1:
        x = x[::sensor_stride]
        data = data[:, ::sensor_stride]
    if x.size < 2 or data.shape[1] < 2:
        return None, None, None

    # Remove DC per-sensor and validate time sampling.
    data = data - np.mean(data, axis=0, keepdims=True)
    dt = float(np.median(np.diff(times)))
    if not np.isfinite(dt) or dt <= 1e-12:
        return None, None, None
    x = x - float(x[0])

    v_min = float(disp_cfg.get("v_min", 0.0))
    v_max = float(disp_cfg.get("v_max", 2000.0))
    nv = int(disp_cfg.get("v_steps", 200))
    f_max = float(disp_cfg.get("f_max", 150.0))
    max_freq_bins = max(0, int(disp_cfg.get("max_freq_bins", 0)))

    freqs = np.fft.rfftfreq(nt, dt)
    spec = np.fft.rfft(data, axis=0).astype(np.complex64, copy=False)
    mask_f = (freqs > 0.0) & (freqs <= f_max)
    freqs = freqs[mask_f]
    spec = spec[mask_f, :]
    if freqs.size == 0 or spec.size == 0:
        return None, None, None
    if max_freq_bins > 0 and freqs.size > max_freq_bins:
        freqs = freqs[:max_freq_bins]
        spec = spec[:max_freq_bins, :]

    if not np.isfinite(v_min) or not np.isfinite(v_max) or v_max <= v_min:
        return None, None, None
    vs = np.linspace(v_min, v_max, max(8, nv), dtype=np.float32)
    image = np.zeros((freqs.size, vs.size), dtype=np.float32)
    phase_base = (2.0 * np.pi) * freqs[:, None].astype(np.float32) * x[None, :].astype(np.float32)
    for i, v in enumerate(vs):
        if v <= 1e-12:
            continue
        shift = np.exp(1j * (phase_base / np.float32(v))).astype(np.complex64, copy=False)
        stack = np.sum(spec * shift, axis=1, dtype=np.complex64)
        image[:, i] = np.abs(stack)

    vmax = float(np.nanmax(image))
    if vmax > 0.0 and np.isfinite(vmax):
        image /= vmax
    return freqs.astype(np.float32), vs, image


def _build_dispersion_tail(hist_seis, disp_cfg):
    window_frames = max(4, int(disp_cfg.get("window_frames", 32)))
    if len(hist_seis) < window_frames:
        return None, None, None
    tail = int(window_frames)
    hist_tail = list(hist_seis)[-tail:]
    times = np.asarray([h[0] for h in hist_tail], dtype=np.float64)
    # Support both layouts:
    #   (t, vx, vy) -> convert to |v|
    #   (t, |v|)    -> use directly (field-derived buffer)
    if len(hist_tail[0]) >= 3:
        try:
            vals_x = np.vstack([np.asarray(h[1], dtype=np.float32) for h in hist_tail])
            vals_y = np.vstack([np.asarray(h[2], dtype=np.float32) for h in hist_tail])
        except Exception:
            return None, None, None
        if vals_x.shape != vals_y.shape or vals_x.ndim != 2:
            return None, None, None
        vals_v = np.sqrt(vals_x * vals_x + vals_y * vals_y, dtype=np.float32)
    else:
        try:
            vals_v = np.vstack([np.asarray(h[1], dtype=np.float32) for h in hist_tail])
        except Exception:
            return None, None, None
        if vals_v.ndim != 2:
            return None, None, None
    return times, vals_v, int(tail)


def _compute_dispersion_from_hist(hist_seis, sensor_x, disp_cfg):
    if not bool(disp_cfg.get("enabled", True)):
        return None, None, None
    sensor_x = np.asarray(sensor_x, dtype=float)
    if sensor_x.size < 2:
        return None, None, None
    times, vals_v, _tail = _build_dispersion_tail(hist_seis, disp_cfg)
    if times is None or vals_v is None:
        return None, None, None
    return _compute_dispersion_image(times, vals_v, sensor_x, disp_cfg)


def _auto_clim(cfg_axis: Dict[str, Any], data: np.ndarray) -> Tuple[float, float]:
    s_min = cfg_axis.get("scale_min")
    s_max = cfg_axis.get("scale_max")
    if data.size == 0:
        return (0.0 if s_min is None else float(s_min), 1.0 if s_max is None else float(s_max))
    if s_min is None and s_max is None:
        if bool(cfg_axis.get("scale_from_history", False)):
            vmax_abs = float(np.nanmax(np.abs(data))) if np.isfinite(data).any() else 1.0
            vmax_abs = max(vmax_abs, 1e-12)
            return -vmax_abs, vmax_abs
        row = data[-1] if data.ndim >= 2 else data
        vmax_abs = float(np.nanmax(np.abs(row))) if np.isfinite(row).any() else 1.0
        vmax_abs = max(vmax_abs, 1e-12)
        return -vmax_abs, vmax_abs
    vmin = float(s_min) if s_min is not None else float(np.nanmin(data))
    vmax = float(s_max) if s_max is not None else float(np.nanmax(data))
    if vmax <= vmin:
        vmax = vmin + 1e-12
    return vmin, vmax


def _set_line_ylim(ax, y: np.ndarray, axis_cfg: Dict[str, Any]):
    if y.size == 0:
        return
    s_min = axis_cfg.get("scale_min")
    s_max = axis_cfg.get("scale_max")
    if s_min is not None or s_max is not None:
        ymin = float(s_min) if s_min is not None else float(np.nanmin(y))
        ymax = float(s_max) if s_max is not None else float(np.nanmax(y))
    else:
        ymin = float(np.nanmin(y))
        ymax = float(np.nanmax(y))
        if not np.isfinite(ymin) or not np.isfinite(ymax):
            ymin, ymax = -1.0, 1.0
        if ymax <= ymin:
            pad = max(1e-12, 0.05 * max(1.0, abs(ymax)))
            ymin -= pad
            ymax += pad
        else:
            pad = 0.08 * (ymax - ymin)
            ymin -= pad
            ymax += pad
    if ymax <= ymin:
        ymax = ymin + 1e-12
    ax.set_ylim(ymin, ymax)


def _compute_time_window_xlim(
    *,
    current_time: float,
    t_begin: float,
    t_end: float,
    axis_cfg: Dict[str, Any],
) -> Tuple[float, float]:
    """
    Поведение совместимо по смыслу с TimeSeriesPlot.update_limits():
    окно сначала растет от window_min до window_max, затем становится скользящим.
    """
    elapsed = float(current_time) - float(t_begin)
    total = max(float(t_end) - float(t_begin), elapsed, 1e-12)

    window_mode = str(axis_cfg.get("window_mode", "grow_then_slide")).strip().lower()
    if window_mode == "tail_span":
        window_min = float(axis_cfg.get("window_min", 0.0) or 0.0)
        window_max = float(axis_cfg.get("window_max", 0.0) or 0.0)
        if window_max <= 0.0:
            window_max = max(total, 1e-12)
            window_min = 0.0
        span = window_max - window_min if window_max > window_min else window_max
        span = max(span, 1e-12)
        x_max = float(current_time)
        x_min = max(float(t_begin), x_max - span)
        if x_max <= x_min:
            x_max = x_min + 1e-12
        return x_min, x_max

    window_min = float(axis_cfg.get("window_min", 0.0) or 0.0)
    window_max = float(axis_cfg.get("window_max", 0.0) or 0.0)
    if window_max <= 0.0:
        window_max = max(total, window_min, 1e-12)

    window_size = min(window_max, max(window_min, elapsed))
    if elapsed < window_max:
        x_min = float(t_begin)
        x_max = float(t_begin) + window_size
    else:
        x_max = float(current_time)
        x_min = x_max - window_size
    if x_max <= x_min:
        x_max = x_min + 1e-12
    return x_min, x_max


def _set_line_xlim_with_window(
    ax,
    times: np.ndarray,
    *,
    t_begin: float,
    t_end: float,
    axis_cfg: Dict[str, Any],
) -> None:
    if times.size == 0:
        return
    x_min, x_max = _compute_time_window_xlim(
        current_time=float(times[-1]),
        t_begin=float(t_begin),
        t_end=float(t_end),
        axis_cfg=axis_cfg,
    )
    ax.set_xlim(x_min, x_max)


def _windowed_y_for_axis(
    times: np.ndarray,
    y: np.ndarray,
    *,
    t_begin: float,
    t_end: float,
    axis_cfg: Dict[str, Any],
) -> np.ndarray:
    """Return values inside the current time window used for xlim scaling."""
    if times.size == 0 or y.size == 0:
        return y
    x_min, x_max = _compute_time_window_xlim(
        current_time=float(times[-1]),
        t_begin=float(t_begin),
        t_end=float(t_end),
        axis_cfg=axis_cfg,
    )
    mask = (times >= x_min) & (times <= x_max)
    if np.any(mask):
        return y[mask]
    return y

def _hs_from_receiver_frame(frame: np.ndarray, n_points: int) -> np.ndarray:
    data = np.asarray(frame, dtype=float).reshape(4, n_points)
    h = np.abs(data[0, :] + data[1, :] + data[2, :])
    size = data[3, :]
    denom = np.where(np.abs(size) > 1e-30, size, np.nan)
    hs = h / denom
    hs[~np.isfinite(hs)] = 0.0
    return hs


def _zone_energy_metrics_from_receiver_frame(frame: np.ndarray, n_points: int) -> Tuple[np.ndarray, float, float]:
    """
    Returns:
      hs_abs      = |H| / SIZE (for field + max|Hs| plots)
      hs_abs_max  = max(|H| / SIZE)
      h_sum       = sum(H) over receiver points, where H = KIN + F_INT_POT + F_EXT_POT
                    (used as zonal integral of Hs in the discrete method)
    """
    data = np.asarray(frame, dtype=float).reshape(4, n_points)
    h = data[0, :] + data[1, :] + data[2, :]
    size = data[3, :]

    denom = np.where(np.abs(size) > 1e-30, size, np.nan)
    hs_abs = np.abs(h) / denom
    hs_abs[~np.isfinite(hs_abs)] = 0.0

    h_sum = float(np.nansum(h)) if h.size else 0.0
    hs_abs_max = float(np.nanmax(hs_abs)) if hs_abs.size else 0.0
    if not np.isfinite(h_sum):
        h_sum = 0.0
    if not np.isfinite(hs_abs_max):
        hs_abs_max = 0.0
    return hs_abs, hs_abs_max, h_sum


def _stand_global_title() -> str:
    return f"N={N}, K={K}, KIM={KIM}"


def _save_progress_tick(state: Dict[str, Any], frame_time: float) -> None:
    sp = state.get("_save_progress")
    if not isinstance(sp, dict) or not bool(sp.get("enabled", False)):
        return

    t_begin = float(state.get("t_begin", 0.0))
    t_end = float(state.get("t_end", 0.0))
    denom = max(t_end - t_begin, 1e-12)
    pct = 100.0 * (float(frame_time) - t_begin) / denom
    pct = min(100.0, max(0.0, pct))

    step_pct = float(sp.get("step_pct", 5.0))
    next_pct = float(sp.get("next_pct", step_pct))
    if pct + 1e-12 < next_pct:
        return

    wall_start = float(sp.get("wall_start", time.perf_counter()))
    elapsed = max(0.0, time.perf_counter() - wall_start)
    eta = 0.0 if pct <= 1e-9 else elapsed * max(0.0, 100.0 - pct) / pct
    print(
        "[corner_dirichlet/save] "
        f"progress={pct:6.2f}% "
        f"(t={float(frame_time):.6f}/{t_end:.6f}) "
        f"elapsed={elapsed:.1f}s eta~{eta:.1f}s"
    )
    while next_pct <= pct + 1e-12:
        next_pct += step_pct
    sp["next_pct"] = float(next_pct)


def _save_progress_finish(state: Dict[str, Any]) -> None:
    sp = state.get("_save_progress")
    if not isinstance(sp, dict) or not bool(sp.get("enabled", False)):
        return
    wall_start = float(sp.get("wall_start", time.perf_counter()))
    elapsed = max(0.0, time.perf_counter() - wall_start)
    print(f"[corner_dirichlet/save] progress=100.00% elapsed={elapsed:.1f}s")


def _save_panel_figure_and_npz(
    cfg: Dict[str, Any],
    panel_dir: str,
    npz_dir: str,
    panel_name: str,
    fig,
    npz_payload: Dict[str, np.ndarray],
) -> None:
    out_cfg = cfg.get("output", {})
    panel_dpi = int(out_cfg.get("panel_dpi", 300))
    png_path = os.path.join(panel_dir, f"{panel_name}.png")
    npz_path = os.path.join(npz_dir, f"{panel_name}.npz")
    fig.savefig(png_path, dpi=panel_dpi)
    plt.close(fig)
    np.savez_compressed(npz_path, **npz_payload)


def _render_panels_and_npz(cfg: Dict[str, Any], state: Dict[str, Any]) -> Dict[str, Any]:
    out_cfg = cfg.get("output", {})
    axes_cfg = cfg.get("axes", {})
    disp_cfg = cfg.get("dispersion", {})

    panel_dir = os.path.join(str(out_cfg.get("dir", os.path.dirname(__file__))), str(out_cfg.get("panels_dir", "stand_panels")))
    npz_dir = os.path.join(str(out_cfg.get("dir", os.path.dirname(__file__))), str(out_cfg.get("npz_dir", "stand_npz")))
    os.makedirs(panel_dir, exist_ok=True)
    os.makedirs(npz_dir, exist_ok=True)

    panel_w = float(out_cfg.get("panel_width", 10.0))
    panel_h = float(out_cfg.get("panel_height", 7.0))

    field_grid = state.get("field_grid")
    seismo_x = np.asarray(state.get("seismo_x", np.array([], dtype=float)), dtype=float)
    zone_lb_coords = np.asarray(state.get("zone_energy_lb_coords", np.zeros((0, 2))), dtype=float)
    zone_rb_coords = np.asarray(state.get("zone_energy_rb_coords", np.zeros((0, 2))), dtype=float)
    src_coord = np.asarray(state.get("src_coord", np.zeros(2)), dtype=float)

    hist_field = state.get("hist_field", [])
    hist_seismo = state.get("hist_seismo", [])
    hist_seismo_hs = state.get("hist_seismo_hs", [])
    hist_graph = state.get("hist_graph", [])
    hist_zone_lb = state.get("hist_zone_energy", [])
    hist_zone_rb = state.get("hist_zone_energy_rb", [])

    total = 12
    idx = 0

    # 01 Field |v|
    idx += 1
    print(f"[corner_dirichlet/save/export] panel {idx}/{total}: field_v")
    fig, ax = plt.subplots(1, 1, figsize=(panel_w, panel_h), constrained_layout=True)
    ax.set_title("Field |v|(x,y)")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    payload: Dict[str, np.ndarray] = {"has_data": np.array([0], dtype=np.int8)}
    if field_grid is not None and hist_field:
        vmag = np.asarray(hist_field[-1][1], dtype=float)
        t_last = float(hist_field[-1][0])
        nx = int(field_grid["Nx"])
        ny = int(field_grid["Ny"])
        gx = np.asarray(field_grid["x"], dtype=float)
        gy = np.asarray(field_grid["y"], dtype=float)
        if vmag.size == nx * ny:
            extent = [float(gx[0]), float(gx[-1]), float(gy[0]), float(gy[-1])]
            im = ax.imshow(
                vmag.reshape(ny, nx),
                origin="lower",
                extent=extent,
                aspect="equal",
                cmap=str(axes_cfg.get("field_v", {}).get("cmap", "viridis")),
                interpolation="bilinear",
            )
            vmin, vmax = _auto_clim(axes_cfg.get("field_v", {}), np.vstack([np.asarray(h[1], dtype=float) for h in hist_field]))
            im.set_clim(vmin, vmax)
            plt.colorbar(im, ax=ax, label="|v|")
            ax.plot([float(src_coord[0])], [float(src_coord[1])], marker="o", markersize=4, color="red")
            ax.set_title(f"Field |v|(x,y), t={t_last:.4f}s")
            payload = {
                "has_data": np.array([1], dtype=np.int8),
                "time": np.array([t_last], dtype=float),
                "x": gx,
                "y": gy,
                "field_v": vmag.reshape(ny, nx),
            }
        else:
            ax.text(0.5, 0.5, "field size mismatch", ha="center", va="center", transform=ax.transAxes)
    else:
        ax.text(0.5, 0.5, "No field data", ha="center", va="center", transform=ax.transAxes)
    _save_panel_figure_and_npz(cfg, panel_dir, npz_dir, "01_field_v", fig, payload)

    # 02 Field Hs LB
    idx += 1
    print(f"[corner_dirichlet/save/export] panel {idx}/{total}: field_hs_lb")
    fig, ax = plt.subplots(1, 1, figsize=(panel_w, panel_h), constrained_layout=True)
    ax.set_title("Field Hs LB")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    payload = {"has_data": np.array([0], dtype=np.int8)}
    if hist_zone_lb and zone_lb_coords.size:
        t_last = float(hist_zone_lb[-1][0])
        hs = np.asarray(hist_zone_lb[-1][1], dtype=float)
        if hs.size == zone_lb_coords.shape[0]:
            sc = ax.scatter(
                zone_lb_coords[:, 0],
                zone_lb_coords[:, 1],
                c=hs,
                s=7,
                cmap=str(axes_cfg.get("field_hs_lb", {}).get("cmap", "inferno")),
            )
            vmin, vmax = _auto_clim(axes_cfg.get("field_hs_lb", {}), np.vstack([np.asarray(h[1], dtype=float) for h in hist_zone_lb]))
            sc.set_clim(vmin, vmax)
            plt.colorbar(sc, ax=ax, label="Hs = H / STATE_CODE_SIZE")
            ax.set_aspect("equal", adjustable="box")
            ax.set_title(f"Field Hs LB, t={t_last:.4f}s")
            payload = {
                "has_data": np.array([1], dtype=np.int8),
                "time": np.array([t_last], dtype=float),
                "coords": zone_lb_coords,
                "hs": hs,
            }
        else:
            ax.text(0.5, 0.5, "zone field size mismatch", ha="center", va="center", transform=ax.transAxes)
    else:
        ax.text(0.5, 0.5, "No zone Hs LB data", ha="center", va="center", transform=ax.transAxes)
    _save_panel_figure_and_npz(cfg, panel_dir, npz_dir, "02_field_hs_lb", fig, payload)

    # 03 Dispersion |v|(f,v)
    idx += 1
    print(f"[corner_dirichlet/save/export] panel {idx}/{total}: dispersion_v")
    fig, ax = plt.subplots(1, 1, figsize=(panel_w, panel_h), constrained_layout=True)
    ax.set_title("Dispersion |v|(f,v)")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Phase velocity (m/s)")
    payload = {"has_data": np.array([0], dtype=np.int8)}
    freqs, vs, image = _compute_dispersion_from_hist(state.get("hist_dispersion", []), seismo_x, disp_cfg)
    if image is not None:
        im = ax.imshow(
            image.T,
            origin="lower",
            aspect="auto",
            extent=[float(freqs[0]), float(freqs[-1]), float(vs[0]), float(vs[-1])],
            cmap=str(axes_cfg.get("dispersion_v", {}).get("cmap", "jet")),
            interpolation="bilinear",
        )
        dcfg = axes_cfg.get("dispersion_v", {})
        if dcfg.get("scale_min") is not None or dcfg.get("scale_max") is not None:
            vmin = float(dcfg.get("scale_min", 0.0))
            vmax = float(dcfg.get("scale_max", np.nanmax(image)))
            if vmax <= vmin:
                vmax = vmin + 1e-12
            im.set_clim(vmin, vmax)
        plt.colorbar(im, ax=ax, label="Amplitude")
        payload = {
            "has_data": np.array([1], dtype=np.int8),
            "freqs": np.asarray(freqs, dtype=float),
            "velocities": np.asarray(vs, dtype=float),
            "image": np.asarray(image, dtype=float),
        }
    else:
        ax.text(0.5, 0.5, "No dispersion data", ha="center", va="center", transform=ax.transAxes)
    _save_panel_figure_and_npz(cfg, panel_dir, npz_dir, "03_dispersion_v", fig, payload)

    # 04 Field Hs RB
    idx += 1
    print(f"[corner_dirichlet/save/export] panel {idx}/{total}: field_hs_rb")
    fig, ax = plt.subplots(1, 1, figsize=(panel_w, panel_h), constrained_layout=True)
    ax.set_title("Field Hs RB")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    payload = {"has_data": np.array([0], dtype=np.int8)}
    if hist_zone_rb and zone_rb_coords.size:
        t_last = float(hist_zone_rb[-1][0])
        hs = np.asarray(hist_zone_rb[-1][1], dtype=float)
        if hs.size == zone_rb_coords.shape[0]:
            sc = ax.scatter(
                zone_rb_coords[:, 0],
                zone_rb_coords[:, 1],
                c=hs,
                s=7,
                cmap=str(axes_cfg.get("field_hs_rb", {}).get("cmap", "inferno")),
            )
            vmin, vmax = _auto_clim(axes_cfg.get("field_hs_rb", {}), np.vstack([np.asarray(h[1], dtype=float) for h in hist_zone_rb]))
            sc.set_clim(vmin, vmax)
            plt.colorbar(sc, ax=ax, label="Hs = H / STATE_CODE_SIZE")
            ax.set_aspect("equal", adjustable="box")
            ax.set_title(f"Field Hs RB, t={t_last:.4f}s")
            payload = {
                "has_data": np.array([1], dtype=np.int8),
                "time": np.array([t_last], dtype=float),
                "coords": zone_rb_coords,
                "hs": hs,
            }
        else:
            ax.text(0.5, 0.5, "zone field size mismatch", ha="center", va="center", transform=ax.transAxes)
    else:
        ax.text(0.5, 0.5, "No zone Hs RB data", ha="center", va="center", transform=ax.transAxes)
    _save_panel_figure_and_npz(cfg, panel_dir, npz_dir, "04_field_hs_rb", fig, payload)

    # Shared time-series datasets
    ts_h, h = _graph_hist_to_h(hist_graph)
    ts_l, l = _graph_hist_to_l(hist_graph)
    ts_z_lb, hs_max_lb = _zone_hs_hist_to_time_max(hist_zone_lb)
    ts_e_lb, hs_int_lb = _zone_hs_hist_to_time_integral(hist_zone_lb)
    ts_z_rb, hs_max_rb = _zone_hs_hist_to_time_max(hist_zone_rb)
    ts_e_rb, hs_int_rb = _zone_hs_hist_to_time_integral(hist_zone_rb)

    # 05 Seismogram velocity
    idx += 1
    print(f"[corner_dirichlet/save/export] panel {idx}/{total}: seismo")
    fig, ax = plt.subplots(1, 1, figsize=(panel_w, panel_h), constrained_layout=True)
    seismo_cfg = axes_cfg.get("seismo", {})
    comp = str(seismo_cfg.get("component", "vx")).lower()
    ax.set_title(f"Seismogram {comp.upper()}(x,t)")
    ax.set_xlabel("x")
    ax.set_ylabel("t")
    payload = {"has_data": np.array([0], dtype=np.int8)}
    if hist_seismo:
        t_arr = np.asarray([h_[0] for h_ in hist_seismo], dtype=float)
        vals_x = np.vstack([np.asarray(h_[1], dtype=float) for h_ in hist_seismo])
        vals_y = np.vstack([np.asarray(h_[2], dtype=float) for h_ in hist_seismo])
        data = vals_x if comp == "vx" else vals_y
        extent = [
            float(np.min(seismo_x)) if seismo_x.size else 0.0,
            float(np.max(seismo_x)) if seismo_x.size else 1.0,
            float(t_arr[0]),
            float(t_arr[-1]),
        ]
        im = ax.imshow(
            data,
            origin="lower",
            aspect="auto",
            extent=extent,
            cmap=str(seismo_cfg.get("cmap", "RdBu")),
            interpolation="nearest",
        )
        vmin, vmax = _auto_clim(seismo_cfg, data)
        im.set_clim(vmin, vmax)
        plt.colorbar(im, ax=ax, label=comp)
        payload = {
            "has_data": np.array([1], dtype=np.int8),
            "component": np.array([comp]),
            "times": t_arr,
            "x": seismo_x,
            "values": data,
        }
    else:
        ax.text(0.5, 0.5, "No seismogram data", ha="center", va="center", transform=ax.transAxes)
    _save_panel_figure_and_npz(cfg, panel_dir, npz_dir, "05_seismo", fig, payload)

    # 06 Graph max |Hs|(t) LB
    idx += 1
    print(f"[corner_dirichlet/save/export] panel {idx}/{total}: h_zone_lb")
    fig, ax = plt.subplots(1, 1, figsize=(panel_w, panel_h), constrained_layout=True)
    ax.set_title("Graph max |Hs|(t) LB")
    ax.set_xlabel("t")
    ax.set_ylabel("max |Hs|")
    ax.grid(True, alpha=0.3)
    payload = {"has_data": np.array([0], dtype=np.int8)}
    if ts_z_lb.size:
        ax.plot(ts_z_lb, hs_max_lb, color="tab:red", linewidth=1.7)
        _set_line_xlim_with_window(ax, ts_z_lb, t_begin=float(state.get("t_begin", 0.0)), t_end=float(state.get("t_end", 1.0)), axis_cfg=axes_cfg.get("H_zone_lb", {}))
        _set_line_ylim(ax, hs_max_lb, axes_cfg.get("H_zone_lb", {}))
        payload = {"has_data": np.array([1], dtype=np.int8), "times": ts_z_lb, "values": hs_max_lb}
    else:
        ax.text(0.5, 0.5, "No zone Hs LB data", ha="center", va="center", transform=ax.transAxes)
    _save_panel_figure_and_npz(cfg, panel_dir, npz_dir, "06_h_zone_lb", fig, payload)

    # 07 Graph H(t) global
    idx += 1
    print(f"[corner_dirichlet/save/export] panel {idx}/{total}: h_global")
    fig, ax = plt.subplots(1, 1, figsize=(panel_w, panel_h), constrained_layout=True)
    ax.set_title("Graph H(t) global")
    ax.set_xlabel("t")
    ax.set_ylabel("H")
    ax.grid(True, alpha=0.3)
    payload = {"has_data": np.array([0], dtype=np.int8)}
    if ts_h.size:
        ax.plot(ts_h, h, color="tab:green", linewidth=1.7)
        _set_line_xlim_with_window(ax, ts_h, t_begin=float(state.get("t_begin", 0.0)), t_end=float(state.get("t_end", 1.0)), axis_cfg=axes_cfg.get("H_global", {}))
        _set_line_ylim(
            ax,
            _windowed_y_for_axis(ts_h, h, t_begin=float(state.get("t_begin", 0.0)), t_end=float(state.get("t_end", 1.0)), axis_cfg=axes_cfg.get("H_global", {})),
            axes_cfg.get("H_global", {}),
        )
        payload = {"has_data": np.array([1], dtype=np.int8), "times": ts_h, "values": h}
    else:
        ax.text(0.5, 0.5, "No global energy data", ha="center", va="center", transform=ax.transAxes)
    _save_panel_figure_and_npz(cfg, panel_dir, npz_dir, "07_h_global", fig, payload)

    # 08 Graph max |Hs|(t) RB
    idx += 1
    print(f"[corner_dirichlet/save/export] panel {idx}/{total}: h_zone_rb")
    fig, ax = plt.subplots(1, 1, figsize=(panel_w, panel_h), constrained_layout=True)
    ax.set_title("Graph max |Hs|(t) RB")
    ax.set_xlabel("t")
    ax.set_ylabel("max |Hs|")
    ax.grid(True, alpha=0.3)
    payload = {"has_data": np.array([0], dtype=np.int8)}
    if ts_z_rb.size:
        ax.plot(ts_z_rb, hs_max_rb, color="tab:red", linewidth=1.7)
        _set_line_xlim_with_window(ax, ts_z_rb, t_begin=float(state.get("t_begin", 0.0)), t_end=float(state.get("t_end", 1.0)), axis_cfg=axes_cfg.get("H_zone_rb", axes_cfg.get("H_zone_lb", {})))
        _set_line_ylim(ax, hs_max_rb, axes_cfg.get("H_zone_rb", axes_cfg.get("H_zone_lb", {})))
        payload = {"has_data": np.array([1], dtype=np.int8), "times": ts_z_rb, "values": hs_max_rb}
    else:
        ax.text(0.5, 0.5, "No zone Hs RB data", ha="center", va="center", transform=ax.transAxes)
    _save_panel_figure_and_npz(cfg, panel_dir, npz_dir, "08_h_zone_rb", fig, payload)

    # 09 Seismogram Hs
    idx += 1
    print(f"[corner_dirichlet/save/export] panel {idx}/{total}: seismo_hs")
    fig, ax = plt.subplots(1, 1, figsize=(panel_w, panel_h), constrained_layout=True)
    seismo_hs_cfg = axes_cfg.get("seismo_hs", {})
    ax.set_title("Seismogram Hs(x,t)")
    ax.set_xlabel("x")
    ax.set_ylabel("t")
    payload = {"has_data": np.array([0], dtype=np.int8)}
    if hist_seismo_hs:
        t_arr = np.asarray([h_[0] for h_ in hist_seismo_hs], dtype=float)
        data = np.vstack([np.asarray(h_[1], dtype=float) for h_ in hist_seismo_hs])
        extent = [
            float(np.min(seismo_x)) if seismo_x.size else 0.0,
            float(np.max(seismo_x)) if seismo_x.size else 1.0,
            float(t_arr[0]),
            float(t_arr[-1]),
        ]
        im = ax.imshow(
            data,
            origin="lower",
            aspect="auto",
            extent=extent,
            cmap=str(seismo_hs_cfg.get("cmap", "inferno")),
            interpolation="nearest",
        )
        vmin, vmax = _auto_clim(seismo_hs_cfg, data)
        im.set_clim(vmin, vmax)
        plt.colorbar(im, ax=ax, label="Hs")
        payload = {"has_data": np.array([1], dtype=np.int8), "times": t_arr, "x": seismo_x, "values": data}
    else:
        ax.text(0.5, 0.5, "No Hs seismogram data", ha="center", va="center", transform=ax.transAxes)
    _save_panel_figure_and_npz(cfg, panel_dir, npz_dir, "09_seismo_hs", fig, payload)

    # 10 Graph ∫Hs dA(t) LB
    idx += 1
    print(f"[corner_dirichlet/save/export] panel {idx}/{total}: e_zone_lb")
    fig, ax = plt.subplots(1, 1, figsize=(panel_w, panel_h), constrained_layout=True)
    ax.set_title("Graph ∫Hs dA(t) LB")
    ax.set_xlabel("t")
    ax.set_ylabel("∫Hs dA")
    ax.grid(True, alpha=0.3)
    payload = {"has_data": np.array([0], dtype=np.int8)}
    if ts_e_lb.size:
        ax.plot(ts_e_lb, hs_int_lb, color="tab:blue", linewidth=1.7)
        _set_line_xlim_with_window(ax, ts_e_lb, t_begin=float(state.get("t_begin", 0.0)), t_end=float(state.get("t_end", 1.0)), axis_cfg=axes_cfg.get("E_zone_lb", axes_cfg.get("H_zone_lb", {})))
        _set_line_ylim(ax, hs_int_lb, axes_cfg.get("E_zone_lb", axes_cfg.get("H_zone_lb", {})))
        payload = {"has_data": np.array([1], dtype=np.int8), "times": ts_e_lb, "values": hs_int_lb}
    else:
        ax.text(0.5, 0.5, "No zone Hs LB data", ha="center", va="center", transform=ax.transAxes)
    _save_panel_figure_and_npz(cfg, panel_dir, npz_dir, "10_e_zone_lb", fig, payload)

    # 11 Graph L(t) global
    idx += 1
    print(f"[corner_dirichlet/save/export] panel {idx}/{total}: l_global")
    fig, ax = plt.subplots(1, 1, figsize=(panel_w, panel_h), constrained_layout=True)
    ax.set_title("Graph L(t) global")
    ax.set_xlabel("t")
    ax.set_ylabel("L")
    ax.grid(True, alpha=0.3)
    payload = {"has_data": np.array([0], dtype=np.int8)}
    if ts_l.size:
        ax.plot(ts_l, l, color="tab:purple", linewidth=1.7)
        _set_line_xlim_with_window(ax, ts_l, t_begin=float(state.get("t_begin", 0.0)), t_end=float(state.get("t_end", 1.0)), axis_cfg=axes_cfg.get("L_global", axes_cfg.get("H_global", {})))
        _set_line_ylim(
            ax,
            _windowed_y_for_axis(ts_l, l, t_begin=float(state.get("t_begin", 0.0)), t_end=float(state.get("t_end", 1.0)), axis_cfg=axes_cfg.get("L_global", axes_cfg.get("H_global", {}))),
            axes_cfg.get("L_global", axes_cfg.get("H_global", {})),
        )
        payload = {"has_data": np.array([1], dtype=np.int8), "times": ts_l, "values": l}
    else:
        ax.text(0.5, 0.5, "No global energy data", ha="center", va="center", transform=ax.transAxes)
    _save_panel_figure_and_npz(cfg, panel_dir, npz_dir, "11_l_global", fig, payload)

    # 12 Graph ∫Hs dA(t) RB
    idx += 1
    print(f"[corner_dirichlet/save/export] panel {idx}/{total}: e_zone_rb")
    fig, ax = plt.subplots(1, 1, figsize=(panel_w, panel_h), constrained_layout=True)
    ax.set_title("Graph ∫Hs dA(t) RB")
    ax.set_xlabel("t")
    ax.set_ylabel("∫Hs dA")
    ax.grid(True, alpha=0.3)
    payload = {"has_data": np.array([0], dtype=np.int8)}
    if ts_e_rb.size:
        ax.plot(ts_e_rb, hs_int_rb, color="tab:blue", linewidth=1.7)
        _set_line_xlim_with_window(ax, ts_e_rb, t_begin=float(state.get("t_begin", 0.0)), t_end=float(state.get("t_end", 1.0)), axis_cfg=axes_cfg.get("E_zone_rb", axes_cfg.get("H_zone_rb", axes_cfg.get("H_zone_lb", {}))))
        _set_line_ylim(ax, hs_int_rb, axes_cfg.get("E_zone_rb", axes_cfg.get("H_zone_rb", axes_cfg.get("H_zone_lb", {}))))
        payload = {"has_data": np.array([1], dtype=np.int8), "times": ts_e_rb, "values": hs_int_rb}
    else:
        ax.text(0.5, 0.5, "No zone Hs RB data", ha="center", va="center", transform=ax.transAxes)
    _save_panel_figure_and_npz(cfg, panel_dir, npz_dir, "12_e_zone_rb", fig, payload)

    print(f"[corner_dirichlet/save/export] panels saved to: {panel_dir}")
    print(f"[corner_dirichlet/save/export] npz saved to: {npz_dir}")
    return {"panel_dir": panel_dir, "npz_dir": npz_dir, "panels_count": total}


def _render_summary_figure(cfg: Dict[str, Any], state: Dict[str, Any], out_path: str):
    axes_cfg = cfg.get("axes", {})
    disp_cfg = cfg.get("dispersion", {})
    field_grid = state.get("field_grid")
    seismo_x = state.get("seismo_x", np.array([], dtype=float))
    hist_graph = state.get("hist_graph", [])
    hist_field = state.get("hist_field", [])
    hist_zone_energy = state.get("hist_zone_energy", [])
    hist_zone_energy_rb = state.get("hist_zone_energy_rb", [])
    hist_seismo_hs = state.get("hist_seismo_hs", [])
    zone_lb_coords = np.asarray(state.get("zone_energy_lb_coords", np.zeros((0, 2))), dtype=float)
    zone_rb_coords = np.asarray(state.get("zone_energy_rb_coords", np.zeros((0, 2))), dtype=float)
    src_coord = np.asarray(state.get("src_coord", np.zeros(2)), dtype=float)

    fig, axs = plt.subplots(3, 4, figsize=(24, 15), constrained_layout=True)
    fig.suptitle(_stand_global_title(), fontsize=12)

    ax_field_v = axs[0, 0]
    ax_seis_uniform = axs[1, 0]
    ax_seis_hs = axs[2, 0]

    ax_field_hs_lb = axs[0, 1]
    ax_disp_slot = axs[0, 2]
    ax_field_hs_rb = axs[0, 3]

    ax_hz_lb = axs[1, 1]
    ax_h_global = axs[1, 2]
    ax_hz_rb = axs[1, 3]

    ax_hz_int_lb = axs[2, 1]
    ax_l_global = axs[2, 2]
    ax_hz_int_rb = axs[2, 3]

    def _plot_field(ax, field_idx: int, axis_key: str, title_base: str, cbar_label: str):
        if not hist_field or field_grid is None:
            ax.text(0.5, 0.5, "No field data", ha="center", va="center")
            ax.set_title(title_base)
            ax.set_xlabel("x")
            ax.set_ylabel("y")
            return
        t_last = float(hist_field[-1][0])
        values = np.asarray(hist_field[-1][field_idx], dtype=float)
        nx = int(field_grid["Nx"])
        ny = int(field_grid["Ny"])
        if values.size != nx * ny:
            ax.text(0.5, 0.5, "field size mismatch", ha="center", va="center")
            ax.set_title(title_base)
            ax.set_xlabel("x")
            ax.set_ylabel("y")
            return
        fx = np.asarray(field_grid["x"], dtype=float)
        fy = np.asarray(field_grid["y"], dtype=float)
        extent = [float(fx[0]), float(fx[-1]), float(fy[0]), float(fy[-1])]
        axis_cfg = axes_cfg.get(axis_key, {})
        grid = values.reshape(ny, nx)
        im = ax.imshow(
            grid,
            origin="lower",
            extent=extent,
            aspect="equal",
            cmap=str(axis_cfg.get("cmap", "viridis")),
            interpolation="bilinear",
        )
        hist_stack = np.vstack([np.asarray(h[field_idx], dtype=float) for h in hist_field])
        if field_idx == 1 and bool(axis_cfg.get("scale_from_history", False)):
            vmax = float(np.nanmax(hist_stack)) if hist_stack.size else 1.0
            im.set_clim(0.0, max(vmax, 1e-12))
        else:
            vmin, vmax = _auto_clim(axis_cfg, hist_stack)
            im.set_clim(vmin, vmax)
        plt.colorbar(im, ax=ax, label=cbar_label)
        ax.set_title(f"{title_base}, t={t_last:.4f}s")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.plot([float(src_coord[0])], [float(src_coord[1])], marker="o", markersize=4, color="red")
        qsz = state.get("zone_energy_square")
        if qsz is not None:
            x0, y0 = float(qsz["origin"][0]), float(qsz["origin"][1])
            s = float(qsz["size"])
            ax.plot([x0, x0 + s, x0 + s, x0, x0], [y0, y0, y0 + s, y0 + s, y0], color="white", linewidth=1.2)
        qsz_rb = state.get("zone_energy_rb_square")
        if qsz_rb is not None:
            x0, y0 = float(qsz_rb["origin"][0]), float(qsz_rb["origin"][1])
            s = float(qsz_rb["size"])
            ax.plot([x0, x0 + s, x0 + s, x0, x0], [y0, y0, y0 + s, y0 + s, y0], color="cyan", linewidth=1.2)

    def _plot_seismo(ax, hist_key: str, x_coords, axis_key: str, title: str):
        hist = state.get(hist_key, [])
        axis_cfg = axes_cfg.get(axis_key, {})
        comp = str(axis_cfg.get("component", "vx")).lower()
        x_coords = np.asarray(x_coords, dtype=float)
        if hist:
            t_arr = np.array([h[0] for h in hist], dtype=float)
            data_x = np.vstack([h[1] for h in hist])
            data_y = np.vstack([h[2] for h in hist])
            data = data_x if comp == "vx" else data_y
            extent = [
                float(np.min(x_coords)) if x_coords.size else 0.0,
                float(np.max(x_coords)) if x_coords.size else 1.0,
                float(t_arr[0]),
                float(t_arr[-1]),
            ]
            im = ax.imshow(
                data,
                origin="lower",
                aspect="auto",
                extent=extent,
                cmap=str(axis_cfg.get("cmap", "RdBu")),
                interpolation="nearest",
            )
            vmin, vmax = _auto_clim(axis_cfg, data)
            im.set_clim(vmin, vmax)
            plt.colorbar(im, ax=ax, label=comp)
            ax.set_title(f"{title}: {comp.upper()}(x,t)")
        else:
            ax.text(0.5, 0.5, "No seismogram data", ha="center", va="center")
            ax.set_title(title)
        ax.set_xlabel("x")
        ax.set_ylabel("t")

    def _plot_seismo_hs(ax, hist, x_coords, axis_key: str, title: str):
        axis_cfg = axes_cfg.get(axis_key, {})
        x_coords = np.asarray(x_coords, dtype=float)
        if hist:
            t_arr = np.asarray([h[0] for h in hist], dtype=float)
            data = np.vstack([np.asarray(h[1], dtype=float) for h in hist])
            extent = [
                float(np.min(x_coords)) if x_coords.size else 0.0,
                float(np.max(x_coords)) if x_coords.size else 1.0,
                float(t_arr[0]),
                float(t_arr[-1]),
            ]
            im = ax.imshow(
                data,
                origin="lower",
                aspect="auto",
                extent=extent,
                cmap=str(axis_cfg.get("cmap", "inferno")),
                interpolation="nearest",
            )
            vmin, vmax = _auto_clim(axis_cfg, data)
            im.set_clim(vmin, vmax)
            plt.colorbar(im, ax=ax, label="Hs")
            ax.set_title(title)
        else:
            ax.text(0.5, 0.5, "No Hs seismogram data", ha="center", va="center")
            ax.set_title(title)
        ax.set_xlabel("x")
        ax.set_ylabel("t")

    def _plot_zone_hs_field(ax, hist, coords: np.ndarray, axis_key: str, title: str):
        if not hist or coords.size == 0:
            ax.text(0.5, 0.5, "No zone Hs data", ha="center", va="center")
            ax.set_title(title)
            ax.set_xlabel("x")
            ax.set_ylabel("y")
            return
        t_last = float(hist[-1][0])
        hs_last = np.asarray(hist[-1][1], dtype=float)
        if coords.ndim != 2 or coords.shape[1] != 2 or hs_last.size != coords.shape[0]:
            ax.text(0.5, 0.5, "zone field size mismatch", ha="center", va="center")
            ax.set_title(title)
            ax.set_xlabel("x")
            ax.set_ylabel("y")
            return
        axis_cfg = axes_cfg.get(axis_key, {})
        im = ax.scatter(
            coords[:, 0],
            coords[:, 1],
            c=hs_last,
            s=7,
            cmap=str(axis_cfg.get("cmap", "inferno")),
        )
        hist_stack = np.vstack([np.asarray(h[1], dtype=float) for h in hist])
        clim_data = hist_stack if bool(axis_cfg.get("scale_from_history", False)) else hs_last
        vmin, vmax = _auto_clim(axis_cfg, np.asarray(clim_data, dtype=float))
        im.set_clim(vmin, vmax)
        plt.colorbar(im, ax=ax, label="Hs = H / STATE_CODE_SIZE")
        ax.set_title(f"{title}, t={t_last:.4f}s, max|Hs|={float(np.nanmax(np.abs(hs_last))):.3e}")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_aspect("equal", adjustable="box")
        xmin = float(np.nanmin(coords[:, 0]))
        xmax = float(np.nanmax(coords[:, 0]))
        ymin = float(np.nanmin(coords[:, 1]))
        ymax = float(np.nanmax(coords[:, 1]))
        ax.set_xlim(xmin, xmax if xmax > xmin else xmin + 1e-9)
        ax.set_ylim(ymin, ymax if ymax > ymin else ymin + 1e-9)

    _plot_field(ax_field_v, 1, "field_v", "Field |v|(x,y)", "|v|")
    _plot_seismo(ax_seis_uniform, "hist_seismo", seismo_x, "seismo", "Seismogram (sampled)")
    _plot_seismo_hs(ax_seis_hs, hist_seismo_hs, seismo_x, "seismo_hs", "Seismogram Hs(x,t)")
    _plot_zone_hs_field(ax_field_hs_lb, hist_zone_energy, zone_lb_coords, "field_hs_lb", "Field Hs LB")
    _plot_zone_hs_field(ax_field_hs_rb, hist_zone_energy_rb, zone_rb_coords, "field_hs_rb", "Field Hs RB")
    ax_disp_slot.set_title("Dispersion |v|(f,v)")
    ax_disp_slot.set_xlabel("Frequency (Hz)")
    ax_disp_slot.set_ylabel("Phase velocity (m/s)")
    freqs, vs, image = _compute_dispersion_from_hist(state.get("hist_dispersion", []), seismo_x, disp_cfg)
    if image is not None:
        im_disp = ax_disp_slot.imshow(
            image.T,
            origin="lower",
            aspect="auto",
            extent=[float(freqs[0]), float(freqs[-1]), float(vs[0]), float(vs[-1])],
            cmap=str(axes_cfg.get("dispersion_v", {}).get("cmap", "jet")),
            interpolation="bilinear",
        )
        vcfg = axes_cfg.get("dispersion_v", {})
        if vcfg.get("scale_min") is not None or vcfg.get("scale_max") is not None:
            vmin = float(vcfg.get("scale_min", 0.0))
            vmax = float(vcfg.get("scale_max", np.nanmax(image)))
            if vmax <= vmin:
                vmax = vmin + 1e-12
            im_disp.set_clim(vmin, vmax)
        plt.colorbar(im_disp, ax=ax_disp_slot, label="Amplitude")
    else:
        ax_disp_slot.text(0.5, 0.5, "No dispersion data", ha="center", va="center", transform=ax_disp_slot.transAxes)



    ts_z, hs_max_z = _zone_hs_hist_to_time_max(hist_zone_energy)
    ax_hz_lb.set_title("Graph max |Hs|(t) LB")
    ax_hz_lb.set_xlabel("t")
    ax_hz_lb.set_ylabel("max |Hs|")
    ax_hz_lb.grid(True, alpha=0.3)
    if ts_z.size:
        ax_hz_lb.plot(ts_z, hs_max_z, color="tab:red", linewidth=1.7)
        _set_line_xlim_with_window(ax_hz_lb, ts_z, t_begin=float(state.get("t_begin", 0.0)), t_end=float(state.get("t_end", 1.0)), axis_cfg=axes_cfg.get("H_zone_lb", {}))
        _set_line_ylim(ax_hz_lb, hs_max_z, axes_cfg.get("H_zone_lb", {}))
    else:
        ax_hz_lb.text(0.5, 0.5, "No zone Hs data", ha="center", va="center", transform=ax_hz_lb.transAxes)
    ts_z_int, hs_int_z = _zone_hs_hist_to_time_integral(hist_zone_energy)
    ax_hz_int_lb.set_title("Graph ∫Hs dA(t) LB")
    ax_hz_int_lb.set_xlabel("t")
    ax_hz_int_lb.set_ylabel("∫Hs dA")
    ax_hz_int_lb.grid(True, alpha=0.3)
    if ts_z_int.size:
        ax_hz_int_lb.plot(ts_z_int, hs_int_z, color="tab:blue", linewidth=1.7)
        _set_line_xlim_with_window(ax_hz_int_lb, ts_z_int, t_begin=float(state.get("t_begin", 0.0)), t_end=float(state.get("t_end", 1.0)), axis_cfg=axes_cfg.get("E_zone_lb", axes_cfg.get("H_zone_lb", {})))
        _set_line_ylim(ax_hz_int_lb, hs_int_z, axes_cfg.get("E_zone_lb", axes_cfg.get("H_zone_lb", {})))
    else:
        ax_hz_int_lb.text(0.5, 0.5, "No zone Hs data", ha="center", va="center", transform=ax_hz_int_lb.transAxes)

    ts_h, h = _graph_hist_to_h(hist_graph)
    ax_h_global.set_title("Graph H(t) global")
    ax_h_global.set_xlabel("t")
    ax_h_global.set_ylabel("H")
    ax_h_global.grid(True, alpha=0.3)
    if ts_h.size:
        ax_h_global.plot(ts_h, h, color="tab:green", linewidth=1.7)
        _set_line_xlim_with_window(
            ax_h_global,
            ts_h,
            t_begin=float(state.get("t_begin", 0.0)),
            t_end=float(state.get("t_end", 1.0)),
            axis_cfg=axes_cfg.get("H_global", {}),
        )
        _set_line_ylim(
            ax_h_global,
            _windowed_y_for_axis(ts_h, h, t_begin=float(state.get("t_begin", 0.0)), t_end=float(state.get("t_end", 1.0)), axis_cfg=axes_cfg.get("H_global", {})),
            axes_cfg.get("H_global", {}),
        )
    else:
        ax_h_global.text(0.5, 0.5, "No global energy data", ha="center", va="center", transform=ax_h_global.transAxes)

    ts_l, l = _graph_hist_to_l(hist_graph)
    ax_l_global.set_title("Graph L(t) global")
    ax_l_global.set_xlabel("t")
    ax_l_global.set_ylabel("L")
    ax_l_global.grid(True, alpha=0.3)
    if ts_l.size:
        ax_l_global.plot(ts_l, l, color="tab:purple", linewidth=1.7)
        _set_line_xlim_with_window(
            ax_l_global,
            ts_l,
            t_begin=float(state.get("t_begin", 0.0)),
            t_end=float(state.get("t_end", 1.0)),
            axis_cfg=axes_cfg.get("L_global", axes_cfg.get("H_global", {})),
        )
        _set_line_ylim(
            ax_l_global,
            _windowed_y_for_axis(ts_l, l, t_begin=float(state.get("t_begin", 0.0)), t_end=float(state.get("t_end", 1.0)), axis_cfg=axes_cfg.get("L_global", axes_cfg.get("H_global", {}))),
            axes_cfg.get("L_global", axes_cfg.get("H_global", {})),
        )
    else:
        ax_l_global.text(0.5, 0.5, "No global energy data", ha="center", va="center", transform=ax_l_global.transAxes)

    ts_z_rb, hs_max_z_rb = _zone_hs_hist_to_time_max(hist_zone_energy_rb)
    ax_hz_rb.set_title("Graph max |Hs|(t) RB")
    ax_hz_rb.set_xlabel("t")
    ax_hz_rb.set_ylabel("max |Hs|")
    ax_hz_rb.grid(True, alpha=0.3)
    if ts_z_rb.size:
        ax_hz_rb.plot(ts_z_rb, hs_max_z_rb, color="tab:red", linewidth=1.7)
        _set_line_xlim_with_window(ax_hz_rb, ts_z_rb, t_begin=float(state.get("t_begin", 0.0)), t_end=float(state.get("t_end", 1.0)), axis_cfg=axes_cfg.get("H_zone_rb", axes_cfg.get("H_zone_lb", {})))
        _set_line_ylim(ax_hz_rb, hs_max_z_rb, axes_cfg.get("H_zone_rb", axes_cfg.get("H_zone_lb", {})))
    else:
        ax_hz_rb.text(0.5, 0.5, "No right-bottom zone Hs data", ha="center", va="center", transform=ax_hz_rb.transAxes)
    ts_z_int_rb, hs_int_z_rb = _zone_hs_hist_to_time_integral(hist_zone_energy_rb)
    ax_hz_int_rb.set_title("Graph ∫Hs dA(t) RB")
    ax_hz_int_rb.set_xlabel("t")
    ax_hz_int_rb.set_ylabel("∫Hs dA")
    ax_hz_int_rb.grid(True, alpha=0.3)
    if ts_z_int_rb.size:
        ax_hz_int_rb.plot(ts_z_int_rb, hs_int_z_rb, color="tab:blue", linewidth=1.7)
        _set_line_xlim_with_window(ax_hz_int_rb, ts_z_int_rb, t_begin=float(state.get("t_begin", 0.0)), t_end=float(state.get("t_end", 1.0)), axis_cfg=axes_cfg.get("E_zone_rb", axes_cfg.get("H_zone_rb", axes_cfg.get("H_zone_lb", {}))))
        _set_line_ylim(ax_hz_int_rb, hs_int_z_rb, axes_cfg.get("E_zone_rb", axes_cfg.get("H_zone_rb", axes_cfg.get("H_zone_lb", {}))))
    else:
        ax_hz_int_rb.text(0.5, 0.5, "No right-bottom zone Hs data", ha="center", va="center", transform=ax_hz_int_rb.transAxes)

    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ============================================================
# STATE
# ============================================================


def build_state(model_cfg: Dict[str, Any], stand_cfg: Dict[str, Any]) -> Dict[str, Any]:
    mode = str(stand_cfg.get("mode", "live")).lower()
    rcfg = model_cfg.get("receivers", {})
    dcfg = stand_cfg.get("dispersion", {})
    dispersion_window = max(4, int(dcfg.get("window_frames", 32)))
    return {
        "nodes_coords": np.array([], dtype=float),
        "N": 0,
        "dt": 0.0,
        "steps": 0,
        "t_begin": 0.0,
        "t_end": 0.0,

        "hist_field": [],
        "hist_seismo": [],
        "hist_seismo_hs": [],
        "hist_dispersion": deque(maxlen=dispersion_window),
        "hist_graph": [],
        "hist_zone_energy": [],
        "hist_zone_energy_rb": [],

        "q_graph": Queue(maxsize=int(rcfg.get("energy_graph", {}).get("qmax", 100))) if mode == "live" else None,
        "q_field": Queue(maxsize=int(rcfg.get("v_field", {}).get("qmax", 10))) if mode == "live" else None,
        "q_seismo": Queue(maxsize=int(rcfg.get("seismo", {}).get("qmax", 100))) if mode == "live" else None,
        "q_seismo_hs": Queue(maxsize=int(rcfg.get("seismo", {}).get("qmax", 100))) if mode == "live" else None,
        "q_zone_energy": Queue(maxsize=int(rcfg.get("zone_energy_lb", {}).get("qmax", 100))) if mode == "live" else None,
        "q_zone_energy_rb": Queue(maxsize=int(rcfg.get("zone_energy_rb", {}).get("qmax", 100))) if mode == "live" else None,

        "zone_energy_lb_coords": np.zeros((0, 2), dtype=float),
        "zone_energy_rb_coords": np.zeros((0, 2), dtype=float),
        "_save_progress": {
            "enabled": bool(mode == "save"),
            "step_pct": 5.0,
            "next_pct": 5.0,
            "wall_start": 0.0,
        },

        "last_field_time": 0.0,
        "last_field_frame": 0,
    }


# ============================================================
# PRE: build_model
# ============================================================


def build_model(cfg: Dict[str, Any], state: Dict[str, Any]) -> SGModel:
    t_begin = float(cfg["time"]["t_begin"])
    t_end = float(cfg["time"]["t_end"])

    mcfg = cfg["mesh"]
    Lx = float(mcfg["Lx"])
    Ly = float(mcfg["Ly"])
    mesh = create_structured_rectangle_mesh(
        Lx=Lx,
        Ly=Ly,
        Ex=int(mcfg["Ex"]),
        Ey=int(mcfg["Ey"]),
        order=int(mcfg["order"]),
        cx=float(mcfg.get("cx", 0.5 * Lx)),
        cy=float(mcfg.get("cy", 0.5 * Ly)),
        distortion=float(mcfg.get("distortion", 0.0)),
    )

    nodes_coords = np.asarray(mesh.nodes_coords, dtype=float)
    nodes_coords_t = nodes_coords.T
    n_nodes = int(nodes_coords.shape[0])

    mat_props = _get_elastic_properties(cfg["material"])
    material_cfg = {"rho": mat_props["rho"], "E": mat_props["E"], "nu": mat_props["nu"]}
    material = build_homogeneous(mesh, material_cfg)

    order = int(mcfg["order"])
    ex = max(1, int(mcfg["Ex"]))
    ey = max(1, int(mcfg["Ey"]))
    dx_nom = float(Lx) / float(ex)
    dy_nom = float(Ly) / float(ey)
    f0_sig = float(cfg["source"].get("f0", 0.0))
    if f0_sig > 0.0:
        lambda_s = float(mat_props["cs"]) / f0_sig
        pts_per_elem = float(order + 1)
        ppw_x = pts_per_elem * (lambda_s / dx_nom)
        ppw_y = pts_per_elem * (lambda_s / dy_nom)
        ppw_min = min(ppw_x, ppw_y)
        print(
            "[lamb_wave_highorder_mesh/dispersion] "
            f"cs={mat_props['cs']:.6g} m/s, f0={f0_sig:.6g} Hz, lambda_s={lambda_s:.6g} m, "
            f"points_per_element={order+1}, dx_nom={dx_nom:.6g}, dy_nom={dy_nom:.6g}, "
            f"ppw_x={ppw_x:.3f}, ppw_y={ppw_y:.3f}, ppw_min={ppw_min:.3f}"
        )
    else:
        print(
            "[lamb_wave_highorder_mesh/dispersion] "
            f"f0={f0_sig:.6g} Hz is not positive; points-per-wavelength not computed"
        )
    scfg = cfg["solver"]
    solver = SGSolver(kim_beta=float(scfg["kim_beta"]), kim_gamma=float(scfg["kim_gamma"]))

    t_compile_start = time.perf_counter()
    model = SGModel(mesh, material, solver)
    t_compile_end = time.perf_counter()
    state["t_compile_start"] = t_compile_start
    state["t_compile_end"] = t_compile_end

    dt_cfg = float(cfg["time"].get("dt", 0.0))
    if dt_cfg > 0.0:
        model.dt = dt_cfg
    else:
        model.solver.compute_optimal_dt(
            dividend=t_end - t_begin,
            safety=float(cfg["time"].get("dt_safety", 0.5)),
        )

    dt = float(model.dt)
    steps_total = int(round((t_end - t_begin) / dt))

    xs = nodes_coords[:, 0]
    ys = nodes_coords[:, 1]
    x_min = float(np.min(xs))
    x_max = float(np.max(xs))
    y_min = float(np.min(ys))
    y_max = float(np.max(ys))
    tol = 1e-9 + 1e-6 * max(1.0, abs(x_max - x_min), abs(y_max - y_min))

    state["nodes_coords"] = nodes_coords_t.copy()
    state["N"] = n_nodes
    state["dt"] = dt
    state["steps"] = steps_total
    state["t_begin"] = t_begin
    state["t_end"] = t_end
    state["domain_bbox"] = (x_min, x_max, y_min, y_max)
    state["origin"] = (x_min, y_min)
    zone_cfg = cfg.get("receivers", {}).get("zone_energy_lb", {})
    zone_radius = float(zone_cfg.get("radius", 50.0))
    # Compatibility: keep config key "radius", but use it as square side length from origin.
    zone_size = zone_radius
    zone_nodes = np.flatnonzero(
        (xs >= x_min - tol)
        & (ys >= y_min - tol)
        & (xs <= x_min + zone_size + tol)
        & (ys <= y_min + zone_size + tol)
    ).astype(int)
    state["zone_energy_nodes"] = zone_nodes
    state["zone_energy_lb_coords"] = nodes_coords[zone_nodes] if zone_nodes.size else np.zeros((0, 2), dtype=float)
    state["zone_energy_square"] = {"origin": (x_min, y_min), "size": zone_size}
    zone_rb_cfg = cfg.get("receivers", {}).get("zone_energy_rb", {})
    zone_rb_size = float(zone_rb_cfg.get("radius", zone_size))
    zone_rb_x0 = x_max - zone_rb_size
    zone_rb_y0 = y_min
    zone_rb_nodes = np.flatnonzero(
        (xs >= zone_rb_x0 - tol)
        & (ys >= zone_rb_y0 - tol)
        & (xs <= x_max + tol)
        & (ys <= zone_rb_y0 + zone_rb_size + tol)
    ).astype(int)
    state["zone_energy_rb_nodes"] = zone_rb_nodes
    state["zone_energy_rb_coords"] = nodes_coords[zone_rb_nodes] if zone_rb_nodes.size else np.zeros((0, 2), dtype=float)
    state["zone_energy_rb_square"] = {"origin": (zone_rb_x0, zone_rb_y0), "size": zone_rb_size}

    # Source node at left boundary with configurable vertical coordinate
    source_cfg = cfg["source"]

    src_x = float(source_cfg.get("x", x_min))
    src_x = min(max(src_x, x_min), x_max)
    src_y = float(source_cfg.get("y", y_min))
    src_y = min(max(src_y, y_min), y_max)

    # Regular field sampling grid (independent from GLL nodes)
    field_cfg = cfg.get("receivers", {}).get("v_field", {})
    field_grid_cfg = field_cfg.get("grid", {})
    f_nx = int(field_grid_cfg.get("Nx", 160))
    f_ny = int(field_grid_cfg.get("Ny", 160))
    f_x = np.linspace(x_min, x_max, f_nx)
    f_y = np.linspace(y_min, y_max, f_ny)
    f_X, f_Y = np.meshgrid(f_x, f_y)
    f_coords = np.column_stack((f_X.ravel(), f_Y.ravel()))
    sens_nodes_field, sens_frame_field, sens_weights_field = mesh_sampling_receivers(
        mesh,
        f_coords,
        extrapolation=False,
        dim=2,
    )
    state["field_grid"] = {"Nx": f_nx, "Ny": f_ny, "x": f_x, "y": f_y, "coords": f_coords}

    # Uniform seismogram along x-axis (y = 0 == y_min)
    seismo_cfg = cfg.get("receivers", {}).get("seismo", {})
    seismo_grid_cfg = seismo_cfg.get("grid", {})
    n_sensors = int(seismo_grid_cfg.get("n_sensors", 200))
    seismo_x = np.linspace(x_min, x_max, n_sensors)
    seismo_coords = np.zeros((n_sensors, 2), dtype=float)
    seismo_coords[:, 0] = seismo_x
    seismo_coords[:, 1] = y_min
    sens_nodes_seis, sens_frame_seis, sens_weights_seis = mesh_sampling_receivers(
        mesh,
        seismo_coords,
        extrapolation=False,
        dim=2,
    )
    state["seismo_x"] = seismo_x

    src_cfg_local = dict(source_cfg)
    src_cfg_local["x"] = float(src_x)
    src_cfg_local["y"] = float(src_y)
    src_info = add_source_condition_nearest_node(
        model=model,
        mesh=mesh,
        source_cfg=src_cfg_local,
        t_begin=t_begin,
        dt=dt,
        x_min=x_min,
        x_max=x_max,
        y_min=y_min,
        y_max=y_max,
    )
    src_nid = int(src_info["src_nid"])
    src_nodes = np.asarray(src_info["src_nodes"], dtype=int)
    source_type = str(src_info["source_type"])
    state["src_nid"] = src_nid
    state["src_coord"] = np.asarray(src_info["src_coord"], dtype=float).copy()

    # Dirichlet conditions by geometric filters (robust for distorted GLL nodes)
    left_nodes = np.flatnonzero(np.abs(xs - x_min) <= tol).astype(int)
    bottom_nodes = np.flatnonzero(np.abs(ys - y_min) <= tol).astype(int)
    c_cfg = cfg.get("constraints", {})
    if bool(c_cfg.get("exclude_source_from_dirichle", True)):
        bottom_nodes = bottom_nodes[~np.isin(bottom_nodes, src_nodes)]
        left_nodes = left_nodes[~np.isin(left_nodes, src_nodes)]
        state["source_bottom_uy_excluded"] = True
    else:
        state["source_bottom_uy_excluded"] = False
    state["bottom_uy_enabled"] = bool(c_cfg.get("bottom_uy_enabled", False))

    if left_nodes.size > 0:
        model.conditions.append(
            SGConditionModel(
                "dn_ux_left",
                family_code=COND_FAM_DIRICHLET,
                type_code=COND_CODE_DN_UX,
                begin=t_begin,
                end=t_end,
                domain=left_nodes,
                domain_space="N",
                data=np.zeros((left_nodes.size, 1, 1), dtype=float),
                interp_degree=0,
            )
        )

    if state["bottom_uy_enabled"] and bottom_nodes.size > 0:
        model.conditions.append(
            SGConditionModel(
                "dn_uy_bottom",
                family_code=COND_FAM_DIRICHLET,
                type_code=COND_CODE_DN_UY,
                begin=t_begin,
                end=t_end,
                domain=bottom_nodes,
                domain_space="N",
                data=np.zeros((bottom_nodes.size, 1, 1), dtype=float),
                interp_degree=0,
            )
        )

    # Absorbing boundaries on right/top: mass damping layer + ABC (analog of lamb_wave_energy)
    damping_cfg = cfg.get("damping", {})
    if bool(damping_cfg.get("enabled", False)):
        cond_layer = _build_mass_damping_layer_condition(
            mesh=mesh,
            material=material,
            layer=float(damping_cfg.get("layer", 0.0)),
            reflection=float(damping_cfg.get("reflection", 1e-6)),
            t_begin=t_begin,
            t_end=t_end,
        )
        if cond_layer is not None:
            model.conditions.append(cond_layer)

    abc_cfg = cfg.get("abc", {})
    if bool(abc_cfg.get("enabled", False)):
        E = float(mat_props["E"])
        nu = float(mat_props["nu"])
        rho = float(mat_props["rho"])
        mu = E / (2.0 * (1.0 + nu))
        lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
        cp = np.sqrt((lam + 2.0 * mu) / rho)
        cs = np.sqrt(mu / rho)
        abc_data_value = np.array([rho * cp, rho * cs], dtype=float)

        for tag_id, edge_name in ((2, "right"), (3, "top")):
            edge_elems = np.asarray(mesh.elements_filter(dim=1, tag_id=tag_id), dtype=int)
            if edge_elems.size == 0:
                continue
            e1_offsets = np.asarray(mesh.elements[1]["nodes_offsets"], dtype=int)
            enids = []
            for eid in edge_elems:
                if eid < 0 or eid + 1 >= e1_offsets.size:
                    continue
                start = e1_offsets[eid]
                end = e1_offsets[eid + 1]
                enids.extend(range(start, end))
            edge_enids = np.asarray(enids, dtype=int)
            if edge_enids.size == 0:
                continue
            abc_data = np.tile(abc_data_value.reshape(1, 1, 2), (edge_enids.size, 1, 1))
            model.conditions.append(
                SGConditionModel(
                    f"abc_{edge_name}",
                    family_code=COND_FAM_ELEM_1D,
                    type_code=COND_CODE_E1N_ABC,
                    begin=t_begin,
                    end=t_end,
                    domain=edge_enids,
                    domain_space="E1N",
                    data=abc_data,
                    interp_degree=0,
                )
            )

    # Receivers
    rcfg = cfg.get("receivers", {})
    graph_steps = rec_steps_from_dt(t_begin, t_end, float(rcfg.get("energy_graph", {}).get("dt_frame", 0.0)), dt)
    field_steps = rec_steps_from_dt(t_begin, t_end, float(rcfg.get("v_field", {}).get("dt_frame", 0.0)), dt)
    seismo_steps = rec_steps_from_dt(t_begin, t_end, float(rcfg.get("seismo", {}).get("dt_frame", 0.0)), dt)
    zone_energy_steps = rec_steps_from_dt(t_begin, t_end, float(rcfg.get("zone_energy_lb", {}).get("dt_frame", 0.0)), dt)

    n_field_points = int(f_coords.shape[0])

    def on_graph(frame: np.ndarray, frame_id: int, frame_time: float, receiver: SGReceiverModel, model_: SGModel):
        item = (float(frame_time), float(frame[0]), float(frame[1]), float(frame[2]))
        state["hist_graph"].append(item)
        _save_progress_tick(state, float(frame_time))
        q = state.get("q_graph")
        if q is not None:
            q.put(item, block=True)

    def on_field(frame: np.ndarray, frame_id: int, frame_time: float, receiver: SGReceiverModel, model_: SGModel):
        data = frame.reshape(4, n_field_points)
        vx = data[2, :].astype(float)
        vy = data[3, :].astype(float)
        vmag = np.sqrt(vx * vx + vy * vy)
        item = (float(frame_time), vmag)
        state["hist_field"].append(item)
        q = state.get("q_field")
        if q is not None:
            q.put(item, block=True)
        state["last_field_time"] = float(frame_time)
        state["last_field_frame"] = int(frame_id)

    def on_seismo(frame: np.ndarray, frame_id: int, frame_time: float, receiver: SGReceiverModel, model_: SGModel):
        data = frame.reshape(6, n_sensors)
        vx = data[0, :].astype(float)
        vy = data[1, :].astype(float)
        item = (float(frame_time), vx, vy)
        state["hist_seismo"].append(item)
        state["hist_dispersion"].append(item)
        q = state.get("q_seismo")
        if q is not None:
            q.put(item, block=True)
        hs = _hs_from_receiver_frame(data[2:, :].ravel(), n_sensors)
        item_hs = (float(frame_time), hs)
        state["hist_seismo_hs"].append(item_hs)
        q = state.get("q_seismo_hs")
        if q is not None:
            q.put(item_hs, block=True)

    n_zone_lb_points = int(zone_nodes.size)
    n_zone_rb_points = int(zone_rb_nodes.size)

    def _make_zone_energy_onframe(*, n_points: int, hist_key: str, q_key: str):
        def _on_zone_energy(frame: np.ndarray, frame_id: int, frame_time: float, receiver: SGReceiverModel, model_: SGModel):
            hs_abs, hs_abs_max, h_sum = _zone_energy_metrics_from_receiver_frame(frame, n_points)
            # item = (time, hs_abs_field, max_abs_hs, sum_H)
            item = (float(frame_time), hs_abs, hs_abs_max, h_sum)
            state[hist_key].append(item)
            q = state.get(q_key)
            if q is not None:
                q.put(item, block=True)
        return _on_zone_energy

    on_zone_energy_lb = _make_zone_energy_onframe(
        n_points=n_zone_lb_points,
        hist_key="hist_zone_energy",
        q_key="q_zone_energy",
    )
    on_zone_energy_rb = _make_zone_energy_onframe(
        n_points=n_zone_rb_points,
        hist_key="hist_zone_energy_rb",
        q_key="q_zone_energy_rb",
    )

    model.receivers.append(
        SGReceiverModel(
            "energy_graph",
            begin=t_begin,
            end=t_end,
            steps=graph_steps,
            components=np.array([STATE_CODE_KIN_ENERGY, STATE_CODE_F_INT_POT_ENERGY, STATE_CODE_F_EXT_POT_ENERGY], dtype=int),
            sens_nodes=np.arange(n_nodes, dtype=int),
            sens_frame=np.zeros(n_nodes, dtype=int),
            sens_weights=np.ones(n_nodes, dtype=float),
            onframe=on_graph,
        )
    )

    model.receivers.append(
        SGReceiverModel(
            "v_field",
            begin=t_begin,
            end=t_end,
            steps=field_steps,
            components=np.array([STATE_CODE_X, STATE_CODE_Y, STATE_CODE_VX, STATE_CODE_VY], dtype=int),
            sens_nodes=sens_nodes_field,
            sens_frame=sens_frame_field,
            sens_weights=sens_weights_field,
            onframe=on_field,
        )
    )

    model.receivers.append(
        SGReceiverModel(
            "seismo",
            begin=t_begin,
            end=t_end,
            steps=seismo_steps,
            components=np.array(
                [
                    STATE_CODE_VX,
                    STATE_CODE_VY,
                    STATE_CODE_KIN_ENERGY,
                    STATE_CODE_F_INT_POT_ENERGY,
                    STATE_CODE_F_EXT_POT_ENERGY,
                    STATE_CODE_SIZE,
                ],
                dtype=int,
            ),
            sens_nodes=sens_nodes_seis,
            sens_frame=sens_frame_seis,
            sens_weights=sens_weights_seis,
            onframe=on_seismo,
        )
    )

    max_tick = int(np.floor((t_end - t_begin) / dt + 1e-12))

    if zone_nodes.size > 0:
        zlb_cfg = rcfg.get("zone_energy_lb", {})
        req_begin_lb = float(zlb_cfg.get("t_begin", t_begin))
        req_end_lb = float(zlb_cfg.get("t_end", t_end))
        first_tick_lb = int(np.ceil((req_begin_lb - t_begin) / dt - 1e-12))
        last_tick_lb = int(np.floor((req_end_lb - t_begin) / dt + 1e-12))
        first_tick_lb = max(0, first_tick_lb)
        last_tick_lb = min(max_tick, last_tick_lb)
        if last_tick_lb >= first_tick_lb:
            lb_begin = t_begin + first_tick_lb * dt
            lb_end = t_begin + last_tick_lb * dt
            lb_steps = last_tick_lb - first_tick_lb + 1 if float(zlb_cfg.get("dt_frame", 0.0)) == 0.0 else zone_energy_steps
            state["zone_energy_lb_window"] = (lb_begin, lb_end)
            state["zone_energy_lb_window_requested"] = (req_begin_lb, req_end_lb)
            model.receivers.append(
                SGReceiverModel(
                    "zone_energy_lb",
                    begin=lb_begin,
                    end=lb_end,
                    steps=lb_steps,
                    components=np.array([
                        STATE_CODE_KIN_ENERGY,
                        STATE_CODE_F_INT_POT_ENERGY,
                        STATE_CODE_F_EXT_POT_ENERGY,
                        STATE_CODE_SIZE,
                    ], dtype=int),
                    sens_nodes=np.asarray(zone_nodes, dtype=int),
                    sens_frame=np.arange(zone_nodes.size, dtype=int),
                    sens_weights=np.ones(zone_nodes.size, dtype=float),
                    onframe=on_zone_energy_lb,
                )
            )

    if zone_rb_nodes.size > 0:
        zrb_cfg = rcfg.get("zone_energy_rb", {})
        req_begin_rb = float(zrb_cfg.get("t_begin", 0.0))
        req_end_rb = float(zrb_cfg.get("t_end", 0.3))
        first_tick_rb = int(np.ceil((req_begin_rb - t_begin) / dt - 1e-12))
        last_tick_rb = int(np.floor((req_end_rb - t_begin) / dt + 1e-12))
        first_tick_rb = max(0, first_tick_rb)
        last_tick_rb = min(max_tick, last_tick_rb)
        if last_tick_rb >= first_tick_rb:
            rb_begin = t_begin + first_tick_rb * dt
            rb_end = t_begin + last_tick_rb * dt
            rb_steps = last_tick_rb - first_tick_rb + 1
            state["zone_energy_rb_window"] = (rb_begin, rb_end)
            state["zone_energy_rb_window_requested"] = (req_begin_rb, req_end_rb)
            model.receivers.append(
                SGReceiverModel(
                    "zone_energy_rb",
                    begin=rb_begin,
                    end=rb_end,
                    steps=rb_steps,
                    components=np.array([
                        STATE_CODE_KIN_ENERGY,
                        STATE_CODE_F_INT_POT_ENERGY,
                        STATE_CODE_F_EXT_POT_ENERGY,
                        STATE_CODE_SIZE,
                    ], dtype=int),
                    sens_nodes=np.asarray(zone_rb_nodes, dtype=int),
                    sens_frame=np.arange(zone_rb_nodes.size, dtype=int),
                    sens_weights=np.ones(zone_rb_nodes.size, dtype=float),
                    onframe=on_zone_energy_rb,
                )
            )

    print(
        "[corner_dirichlet] built "
        f"N={n_nodes} dt={dt:.6e} steps={steps_total} "
        f"field_pts={n_field_points} seismo_pts={n_sensors} "
        f"zone_nodes={zone_nodes.size} zone_square_size={zone_size:.3f} "
        f"zone_rb_nodes={zone_rb_nodes.size} zone_rb_square_size={zone_rb_size:.3f} "
        f"zone_lb_win={state.get('zone_energy_lb_window', None)} "
        f"zone_rb_win={state.get('zone_energy_rb_window', None)} "
        f"src={tuple(np.round(state['src_coord'], 6))} src_type={source_type} "
        f"bottom_uy={state['bottom_uy_enabled']} bottom_source_free={state['source_bottom_uy_excluded']}"
    )
    return model


# ============================================================
# POST: build_stand
# ============================================================


def build_stand(cfg: Dict[str, Any], state: Dict[str, Any]) -> Dict[str, Any]:
    mode = str(cfg["mode"]).lower()
    assert mode in ("live", "save")
    disp_cfg = cfg.get("dispersion", {})

    if mode == "save":
        os.makedirs(cfg["output"]["dir"], exist_ok=True)
        out_path = os.path.join(cfg["output"]["dir"], str(cfg["output"]["stand_png"]))

        def start(_handle):
            return None

        def finalize():
            if not (state["hist_field"] or state["hist_seismo"] or state["hist_seismo_hs"] or state["hist_graph"] or state["hist_zone_energy"] or state["hist_zone_energy_rb"]):
                print("[corner_dirichlet/save] no frames collected")
                return {}
            _save_progress_finish(state)
            _render_summary_figure(cfg, state, out_path)
            export_info = _render_panels_and_npz(cfg, state)
            print(f"[corner_dirichlet/save] saved: {out_path}")
            return {
                "frames_graph": len(state["hist_graph"]),
                "frames_field": len(state["hist_field"]),
                "frames_seismo": len(state["hist_seismo"]),
                "frames_seismo_hs": len(state["hist_seismo_hs"]),
                "frames_zone_energy": len(state["hist_zone_energy"]),
                "frames_zone_energy_rb": len(state["hist_zone_energy_rb"]),
                "panels_count": int(export_info.get("panels_count", 0)),
                "panel_dir": str(export_info.get("panel_dir", "")),
                "npz_dir": str(export_info.get("npz_dir", "")),
            }

        return {"start": start, "finalize": finalize}

    axes_cfg = cfg.get("axes", {})
    field_grid = state["field_grid"]
    zone_lb_coords = np.asarray(state.get("zone_energy_lb_coords", np.zeros((0, 2))), dtype=float)
    zone_rb_coords = np.asarray(state.get("zone_energy_rb_coords", np.zeros((0, 2))), dtype=float)
    seismo_x = np.asarray(state.get("seismo_x", np.array([], dtype=float)), dtype=float)

    t_begin = float(state["t_begin"])
    t_end = float(state["t_end"])
    dt = float(state["dt"])
    steps_total = int(state["steps"])

    fig, axs = plt.subplots(3, 4, figsize=(24, 15))
    fig.suptitle(_stand_global_title(), fontsize=12)
    plt.subplots_adjust(hspace=0.32, wspace=0.28, bottom=0.06, top=0.94)

    ax_field_v = axs[0, 0]
    ax_seis_uniform = axs[1, 0]
    ax_seis_hs = axs[2, 0]

    ax_field_hs_lb = axs[0, 1]
    ax_disp_slot = axs[0, 2]
    ax_field_hs_rb = axs[0, 3]

    ax_h_zone_lb = axs[1, 1]
    ax_h_global = axs[1, 2]
    ax_h_zone_rb = axs[1, 3]

    ax_e_zone_lb = axs[2, 1]
    ax_l_global = axs[2, 2]
    ax_e_zone_rb = axs[2, 3]


    # Field panel (regular grid image)
    f_nx = int(field_grid["Nx"])
    f_ny = int(field_grid["Ny"])
    f_x = np.asarray(field_grid["x"], dtype=float)
    f_y = np.asarray(field_grid["y"], dtype=float)
    field_extent = [float(f_x[0]), float(f_x[-1]), float(f_y[0]), float(f_y[-1])]
    field_v_cfg = axes_cfg.get("field_v", {})
    field_im_v = ax_field_v.imshow(
        np.zeros((f_ny, f_nx), dtype=float),
        origin="lower",
        extent=field_extent,
        aspect="equal",
        cmap=str(field_v_cfg.get("cmap", "viridis")),
        interpolation="bilinear",
        vmin=float(field_v_cfg.get("scale_min", 0.0)) if field_v_cfg.get("scale_min") is not None else None,
        vmax=float(field_v_cfg.get("scale_max")) if field_v_cfg.get("scale_max") is not None else None,
    )
    ax_field_v.set_title("Field |v|(x,y)")
    ax_field_v.set_xlabel("x")
    ax_field_v.set_ylabel("y")
    cbar_field_v = plt.colorbar(field_im_v, ax=ax_field_v)
    cbar_field_v.set_label("|v|")

    def _init_zone_hs_field(ax, coords: np.ndarray, axis_key: str, title: str):
        z_cfg = axes_cfg.get(axis_key, {})
        colors = np.zeros(coords.shape[0], dtype=float) if coords.size else np.zeros(1, dtype=float)
        x = coords[:, 0] if coords.size else np.zeros(1, dtype=float)
        y = coords[:, 1] if coords.size else np.zeros(1, dtype=float)
        im = ax.scatter(
            x,
            y,
            c=colors,
            s=7,
            cmap=str(z_cfg.get("cmap", "inferno")),
            vmin=float(z_cfg.get("scale_min")) if z_cfg.get("scale_min") is not None else None,
            vmax=float(z_cfg.get("scale_max")) if z_cfg.get("scale_max") is not None else None,
        )
        ax.set_title(title)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_aspect("equal", adjustable="box")
        if coords.size:
            xmin = float(np.nanmin(coords[:, 0]))
            xmax = float(np.nanmax(coords[:, 0]))
            ymin = float(np.nanmin(coords[:, 1]))
            ymax = float(np.nanmax(coords[:, 1]))
            ax.set_xlim(xmin, xmax if xmax > xmin else xmin + 1e-9)
            ax.set_ylim(ymin, ymax if ymax > ymin else ymin + 1e-9)
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label("Hs = H / STATE_CODE_SIZE")
        return im

    field_im_hs_lb = _init_zone_hs_field(ax_field_hs_lb, zone_lb_coords, "field_hs_lb", "Field Hs LB")
    field_im_hs_rb = _init_zone_hs_field(ax_field_hs_rb, zone_rb_coords, "field_hs_rb", "Field Hs RB")

    src_coord = np.asarray(state.get("src_coord", np.zeros(2)), dtype=float)
    ax_field_v.plot([float(src_coord[0])], [float(src_coord[1])], marker="o", markersize=4, color="red")
    qsz = state.get("zone_energy_square")
    if qsz is not None:
        x0, y0 = float(qsz["origin"][0]), float(qsz["origin"][1])
        s = float(qsz["size"])
        ax_field_v.plot([x0, x0 + s, x0 + s, x0, x0], [y0, y0, y0 + s, y0 + s, y0], color="white", linewidth=1.2)
    qsz_rb = state.get("zone_energy_rb_square")
    if qsz_rb is not None:
        x0, y0 = float(qsz_rb["origin"][0]), float(qsz_rb["origin"][1])
        s = float(qsz_rb["size"])
        ax_field_v.plot([x0, x0 + s, x0 + s, x0, x0], [y0, y0, y0 + s, y0 + s, y0], color="cyan", linewidth=1.2)

    # Seismogram panels
    seismo_cfg = axes_cfg.get("seismo", {})
    seismo_comp = str(seismo_cfg.get("component", "vx")).lower()
    seismo_hs_cfg = axes_cfg.get("seismo_hs", {})

    seis_im = ax_seis_uniform.imshow(
        np.zeros((1, max(1, seismo_x.size)), dtype=float),
        origin="lower",
        aspect="auto",
        cmap=str(seismo_cfg.get("cmap", "RdBu")),
        extent=[float(np.min(seismo_x)) if seismo_x.size else 0.0,
                float(np.max(seismo_x)) if seismo_x.size else 1.0,
                t_begin,
                t_begin + 1e-6],
        interpolation="nearest",
    )
    ax_seis_uniform.set_title(f"Seismogram {seismo_comp.upper()}(x,t), sampled @ y=y_min")
    ax_seis_uniform.set_xlabel("x")
    ax_seis_uniform.set_ylabel("t")
    cbar_seis = plt.colorbar(seis_im, ax=ax_seis_uniform)
    cbar_seis.set_label(seismo_comp)

    seis_hs_im = ax_seis_hs.imshow(
        np.zeros((1, max(1, seismo_x.size)), dtype=float),
        origin="lower",
        aspect="auto",
        cmap=str(seismo_hs_cfg.get("cmap", "inferno")),
        extent=[float(np.min(seismo_x)) if seismo_x.size else 0.0,
                float(np.max(seismo_x)) if seismo_x.size else 1.0,
                t_begin,
                t_begin + 1e-6],
        interpolation="nearest",
    )
    ax_seis_hs.set_title("Seismogram Hs(x,t), sampled @ y=y_min")
    ax_seis_hs.set_xlabel("x")
    ax_seis_hs.set_ylabel("t")
    cbar_seis_hs = plt.colorbar(seis_hs_im, ax=ax_seis_hs)
    cbar_seis_hs.set_label("Hs")

    ax_h_zone_lb.set_title("Graph max |Hs|(t) LB")
    ax_h_zone_lb.set_xlabel("t")
    ax_h_zone_lb.set_ylabel("max |Hs|")
    ax_h_zone_lb.grid(True, alpha=0.3)
    line_h_zone, = ax_h_zone_lb.plot([], [], color="tab:red", linewidth=1.7)

    ax_h_zone_rb.set_title("Graph max |Hs|(t) RB")
    ax_h_zone_rb.set_xlabel("t")
    ax_h_zone_rb.set_ylabel("max |Hs|")
    ax_h_zone_rb.grid(True, alpha=0.3)
    line_h_zone_rb, = ax_h_zone_rb.plot([], [], color="tab:red", linewidth=1.7)

    ax_h_global.set_title("Graph H(t) global")
    ax_h_global.set_xlabel("t")
    ax_h_global.set_ylabel("H")
    ax_h_global.grid(True, alpha=0.3)
    line_h_global, = ax_h_global.plot([], [], color="tab:green", linewidth=1.7)

    ax_e_zone_lb.set_title("Graph ∫Hs dA(t) LB")
    ax_e_zone_lb.set_xlabel("t")
    ax_e_zone_lb.set_ylabel("∫Hs dA")
    ax_e_zone_lb.grid(True, alpha=0.3)
    line_e_zone, = ax_e_zone_lb.plot([], [], color="tab:blue", linewidth=1.7)

    ax_l_global.set_title("Graph L(t) global")
    ax_l_global.set_xlabel("t")
    ax_l_global.set_ylabel("L")
    ax_l_global.grid(True, alpha=0.3)
    line_l_global, = ax_l_global.plot([], [], color="tab:purple", linewidth=1.7)

    # Dispersion panel in former CB slot
    v_min = float(disp_cfg.get("v_min", 0.0))
    v_max = float(disp_cfg.get("v_max", 2000.0))
    f_max = float(disp_cfg.get("f_max", 150.0))
    ax_disp_slot.set_title("Dispersion |v|(f,v)")
    ax_disp_slot.set_xlabel("Frequency (Hz)")
    ax_disp_slot.set_ylabel("Phase velocity (m/s)")
    disp_cfg_axis = axes_cfg.get("dispersion_v", {})
    disp_im_slot = ax_disp_slot.imshow(
        np.zeros((10, 10), dtype=float),
        origin="lower",
        aspect="auto",
        cmap=str(disp_cfg_axis.get("cmap", "jet")),
        extent=[0.0, f_max, v_min, v_max],
        interpolation="bilinear",
    )
    plt.colorbar(disp_im_slot, ax=ax_disp_slot, label="Amplitude")

    ax_e_zone_rb.set_title("Graph ∫Hs dA(t) RB")
    ax_e_zone_rb.set_xlabel("t")
    ax_e_zone_rb.set_ylabel("∫Hs dA")
    ax_e_zone_rb.grid(True, alpha=0.3)
    line_e_zone_rb, = ax_e_zone_rb.plot([], [], color="tab:blue", linewidth=1.7)

    status_text = fig.text(0.5, 0.02, "", ha="center", va="center", fontsize=10)
    runtime = {
        "wall_start": time.time(),
        "ui_prev": None,
        "last_t": t_begin,
        "last_frame_dt": 0.0,
        "frame_counter": 0,
        "disp_failures": 0,
        "disp_seismo_accum": 0,
    }
    enable_h_graph_update = bool(cfg.get("live", {}).get("enable_h_graph_update", True))
    enable_dispersion_update = bool(cfg.get("live", {}).get("enable_dispersion_update", False))

    def update(_):
        runtime["frame_counter"] += 1
        graph_changed = False
        field_changed = False
        seismo_changed = False
        seismo_hs_changed = False
        zone_energy_changed = False
        zone_energy_rb_changed = False
        seismo_new_frames = 0
        last_field = None
        last_zone_hs_lb = None
        last_zone_hs_rb = None

        q_graph = state.get("q_graph")
        if q_graph is not None:
            try:
                while True:
                    _item = q_graph.get_nowait()
                    if enable_h_graph_update:
                        graph_changed = True
            except Empty:
                pass

        q_field = state.get("q_field")
        if q_field is not None:
            try:
                while True:
                    last_field = q_field.get_nowait()
                    field_changed = True
            except Empty:
                pass

        q_seismo = state.get("q_seismo")
        if q_seismo is not None:
            try:
                while True:
                    q_seismo.get_nowait()
                    seismo_changed = True
                    seismo_new_frames += 1
            except Empty:
                pass

        q_seismo_hs = state.get("q_seismo_hs")
        if q_seismo_hs is not None:
            try:
                while True:
                    q_seismo_hs.get_nowait()
                    seismo_hs_changed = True
            except Empty:
                pass

        q_zone_energy = state.get("q_zone_energy")
        if q_zone_energy is not None:
            try:
                while True:
                    last_zone_hs_lb = q_zone_energy.get_nowait()
                    zone_energy_changed = True
            except Empty:
                pass

        q_zone_energy_rb = state.get("q_zone_energy_rb")
        if q_zone_energy_rb is not None:
            try:
                while True:
                    last_zone_hs_rb = q_zone_energy_rb.get_nowait()
                    zone_energy_rb_changed = True
            except Empty:
                pass

        if field_changed and last_field is not None:
            t_f, vmag = last_field
            if np.asarray(vmag).size == f_nx * f_ny:
                field_im_v.set_data(np.asarray(vmag, dtype=float).reshape(f_ny, f_nx))
                if bool(field_v_cfg.get("scale_from_history", False)) and state["hist_field"]:
                    hist_vals = np.vstack([np.asarray(h[1], dtype=float) for h in state["hist_field"]])
                    # field is magnitude -> nonnegative, use custom one-sided range if axis not fixed
                    s_min = field_v_cfg.get("scale_min")
                    s_max = field_v_cfg.get("scale_max")
                    if s_min is None and s_max is None:
                        vmax = float(np.nanmax(hist_vals)) if hist_vals.size else 1.0
                        vmax = max(vmax, 1e-12)
                        field_im_v.set_clim(0.0, vmax)
                    else:
                        vmin = float(s_min) if s_min is not None else float(np.nanmin(hist_vals))
                        vmax = float(s_max) if s_max is not None else float(np.nanmax(hist_vals))
                        if vmax <= vmin:
                            vmax = vmin + 1e-12
                        field_im_v.set_clim(vmin, vmax)
            runtime["last_t"] = float(t_f)
            status_text.set_text(compose_status(runtime, t_begin, t_end, dt, steps_total, float(t_f)))

        if seismo_changed:
            hist_seis = state.get("hist_seismo", [])
            if hist_seis:
                times = np.asarray([h[0] for h in hist_seis], dtype=float)
                vals_x = np.vstack([np.asarray(h[1], dtype=float) for h in hist_seis])
                vals_y = np.vstack([np.asarray(h[2], dtype=float) for h in hist_seis])
                data = vals_x if seismo_comp == "vx" else vals_y
                seis_im.set_array(data)
                x_min = float(np.min(seismo_x)) if seismo_x.size else 0.0
                x_max = float(np.max(seismo_x)) if seismo_x.size else 1.0
                seis_im.set_extent([x_min, x_max, float(times[0]), float(times[-1])])
                vmin, vmax = _auto_clim(seismo_cfg, data)
                seis_im.set_clim(vmin, vmax)
                if not field_changed:
                    status_text.set_text(compose_status(runtime, t_begin, t_end, dt, steps_total, float(times[-1])))

        if seismo_hs_changed:
            hist_seis_hs = state.get("hist_seismo_hs", [])
            if hist_seis_hs:
                times_hs = np.asarray([h[0] for h in hist_seis_hs], dtype=float)
                data_hs = np.vstack([np.asarray(h[1], dtype=float) for h in hist_seis_hs])
                seis_hs_im.set_array(data_hs)
                x_min = float(np.min(seismo_x)) if seismo_x.size else 0.0
                x_max = float(np.max(seismo_x)) if seismo_x.size else 1.0
                seis_hs_im.set_extent([x_min, x_max, float(times_hs[0]), float(times_hs[-1])])
                vmin_hs, vmax_hs = _auto_clim(seismo_hs_cfg, data_hs)
                seis_hs_im.set_clim(vmin_hs, vmax_hs)
                if not (field_changed or seismo_changed):
                    status_text.set_text(compose_status(runtime, t_begin, t_end, dt, steps_total, float(times_hs[-1])))

        if enable_h_graph_update and graph_changed:
            ts_h, h = _graph_hist_to_h(state["hist_graph"])
            ts_l, l = _graph_hist_to_l(state["hist_graph"])
            if ts_h.size:
                line_h_global.set_data(ts_h, h)
                _set_line_xlim_with_window(
                    ax_h_global,
                    ts_h,
                    t_begin=t_begin,
                    t_end=t_end,
                    axis_cfg=axes_cfg.get("H_global", {}),
                )
                _set_line_ylim(
                    ax_h_global,
                    _windowed_y_for_axis(ts_h, h, t_begin=t_begin, t_end=t_end, axis_cfg=axes_cfg.get("H_global", {})),
                    axes_cfg.get("H_global", {}),
                )
            if ts_l.size:
                line_l_global.set_data(ts_l, l)
                _set_line_xlim_with_window(
                    ax_l_global,
                    ts_l,
                    t_begin=t_begin,
                    t_end=t_end,
                    axis_cfg=axes_cfg.get("L_global", axes_cfg.get("H_global", {})),
                )
                _set_line_ylim(
                    ax_l_global,
                    _windowed_y_for_axis(ts_l, l, t_begin=t_begin, t_end=t_end, axis_cfg=axes_cfg.get("L_global", axes_cfg.get("H_global", {}))),
                    axes_cfg.get("L_global", axes_cfg.get("H_global", {})),
                )

        if zone_energy_changed:
            ts_z, hs_max_z = _zone_hs_hist_to_time_max(state["hist_zone_energy"])
            if ts_z.size:
                line_h_zone.set_data(ts_z, hs_max_z)
                _set_line_xlim_with_window(ax_h_zone_lb, ts_z, t_begin=t_begin, t_end=t_end, axis_cfg=axes_cfg.get("H_zone_lb", {}))
                _set_line_ylim(
                    ax_h_zone_lb,
                    _windowed_y_for_axis(ts_z, hs_max_z, t_begin=t_begin, t_end=t_end, axis_cfg=axes_cfg.get("H_zone_lb", {})),
                    axes_cfg.get("H_zone_lb", {}),
                )
                ts_e, hs_int = _zone_hs_hist_to_time_integral(state["hist_zone_energy"])
                line_e_zone.set_data(ts_e, hs_int)
                _set_line_xlim_with_window(ax_e_zone_lb, ts_e, t_begin=t_begin, t_end=t_end, axis_cfg=axes_cfg.get("E_zone_lb", axes_cfg.get("H_zone_lb", {})))
                _set_line_ylim(
                    ax_e_zone_lb,
                    _windowed_y_for_axis(ts_e, hs_int, t_begin=t_begin, t_end=t_end, axis_cfg=axes_cfg.get("E_zone_lb", axes_cfg.get("H_zone_lb", {}))),
                    axes_cfg.get("E_zone_lb", axes_cfg.get("H_zone_lb", {})),
                )
            if last_zone_hs_lb is not None:
                t_z, hs_z, hs_z_max, _h_sum_z = last_zone_hs_lb
                hs_arr = np.asarray(hs_z, dtype=float)
                if hs_arr.size == zone_lb_coords.shape[0]:
                    field_im_hs_lb.set_array(hs_arr)
                    z_cfg = axes_cfg.get("field_hs_lb", {})
                    if bool(z_cfg.get("scale_from_history", False)) and state["hist_zone_energy"]:
                        clim_vals = np.vstack([np.asarray(h[1], dtype=float) for h in state["hist_zone_energy"]])
                    else:
                        clim_vals = hs_arr
                    vmin, vmax = _auto_clim(z_cfg, np.asarray(clim_vals, dtype=float))
                    field_im_hs_lb.set_clim(vmin, vmax)
                    ax_field_hs_lb.set_title(f"Field Hs LB, t={float(t_z):.4f}s, max|Hs|={float(hs_z_max):.3e}")
                if not (field_changed or seismo_changed or seismo_hs_changed):
                    status_text.set_text(compose_status(runtime, t_begin, t_end, dt, steps_total, float(ts_z[-1])))

        if zone_energy_rb_changed:
            ts_z_rb, hs_max_z_rb = _zone_hs_hist_to_time_max(state["hist_zone_energy_rb"])
            if ts_z_rb.size:
                line_h_zone_rb.set_data(ts_z_rb, hs_max_z_rb)
                _set_line_xlim_with_window(ax_h_zone_rb, ts_z_rb, t_begin=t_begin, t_end=t_end, axis_cfg=axes_cfg.get("H_zone_rb", axes_cfg.get("H_zone_lb", {})))
                _set_line_ylim(
                    ax_h_zone_rb,
                    _windowed_y_for_axis(ts_z_rb, hs_max_z_rb, t_begin=t_begin, t_end=t_end, axis_cfg=axes_cfg.get("H_zone_rb", axes_cfg.get("H_zone_lb", {}))),
                    axes_cfg.get("H_zone_rb", axes_cfg.get("H_zone_lb", {})),
                )
                ts_e_rb, hs_int_rb = _zone_hs_hist_to_time_integral(state["hist_zone_energy_rb"])
                line_e_zone_rb.set_data(ts_e_rb, hs_int_rb)
                _set_line_xlim_with_window(ax_e_zone_rb, ts_e_rb, t_begin=t_begin, t_end=t_end, axis_cfg=axes_cfg.get("E_zone_rb", axes_cfg.get("H_zone_rb", axes_cfg.get("H_zone_lb", {}))))
                _set_line_ylim(
                    ax_e_zone_rb,
                    _windowed_y_for_axis(ts_e_rb, hs_int_rb, t_begin=t_begin, t_end=t_end, axis_cfg=axes_cfg.get("E_zone_rb", axes_cfg.get("H_zone_rb", axes_cfg.get("H_zone_lb", {})))),
                    axes_cfg.get("E_zone_rb", axes_cfg.get("H_zone_rb", axes_cfg.get("H_zone_lb", {}))),
                )
            if last_zone_hs_rb is not None:
                t_z_rb, hs_z_rb, hs_z_rb_max, _h_sum_z_rb = last_zone_hs_rb
                hs_arr_rb = np.asarray(hs_z_rb, dtype=float)
                if hs_arr_rb.size == zone_rb_coords.shape[0]:
                    field_im_hs_rb.set_array(hs_arr_rb)
                    zrb_cfg = axes_cfg.get("field_hs_rb", {})
                    if bool(zrb_cfg.get("scale_from_history", False)) and state["hist_zone_energy_rb"]:
                        clim_vals_rb = np.vstack([np.asarray(h[1], dtype=float) for h in state["hist_zone_energy_rb"]])
                    else:
                        clim_vals_rb = hs_arr_rb
                    vmin_rb, vmax_rb = _auto_clim(zrb_cfg, np.asarray(clim_vals_rb, dtype=float))
                    field_im_hs_rb.set_clim(vmin_rb, vmax_rb)
                    ax_field_hs_rb.set_title(f"Field Hs RB, t={float(t_z_rb):.4f}s, max|Hs|={float(hs_z_rb_max):.3e}")
                if not (field_changed or seismo_changed or seismo_hs_changed or zone_energy_changed):
                    status_text.set_text(compose_status(runtime, t_begin, t_end, dt, steps_total, float(ts_z_rb[-1])))

        disp_interval = max(1, int(disp_cfg.get("update_interval_frames", 20)))
        if seismo_new_frames > 0:
            runtime["disp_seismo_accum"] += int(seismo_new_frames)
        if (
            enable_dispersion_update
            and bool(disp_cfg.get("enabled", True))
            and (runtime["disp_seismo_accum"] >= disp_interval)
        ):
            try:
                freqs, vs, image = _compute_dispersion_from_hist(state.get("hist_dispersion", []), seismo_x, disp_cfg)
                if image is not None:
                    disp_im_slot.set_data(image.T)
                    disp_im_slot.set_extent([float(freqs[0]), float(freqs[-1]), float(vs[0]), float(vs[-1])])
                    dcfg = axes_cfg.get("dispersion_v", {})
                    if dcfg.get("scale_min") is not None or dcfg.get("scale_max") is not None:
                        vmin = float(dcfg.get("scale_min", 0.0))
                        vmax = float(dcfg.get("scale_max", np.nanmax(image)))
                        if vmax <= vmin:
                            vmax = vmin + 1e-12
                        disp_im_slot.set_clim(vmin, vmax)
                    else:
                        disp_im_slot.set_clim(float(np.nanmin(image)), float(np.nanmax(image)) + 1e-12)
                runtime["disp_seismo_accum"] %= disp_interval
            except Exception as exc:
                runtime["disp_failures"] += 1
                if runtime["disp_failures"] <= 3:
                    print(f"[lamb_wave_highorder_mesh/dispersion] update error: {type(exc).__name__}: {exc}")

        if not (graph_changed or field_changed or seismo_changed or seismo_hs_changed or zone_energy_changed or zone_energy_rb_changed):
            return []

        return [
            field_im_v,
            seis_im,
            seis_hs_im,
            field_im_hs_lb,
            field_im_hs_rb,
            disp_im_slot,
            line_h_global,
            line_l_global,
            line_h_zone,
            line_h_zone_rb,
            line_e_zone,
            line_e_zone_rb,
            status_text,
        ]

    def start(handle):
        def on_close(_evt):
            for key in ("q_graph", "q_field", "q_seismo", "q_seismo_hs", "q_zone_energy", "q_zone_energy_rb"):
                q = state.get(key)
                if q is not None:
                    threading.Thread(
                        target=drain_queue_until_solver_stops,
                        args=(q, handle),
                        daemon=True,
                    ).start()
            try:
                handle.model.events.abort.set()
            except Exception:
                try:
                    threading.Thread(target=handle.terminate, daemon=True).start()
                except Exception:
                    pass

        fig.canvas.mpl_connect("close_event", on_close)
        state["_ani"] = FuncAnimation(
            fig,
            update,
            interval=int(cfg["live"].get("interval_ms", 20)),
            blit=False,
            cache_frame_data=False,
        )
        plt.show(block=True)

    def finalize():
        return {
            "frames_graph": len(state["hist_graph"]),
            "frames_field": len(state["hist_field"]),
            "frames_seismo": len(state["hist_seismo"]),
            "frames_seismo_hs": len(state["hist_seismo_hs"]),
            "frames_zone_energy": len(state["hist_zone_energy"]),
            "frames_zone_energy_rb": len(state["hist_zone_energy_rb"]),
        }

    return {"start": start, "finalize": finalize}


# ============================================================
# MAIN
# ============================================================


def main(model_cfg: Dict[str, Any], stand_cfg: Dict[str, Any]) -> Dict[str, Any]:
    mode = str(stand_cfg["mode"]).lower()
    assert mode in ("live", "save")

    t_start = time.perf_counter()
    state = build_state(model_cfg, stand_cfg)
    state["t_start"] = t_start
    model = build_model(model_cfg, state)
    stand = build_stand(stand_cfg, state)
    t_before_run = time.perf_counter()

    t_end = float(model_cfg["time"]["t_end"])
    t_compile_start = float(state.get("t_compile_start", t_before_run))
    t_compile_end = float(state.get("t_compile_end", t_before_run))
    print(
        "[corner_dirichlet/timing] "
        f"to_compile={max(0.0, t_compile_start - t_start):.3f}s | "
        f"compile={max(0.0, t_compile_end - t_compile_start):.3f}s | "
        f"to_run={max(0.0, t_before_run - t_compile_end):.3f}s"
    )

    if mode == "save":
        print("[corner_dirichlet] run sync (save)")
        sp = state.get("_save_progress")
        if isinstance(sp, dict):
            sp["enabled"] = True
            sp["next_pct"] = float(sp.get("step_pct", 5.0))
            sp["wall_start"] = time.perf_counter()
        model.run(time_end=t_end, sync=True)
        print(f"[corner_dirichlet] finished in {time.perf_counter() - t_start:.2f}s")
        return stand["finalize"]()

    print("[corner_dirichlet] run async (live)")
    handle = model.run(time_end=t_end, sync=False)
    stand["start"](handle)

    try:
        if not handle.poll():
            handle.terminate()
    except Exception:
        pass

    print(f"[corner_dirichlet] finished in {time.perf_counter() - t_start:.2f}s")
    return stand["finalize"]()


if __name__ == "__main__":
    if len(sys.argv) >= 2:
        stand_cfg["mode"] = sys.argv[1].strip().lower()
    main(model_cfg, stand_cfg)
