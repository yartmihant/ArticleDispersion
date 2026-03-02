import argparse
import copy
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

from semgpu.tools.seismic import mesh_sampling_receivers
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from semgpu.model import SGConditionModel, SGModel, SGReceiverModel
from semgpu.solvers import SGElasticKim2DPySolver as SGSolver
from semgpu.solvers.elastic_kim_2d_py.constants import (
    COND_CODE_DN_UX,
    COND_CODE_DN_UY,
    COND_CODE_DN_VY,
    COND_CODE_E1N_ABC,
    COND_CODE_E2N_POINT_PRESSURE,
    COND_CODE_NN_MASS_DAMPING,
    COND_CODE_NN_POINT_FORCE,
    COND_FAM_DIRICHLET,
    COND_FAM_ELEM_1D,
    COND_FAM_ELEM_2D,
    COND_FAM_NODE,
    STATE_CODE_F_EXT_POT_ENERGY,
    STATE_CODE_F_INT_POT_ENERGY,
    STATE_CODE_KIN_ENERGY,
    STATE_CODE_SIZE,
)
from semgpu.tools.material import build_homogeneous
from semgpu.tools.mesh import create_structured_rectangle_mesh
from semgpu.tools.lamb_conditions_common import add_source_condition_nearest_node


"""
Research scan of parameter K for the same physical setup and zone registration
as `test_plot_lamb_wave_highorder_mesh`, but without live stand visualization.
"""

N = 12
KIM = 0  # 0 -> kim_beta=0, 1 -> kim_beta=1/27

base_model_cfg: Dict[str, Any] = {
    "mesh": {
        "Lx": 360.0,
        "Ly": 360.0,
        "Ex": 360,  # overridden from K
        "Ey": 360,  # overridden from K
        "order": 2,  # overridden from K as 3*K-1
        "distortion": 0.0,
        "cx": 180.0,
        "cy": 180.0,
    },
    "material": {
        "rho": 2000.0,
        "cp": 1800.0,
        "cs": 540.0,
    },
    "solver": {"kim_beta": 1/27 if KIM == 1 else 0, "kim_gamma": 0.5},
    "time": {"t_begin": 0.0, "t_end": 0.30, "dt_safety": 0.5},
    "source": {
        "type": "E2N_POINT_PRESSURE_SAMPLING",   # NN_POINT_FORCE_NEAREST | NN_POINT_FORCE_SAMPLING | DN_VY_NEAREST | DN_UY_NEAREST | E2N_POINT_PRESSURE_NEAREST | E2N_POINT_PRESSURE_SAMPLING | E2N_VOLUME_PRESSURE
        "amp": 1.0e7,
        "f0": 30.0,
        "duration": 0.15,
        "steps": 256,
        "y": 0.0,
        "component": "y",  # x | y | xy
    },
    "constraints": {
        "bottom_uy_enabled": True,
        "exclude_source_from_bottom_uy": False,
    },
    "damping": {
        "enabled": False,
        "layer": 30.0,
        "reflection": 4.586801e-01,
        "power": 0.8498,
    },
    "abc": {"enabled": False},
    "receivers": {
        "zone_energy_lb": {
            "radius": 120.0,   # compatibility key name, used as square side size
            "dt_frame": 0.0,  # each solver tick
        },
        "zone_energy_rb": {
            "radius": 120.0,
            "t_begin": 0.0,
            "t_end": 0.1,
            "dt_frame": 0.0,
        },
    },
}


research_cfg: Dict[str, Any] = {
    "K_min": 1,
    "K_max": 10,
    "analysis": {
        # Subtle artifact metric is evaluated away from the source pulse.
        "lb_window": {"t_begin": 0.2, "t_end": 0.3},
        "rb_window": {"t_begin": 0.0, "t_end": 0.1},
    },
    "output": {
        "dir": os.path.join(os.path.dirname(__file__), f"research_lamb_wave_highorder_mesh_{N}_{KIM}"),
        "prefix_hs": f"Hsmax_zone_lb_vs_t_K_{N}_{KIM}",
        "prefix_hs_rb": f"Hsmax_zone_rb_vs_t_K_{N}_{KIM}",
        "summary_png": f"Hsmax_zone_lb_vs_K_{N}_{KIM}.png",
        "summary_png_rb": f"Hsmax_zone_rb_vs_K_{N}_{KIM}.png",
        "summary_csv": f"summary_max_abs_Hs_vs_K_{N}_{KIM}.csv",
    },
}


def _get_elastic_properties(props: Dict[str, float]) -> Dict[str, float]:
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


def _kim_to_beta(kim: int) -> float:
    kim_i = int(kim)
    if kim_i == 0:
        return 0.0
    if kim_i == 1:
        return 1.0 / 27.0
    raise ValueError(f"Unsupported Kim mode: {kim}. Expected 0 or 1.")


def _resolve_output_cfg(n_value: int, kim_value: int) -> Dict[str, str]:
    suffix = f"{int(n_value)}_{int(kim_value)}"
    return {
        "dir": os.path.join(os.path.dirname(__file__), f"research_lamb_wave_highorder_mesh_{suffix}"),
        "prefix_hs": f"Hsmax_zone_lb_vs_t_K_{suffix}",
        "prefix_hs_rb": f"Hsmax_zone_rb_vs_t_K_{suffix}",
        "summary_png": f"Hsmax_zone_lb_vs_K_{suffix}.png",
        "summary_png_rb": f"Hsmax_zone_rb_vs_K_{suffix}.png",
        "summary_csv": f"summary_max_abs_Hs_vs_K_{suffix}.csv",
    }



def _build_mass_damping_layer_condition(
    *,
    mesh,
    material,
    layer: float,
    reflection: float,
    power: float,
    t_begin: float,
    t_end: float,
) -> Optional[SGConditionModel]:
    L = float(layer)
    R = float(reflection)
    p = float(power)
    if L <= 0.0:
        return None
    if not (0.0 < R < 1.0):
        raise ValueError(f"reflection must be in (0,1), got {R}")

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
        raise RuntimeError("Damping layer: failed to map nid -> enid")

    names = material.names
    idx_rho = names.index("rho")
    idx_E = names.index("E")
    idx_nu = names.index("nu")
    rho = material.values[enid_sel, idx_rho].astype(float)
    E = material.values[enid_sel, idx_E].astype(float)
    nu = np.clip(material.values[enid_sel, idx_nu].astype(float), 0.0, 0.49)

    c_p = np.sqrt(np.maximum(E / rho * ((1.0 - nu) / (1.0 + nu) / (1.0 - 2.0 * nu)), 0.0))
    alpha_max = (2.0 * c_p / L) * float(np.log(1.0 / R))
    rr = l_right[node_ids] / L
    tt = l_top[node_ids] / L
    alpha_vals = alpha_max * (rr ** p + tt ** p)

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


def _build_zone_sampling_grid(
    *,
    mesh,
    x0: float,
    y0: float,
    size: float,
    nx_hint: int,
    ny_hint: int,
    x_span: float,
    y_span: float,
) -> Dict[str, Any]:
    nx = max(2, int(round(max(2, nx_hint) * size / max(x_span, 1e-12))))
    ny = max(2, int(round(max(2, ny_hint) * size / max(y_span, 1e-12))))
    gx = np.linspace(x0, x0 + size, nx)
    gy = np.linspace(y0, y0 + size, ny)
    XX, YY = np.meshgrid(gx, gy)
    coords = np.column_stack((XX.ravel(), YY.ravel()))
    sens_nodes, sens_frame, sens_weights = mesh_sampling_receivers(
        mesh,
        coords,
        extrapolation=False,
        dim=2,
    )
    return {
        "Nx": nx,
        "Ny": ny,
        "x": gx,
        "y": gy,
        "coords": coords,
        "sens_nodes": sens_nodes,
        "sens_frame": sens_frame,
        "sens_weights": sens_weights,
    }


def _hs_from_receiver_frame(frame: np.ndarray, n_points: int) -> np.ndarray:
    data = np.asarray(frame, dtype=float).reshape(4, n_points)
    h = data[0, :] + data[1, :] + data[2, :]
    size = data[3, :]
    denom = np.where(np.abs(size) > 1e-30, size, np.nan)
    hs = h / denom
    hs[~np.isfinite(hs)] = 0.0
    return hs


def _zone_hs_hist_to_arrays(
    hist: List[Tuple[int, float, np.ndarray, float]]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not hist:
        return (
            np.array([], dtype=int),
            np.array([], dtype=float),
            np.array([], dtype=float),
        )
    frame_ids = np.asarray([h[0] for h in hist], dtype=int)
    ts = np.asarray([h[1] for h in hist], dtype=float)
    hs_max = np.asarray([h[3] for h in hist], dtype=float)
    return frame_ids, ts, hs_max


def _window_series(
    t: np.ndarray,
    y: np.ndarray,
    *,
    t_begin: float,
    t_end: float,
) -> Tuple[np.ndarray, np.ndarray]:
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    if t.size == 0 or y.size == 0:
        return t, y
    mask = (t >= float(t_begin)) & (t <= float(t_end))
    if np.any(mask):
        return t[mask], y[mask]
    return np.array([], dtype=float), np.array([], dtype=float)


def _build_cfg_for_k(k: int, *, n_override: Optional[int] = None, kim_override: Optional[int] = None) -> Dict[str, Any]:
    if k < 1:
        raise ValueError("K must be >= 1")
    n_value = int(N if n_override is None else n_override)
    kim_value = int(KIM if kim_override is None else kim_override)
    if n_value < 1:
        raise ValueError("N must be >= 1")
    cfg = copy.deepcopy(base_model_cfg)
    cfg["mesh"]["Ex"] = max(1, int(cfg["mesh"]["Lx"]) // int(k) // int(n_value))
    cfg["mesh"]["Ey"] = max(1, int(cfg["mesh"]["Ly"]) // int(k) // int(n_value))
    cfg["mesh"]["order"] = 3 * int(k) - 1
    cfg["solver"]["kim_beta"] = float(_kim_to_beta(kim_value))
    cfg["_research_runtime"] = {"N": n_value, "Kim": kim_value}
    return cfg


def _build_model_and_state(cfg: Dict[str, Any]) -> Tuple[SGModel, Dict[str, Any]]:
    state: Dict[str, Any] = {"hist_zone_energy": [], "hist_zone_energy_rb": []}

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
    xs = nodes_coords[:, 0]
    ys = nodes_coords[:, 1]
    x_min, x_max = float(np.min(xs)), float(np.max(xs))
    y_min, y_max = float(np.min(ys)), float(np.max(ys))
    tol = 1e-9 + 1e-6 * max(1.0, abs(x_max - x_min), abs(y_max - y_min))

    mat_props = _get_elastic_properties(cfg["material"])
    material_cfg = {"rho": mat_props["rho"], "E": mat_props["E"], "nu": mat_props["nu"]}
    material = build_homogeneous(mesh, material_cfg)

    # Same ppw diagnostic as plot test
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

    scfg = cfg["solver"]
    solver = SGSolver(kim_beta=float(scfg["kim_beta"]), kim_gamma=float(scfg["kim_gamma"]))
    model = SGModel(mesh, material, solver)

    dt_cfg = float(cfg["time"].get("dt", 0.0))
    if dt_cfg > 0.0:
        model.dt = dt_cfg
    else:
        model.solver.compute_optimal_dt(
            dividend=t_end - t_begin,
            safety=float(cfg["time"].get("dt_safety", 0.5)),
        )
    dt = float(model.dt)
    state["dt"] = dt

    state["domain_bbox"] = (x_min, x_max, y_min, y_max)
    state["origin"] = (x_min, y_min)

    zone_cfg = cfg.get("receivers", {}).get("zone_energy_lb", {})
    zone_size = float(zone_cfg.get("radius", 50.0))
    zone_nodes = np.flatnonzero(
        (xs >= x_min - tol)
        & (ys >= y_min - tol)
        & (xs <= x_min + zone_size + tol)
        & (ys <= y_min + zone_size + tol)
    ).astype(int)
    if zone_nodes.size == 0:
        raise RuntimeError("zone_energy_lb square produced zero nodes")
    state["zone_energy_nodes"] = zone_nodes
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
    if zone_rb_nodes.size == 0:
        raise RuntimeError("zone_energy_rb square produced zero nodes")
    state["zone_energy_rb_nodes"] = zone_rb_nodes
    state["zone_energy_rb_square"] = {"origin": (zone_rb_x0, zone_rb_y0), "size": zone_rb_size}
    x_span = max(x_max - x_min, 1e-12)
    y_span = max(y_max - y_min, 1e-12)
    # Match plot stand registration density (220x220 full field scaled to local square size).
    state["zone_hs_lb_grid"] = _build_zone_sampling_grid(
        mesh=mesh,
        x0=x_min,
        y0=y_min,
        size=zone_size,
        nx_hint=220,
        ny_hint=220,
        x_span=x_span,
        y_span=y_span,
    )
    state["zone_hs_rb_grid"] = _build_zone_sampling_grid(
        mesh=mesh,
        x0=zone_rb_x0,
        y0=zone_rb_y0,
        size=zone_rb_size,
        nx_hint=220,
        ny_hint=220,
        x_span=x_span,
        y_span=y_span,
    )

    # Source node at left boundary with configurable y (same logic as plot test)
    source_cfg = cfg["source"]
    src_y = float(source_cfg.get("y", y_min + 5.0))
    src_y = min(max(src_y, y_min), y_max)

    src_cfg_local = dict(source_cfg)
    src_cfg_local["x"] = float(x_min)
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
    source_type = str(src_info["source_type"])
    src_nid = int(src_info["src_nid"])
    src_nodes = np.asarray(src_info["src_nodes"], dtype=int)
    state["src_nid"] = src_nid
    state["src_coord"] = np.asarray(src_info["src_coord"], dtype=float).copy()

    # Dirichlet conditions (same geometry filters as plot test)
    left_nodes = np.flatnonzero(np.abs(xs - x_min) <= tol).astype(int)
    bottom_nodes = np.flatnonzero(np.abs(ys - y_min) <= tol).astype(int)
    c_cfg = cfg.get("constraints", {})
    if bool(c_cfg.get("exclude_source_from_bottom_uy", True)):
        bottom_nodes = bottom_nodes[~np.isin(bottom_nodes, src_nodes)]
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

    damping_cfg = cfg.get("damping", {})
    if bool(damping_cfg.get("enabled", False)):
        cond_layer = _build_mass_damping_layer_condition(
            mesh=mesh,
            material=material,
            layer=float(damping_cfg.get("layer", 0.0)),
            reflection=float(damping_cfg.get("reflection", 1e-6)),
            power=float(damping_cfg.get("power", 1.0)),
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
            enids: List[int] = []
            for eid in edge_elems:
                if eid < 0 or eid + 1 >= e1_offsets.size:
                    continue
                start = int(e1_offsets[eid])
                end = int(e1_offsets[eid + 1])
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

    # Zone receivers: same windows/registration semantics as plot test.
    rz = cfg["receivers"]["zone_energy_lb"]
    req_begin = float(rz.get("t_begin", t_begin))
    req_end = float(rz.get("t_end", t_end))
    sim_begin = t_begin
    sim_end = t_end

    first_tick = int(np.ceil((req_begin - sim_begin) / dt - 1e-12))
    last_tick = int(np.floor((req_end - sim_begin) / dt + 1e-12))
    first_tick = max(0, first_tick)
    max_tick = int(np.floor((sim_end - sim_begin) / dt + 1e-12))
    last_tick = min(max_tick, last_tick)
    if last_tick < first_tick:
        raise RuntimeError(
            f"Receiver window [{req_begin}, {req_end}] has no solver ticks for dt={dt:.6e}"
        )

    r_begin = sim_begin + first_tick * dt
    r_end = sim_begin + last_tick * dt
    r_steps = last_tick - first_tick + 1

    n_zone_lb_points = int(state["zone_hs_lb_grid"]["coords"].shape[0])
    n_zone_rb_points = int(state["zone_hs_rb_grid"]["coords"].shape[0])

    def on_zone_energy(frame: np.ndarray, frame_id: int, frame_time: float, receiver: SGReceiverModel, model_: SGModel):
        hs = _hs_from_receiver_frame(frame, n_zone_lb_points)
        state["hist_zone_energy"].append(
            (int(frame_id), float(frame_time), hs, float(np.nanmax(np.abs(hs))) if hs.size else 0.0)
        )

    def on_zone_energy_rb(frame: np.ndarray, frame_id: int, frame_time: float, receiver: SGReceiverModel, model_: SGModel):
        hs = _hs_from_receiver_frame(frame, n_zone_rb_points)
        state["hist_zone_energy_rb"].append(
            (int(frame_id), float(frame_time), hs, float(np.nanmax(np.abs(hs))) if hs.size else 0.0)
        )

    model.receivers.append(
        SGReceiverModel(
            "zone_energy_lb",
            begin=r_begin,
            end=r_end,
            steps=r_steps,
            components=np.array(
                [STATE_CODE_KIN_ENERGY, STATE_CODE_F_INT_POT_ENERGY, STATE_CODE_F_EXT_POT_ENERGY, STATE_CODE_SIZE],
                dtype=int,
            ),
            sens_nodes=np.asarray(state["zone_hs_lb_grid"]["sens_nodes"], dtype=int),
            sens_frame=np.asarray(state["zone_hs_lb_grid"]["sens_frame"], dtype=int),
            sens_weights=np.asarray(state["zone_hs_lb_grid"]["sens_weights"], dtype=float),
            onframe=on_zone_energy,
        )
    )

    rz_rb = cfg["receivers"]["zone_energy_rb"]
    req_begin_rb = float(rz_rb.get("t_begin", t_begin))
    req_end_rb = float(rz_rb.get("t_end", t_end))
    first_tick_rb = int(np.ceil((req_begin_rb - sim_begin) / dt - 1e-12))
    last_tick_rb = int(np.floor((req_end_rb - sim_begin) / dt + 1e-12))
    first_tick_rb = max(0, first_tick_rb)
    last_tick_rb = min(max_tick, last_tick_rb)
    if last_tick_rb < first_tick_rb:
        raise RuntimeError(
            f"RB receiver window [{req_begin_rb}, {req_end_rb}] has no solver ticks for dt={dt:.6e}"
        )
    r_begin_rb = sim_begin + first_tick_rb * dt
    r_end_rb = sim_begin + last_tick_rb * dt
    r_steps_rb = last_tick_rb - first_tick_rb + 1
    model.receivers.append(
        SGReceiverModel(
            "zone_energy_rb",
            begin=r_begin_rb,
            end=r_end_rb,
            steps=r_steps_rb,
            components=np.array(
                [STATE_CODE_KIN_ENERGY, STATE_CODE_F_INT_POT_ENERGY, STATE_CODE_F_EXT_POT_ENERGY, STATE_CODE_SIZE],
                dtype=int,
            ),
            sens_nodes=np.asarray(state["zone_hs_rb_grid"]["sens_nodes"], dtype=int),
            sens_frame=np.asarray(state["zone_hs_rb_grid"]["sens_frame"], dtype=int),
            sens_weights=np.asarray(state["zone_hs_rb_grid"]["sens_weights"], dtype=float),
            onframe=on_zone_energy_rb,
        )
    )

    state["receiver_window_requested"] = (req_begin, req_end)
    state["receiver_window"] = (r_begin, r_end)
    state["receiver_ticks"] = (first_tick, last_tick)
    state["receiver_expected_samples"] = int(r_steps)
    state["receiver_rb_window_requested"] = (req_begin_rb, req_end_rb)
    state["receiver_rb_window"] = (r_begin_rb, r_end_rb)
    state["receiver_rb_ticks"] = (first_tick_rb, last_tick_rb)
    state["receiver_rb_expected_samples"] = int(r_steps_rb)

    print(
        "[lamb_wave_highorder_mesh/research] built "
        f"N={nodes_coords.shape[0]} dt={dt:.6e} "
        f"zone_nodes={zone_nodes.size} zone_square_size={zone_size:.3f} "
        f"zone_rb_nodes={zone_rb_nodes.size} zone_rb_square_size={zone_rb_size:.3f} "
        f"src={tuple(np.round(state['src_coord'], 6))} src_type={source_type} "
        f"bottom_uy={state['bottom_uy_enabled']} "
        f"win_lb=({r_begin:.6f},{r_end:.6f}) ticks_lb=({first_tick},{last_tick}) "
        f"win_rb=({r_begin_rb:.6f},{r_end_rb:.6f}) ticks_rb=({first_tick_rb},{last_tick_rb})"
    )
    return model, state


def _plot_hsmax_vs_t_for_k(k: int, t: np.ndarray, hs_max: np.ndarray, out_dir: str, *, title: str, prefix: str) -> str:
    fig, ax = plt.subplots(1, 1, figsize=(9, 4.5))
    ax.grid(True, alpha=0.3)
    ax.set_title(f"{title}, K={k}")
    ax.set_xlabel("t")
    ax.set_ylabel("max |Hs|")
    if t.size > 0:
        ax.plot(t, hs_max, color="tab:red", linewidth=1.4)
        ax.set_xlim(float(np.min(t)), float(np.max(t)))
    else:
        ax.text(0.5, 0.5, "No samples", ha="center", va="center", transform=ax.transAxes)
    out_path = os.path.join(out_dir, f"{prefix}_{k:02d}.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def _plot_summary(k_values: List[int], max_abs_hs_values: List[float], out_dir: str, *, title: str, filename: str) -> str:
    fig, ax = plt.subplots(1, 1, figsize=(9, 4.5))
    ax.grid(True, alpha=0.3)
    ax.set_title(title)
    ax.set_xlabel("K")
    ax.set_ylabel("max(|Hs|)")
    if k_values:
        ax.plot(k_values, max_abs_hs_values, marker="o", color="tab:blue", linewidth=1.4)
        ax.set_xticks(k_values)
    else:
        ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
    out_path = os.path.join(out_dir, filename)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def _run_single_k(k: int, *, n_override: Optional[int] = None, kim_override: Optional[int] = None) -> Dict[str, Any]:
    cfg = _build_cfg_for_k(k, n_override=n_override, kim_override=kim_override)

    t0 = time.perf_counter()
    model, state = _build_model_and_state(cfg)
    t_build = time.perf_counter() - t0

    t1 = time.perf_counter()
    model.run(time_end=float(cfg["time"]["t_end"]), sync=True)
    t_run = time.perf_counter() - t1

    frame_ids, ts, hs_max = _zone_hs_hist_to_arrays(state["hist_zone_energy"])
    frame_ids_rb, ts_rb, hs_max_rb = _zone_hs_hist_to_arrays(state["hist_zone_energy_rb"])

    expected = int(state["receiver_expected_samples"])
    if ts.size != expected:
        raise RuntimeError(
            f"K={k}: expected {expected} zone samples, got {ts.size}. "
            f"ticks={state['receiver_ticks']} dt={state['dt']:.16e}"
        )
    if expected > 0:
        exp_ids = np.arange(expected, dtype=int)
        if frame_ids.shape != exp_ids.shape or np.any(frame_ids != exp_ids):
            raise RuntimeError(
                f"K={k}: receiver frame ids mismatch. got=[{frame_ids[:5]} ... {frame_ids[-5:] if frame_ids.size else frame_ids}] "
                f"expected=0..{expected-1}"
            )
        dts = np.diff(ts)
        dt = float(state["dt"])
        if dts.size > 0 and np.any(np.abs(dts - dt) > max(1e-10, 1e-8 * dt)):
            raise RuntimeError(
                f"K={k}: receiver time grid mismatch, solver dt={dt:.16e}, "
                f"min/max diff=({np.min(dts):.16e}, {np.max(dts):.16e})"
            )

    expected_rb = int(state["receiver_rb_expected_samples"])
    if ts_rb.size != expected_rb:
        raise RuntimeError(
            f"K={k}: expected {expected_rb} RB zone samples, got {ts_rb.size}. "
            f"ticks={state['receiver_rb_ticks']} dt={state['dt']:.16e}"
        )
    if expected_rb > 0:
        exp_ids_rb = np.arange(expected_rb, dtype=int)
        if frame_ids_rb.shape != exp_ids_rb.shape or np.any(frame_ids_rb != exp_ids_rb):
            raise RuntimeError(
                f"K={k}: RB receiver frame ids mismatch. got=[{frame_ids_rb[:5]} ... {frame_ids_rb[-5:] if frame_ids_rb.size else frame_ids_rb}] "
                f"expected=0..{expected_rb-1}"
            )
        dts_rb = np.diff(ts_rb)
        dt = float(state["dt"])
        if dts_rb.size > 0 and np.any(np.abs(dts_rb - dt) > max(1e-10, 1e-8 * dt)):
            raise RuntimeError(
                f"K={k}: RB receiver time grid mismatch, solver dt={dt:.16e}, "
                f"min/max diff=({np.min(dts_rb):.16e}, {np.max(dts_rb):.16e})"
            )

    acfg = research_cfg.get("analysis", {})
    lb_w = acfg.get("lb_window", {})
    rb_w = acfg.get("rb_window", {})
    ts_eval, hs_max_eval = _window_series(
        ts,
        hs_max,
        t_begin=float(lb_w.get("t_begin", ts[0] if ts.size else 0.0)),
        t_end=float(lb_w.get("t_end", ts[-1] if ts.size else 0.0)),
    )
    ts_rb_eval, hs_max_rb_eval = _window_series(
        ts_rb,
        hs_max_rb,
        t_begin=float(rb_w.get("t_begin", ts_rb[0] if ts_rb.size else 0.0)),
        t_end=float(rb_w.get("t_end", ts_rb[-1] if ts_rb.size else 0.0)),
    )

    max_abs_hs = float(np.max(np.abs(hs_max_eval))) if hs_max_eval.size > 0 else float("nan")
    max_abs_hs_rb = float(np.max(np.abs(hs_max_rb_eval))) if hs_max_rb_eval.size > 0 else float("nan")
    return {
        "K": int(k),
        "N": int(cfg.get("_research_runtime", {}).get("N", N)),
        "Kim": int(cfg.get("_research_runtime", {}).get("Kim", KIM)),
        "kim_beta": float(cfg["solver"]["kim_beta"]),
        "dt": float(state["dt"]),
        "zone_nodes": int(np.asarray(state["zone_energy_nodes"]).size),
        "zone_rb_nodes": int(np.asarray(state["zone_energy_rb_nodes"]).size),
        "samples": int(ts.size),
        "expected_samples": expected,
        "samples_rb": int(ts_rb.size),
        "expected_samples_rb": expected_rb,
        "receiver_ticks": state["receiver_ticks"],
        "receiver_window_requested": state["receiver_window_requested"],
        "receiver_window": state["receiver_window"],
        "receiver_rb_ticks": state["receiver_rb_ticks"],
        "receiver_rb_window_requested": state["receiver_rb_window_requested"],
        "receiver_rb_window": state["receiver_rb_window"],
        "t_raw": np.asarray(ts, dtype=float),
        "Hs_max_raw": np.asarray(hs_max, dtype=float),
        "t_rb_raw": np.asarray(ts_rb, dtype=float),
        "Hs_max_rb_raw": np.asarray(hs_max_rb, dtype=float),
        "t": np.asarray(ts_eval, dtype=float),
        "Hs_max": np.asarray(hs_max_eval, dtype=float),
        "t_rb": np.asarray(ts_rb_eval, dtype=float),
        "Hs_max_rb": np.asarray(hs_max_rb_eval, dtype=float),
        "analysis_lb_window": (
            float(lb_w.get("t_begin", ts[0] if ts.size else 0.0)),
            float(lb_w.get("t_end", ts[-1] if ts.size else 0.0)),
        ),
        "analysis_rb_window": (
            float(rb_w.get("t_begin", ts_rb[0] if ts_rb.size else 0.0)),
            float(rb_w.get("t_end", ts_rb[-1] if ts_rb.size else 0.0)),
        ),
        "max_abs_Hs": max_abs_hs,
        "max_abs_Hs_rb": max_abs_hs_rb,
        "build_s": float(t_build),
        "run_s": float(t_run),
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Research scan of K for high-order Lamb wave artifact (Hs metric in LB/RB zones)."
    )
    parser.add_argument("--n", type=int, default=None, help="Override global N for mesh subdivision factor.")
    parser.add_argument(
        "--kim",
        type=int,
        choices=[0, 1],
        default=None,
        help="Kim mode: 0 -> kim_beta=0, 1 -> kim_beta=1/27. If omitted, uses global KIM.",
    )
    return parser.parse_args()


def main() -> Dict[str, Any]:
    args = _parse_args()
    n_value = int(N if args.n is None else args.n)
    kim_value = int(KIM if args.kim is None else args.kim)
    kim_beta_value = float(_kim_to_beta(kim_value))

    k_min = int(research_cfg["K_min"])
    k_max = int(research_cfg["K_max"])
    if k_max < k_min:
        raise ValueError("K_max must be >= K_min")

    out_cfg = _resolve_output_cfg(n_value, kim_value)
    out_dir = str(out_cfg["dir"])
    os.makedirs(out_dir, exist_ok=True)

    results: List[Dict[str, Any]] = []
    k_values: List[int] = []
    max_abs_Hs_values: List[float] = []
    max_abs_Hs_rb_values: List[float] = []

    rz = base_model_cfg["receivers"]["zone_energy_lb"]
    rz_rb = base_model_cfg["receivers"]["zone_energy_rb"]
    acfg = research_cfg.get("analysis", {})
    lb_aw = acfg.get("lb_window", {})
    rb_aw = acfg.get("rb_window", {})
    print(
        "[research_lamb_wave_highorder_mesh_k] "
        f"N={n_value}, Kim={kim_value} (kim_beta={kim_beta_value:.16e}), "
        f"K={k_min}..{k_max}, "
        f"LB-window=[{rz.get('t_begin', base_model_cfg['time']['t_begin'])}, {rz.get('t_end', base_model_cfg['time']['t_end'])}] s, "
        f"RB-window=[{rz_rb['t_begin']}, {rz_rb['t_end']}] s, "
        f"analysis-LB=[{lb_aw.get('t_begin', base_model_cfg['time']['t_begin'])}, {lb_aw.get('t_end', base_model_cfg['time']['t_end'])}] s, "
        f"analysis-RB=[{rb_aw.get('t_begin', base_model_cfg['time']['t_begin'])}, {rb_aw.get('t_end', base_model_cfg['time']['t_end'])}] s, "
        "receiver=two square zones Hs-max (each tick)"
    )

    for k in range(k_min, k_max + 1):
        print(f"[research_lamb_wave_highorder_mesh_k] run K={k} ...")
        res = _run_single_k(k, n_override=n_value, kim_override=kim_value)
        res["plot_hs_png"] = _plot_hsmax_vs_t_for_k(
            k, res["t"], res["Hs_max"], out_dir,
            title="Zone LB max |Hs|(t)",
            prefix=str(out_cfg["prefix_hs"]),
        )
        res["plot_hs_rb_png"] = _plot_hsmax_vs_t_for_k(
            k, res["t_rb"], res["Hs_max_rb"], out_dir,
            title="Zone RB max |Hs|(t)",
            prefix=str(out_cfg["prefix_hs_rb"]),
        )
        results.append(res)
        k_values.append(int(res["K"]))
        max_abs_Hs_values.append(float(res["max_abs_Hs"]))
        max_abs_Hs_rb_values.append(float(res["max_abs_Hs_rb"]))
        print(
            "[research_lamb_wave_highorder_mesh_k] "
            f"K={k} N={res['N']} Kim={res['Kim']} kim_beta={res['kim_beta']:.6e} "
            f"dt={res['dt']:.6e} zone_nodes={res['zone_nodes']}/{res['zone_rb_nodes']} "
            f"samples={res['samples']}/{res['expected_samples']} "
            f"samples_rb={res['samples_rb']}/{res['expected_samples_rb']} "
            f"ticks={res['receiver_ticks']} "
            f"ticks_rb={res['receiver_rb_ticks']} "
            f"win_req={res['receiver_window_requested']} win={res['receiver_window']} "
            f"win_req_rb={res['receiver_rb_window_requested']} win_rb={res['receiver_rb_window']} "
            f"analysis_lb={res['analysis_lb_window']} analysis_rb={res['analysis_rb_window']} "
            f"max_abs_Hs={res['max_abs_Hs']:.6e} max_abs_Hs_rb={res['max_abs_Hs_rb']:.6e} "
            f"build={res['build_s']:.2f}s run={res['run_s']:.2f}s"
        )

    summary_png = _plot_summary(
        k_values, max_abs_Hs_values, out_dir,
        title="max(|Hs|) in left-bottom square zone vs K",
        filename=str(out_cfg["summary_png"]),
    )
    summary_png_rb = _plot_summary(
        k_values, max_abs_Hs_rb_values, out_dir,
        title="max(|Hs|) in right-bottom square zone vs K",
        filename=str(out_cfg["summary_png_rb"]),
    )
    csv_path = os.path.join(out_dir, str(out_cfg["summary_csv"]))
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write("K,N,Kim,kim_beta,dt,zone_nodes_lb,zone_nodes_rb,samples_lb,samples_rb,max_abs_Hs_lb,max_abs_Hs_rb,build_s,run_s\n")
        for r in results:
            f.write(
                f"{r['K']},{r['N']},{r['Kim']},{r['kim_beta']:.16e},{r['dt']:.16e},{r['zone_nodes']},{r['zone_rb_nodes']},{r['samples']},{r['samples_rb']},"
                f"{r['max_abs_Hs']:.16e},{r['max_abs_Hs_rb']:.16e},{r['build_s']:.6f},{r['run_s']:.6f}\n"
            )

    print(f"[research_lamb_wave_highorder_mesh_k] saved summary plot: {summary_png}")
    print(f"[research_lamb_wave_highorder_mesh_k] saved summary plot RB: {summary_png_rb}")
    print(f"[research_lamb_wave_highorder_mesh_k] saved summary csv:  {csv_path}")
    return {
        "K_values": k_values,
        "max_abs_Hs_values": max_abs_Hs_values,
        "max_abs_Hs_rb_values": max_abs_Hs_rb_values,
        "results": results,
        "summary_png": summary_png,
        "summary_png_rb": summary_png_rb,
        "summary_csv": csv_path,
        "N": n_value,
        "Kim": kim_value,
        "kim_beta": kim_beta_value,
    }


if __name__ == "__main__":
    main()
