import copy
import csv
import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from semgpu.model import SGConditionModel, SGModel, SGReceiverModel
from semgpu.model.receiver import rec_steps_from_dt
from semgpu.solvers import SGElasticKim2DPySolver as SGSolver
from semgpu.solvers.elastic_kim_2d_py.constants import (
    COND_CODE_DN_UX,
    COND_CODE_DN_UY,
    COND_CODE_E1N_ABC,
    COND_CODE_NN_MASS_DAMPING,
    COND_FAM_DIRICHLET,
    COND_FAM_ELEM_1D,
    COND_FAM_NODE,
    STATE_CODE_F_EXT_POT_ENERGY,
    STATE_CODE_F_INT_POT_ENERGY,
    STATE_CODE_KIN_ENERGY,
    STATE_CODE_SIZE,
    STATE_CODE_VX,
    STATE_CODE_VY,
)
from semgpu.tools.lamb_conditions_common import add_source_condition_nearest_node
from semgpu.tools.material import build_homogeneous
from semgpu.tools.mesh import create_structured_rectangle_mesh
from semgpu.tools.seismic import mesh_sampling_receivers


"""
Standalone research-test for the Lamb wave high-order mesh case.

Important:
- Physical and numerical setup follows `sandbox/article_dispersion/test_plot_lamb_wave_highorder_mesh.py`
  but WITHOUT `v_field` receiver.
- No visualization is produced.
- For every (N, K, KIM), all requested receiver data is saved into NPZ.
"""


RESEARCH_CFG: Dict[str, Any] = {
    "sweep": {
        "N_values": [8,4,2],
        "K_values": [1],
        "KIM_values": [0,1],
    },
    "output": {
        "dir": os.path.join(os.path.dirname(__file__), "research_lamb_wave_highorder_mesh_n_k_kim_npz"),
        "manifest_csv": "manifest.csv",
    },
}


def _kim_to_beta(kim: int) -> float:
    kim_i = int(kim)
    if kim_i == 0:
        return 0
    if kim_i == 1:
        return 1.0 / 27.0
    raise ValueError(f"Unsupported KIM={kim}. Expected 0 or 1.")


BASE_MODEL_CFG: Dict[str, Any] = {
    "mesh": {
        "Lx": 360.0,
        "Ly": 360.0,
        "Ex": 360,  # overwritten by (N, K)
        "Ey": 360,  # overwritten by (N, K)
        "order": 2,  # overwritten by K -> 3*K - 1
        "distortion": 0,
        "cx": 180.0,
        "cy": 180.0,
    },
    "material": {
        "rho": 2000.0,
        "cp": 1800.0,
        "cs": 900.0,
    },
    "solver": {
        "kim_beta": 0.0,  # overwritten by KIM
        "kim_gamma": 0.5,
    },
    "time": {
        "t_begin": 0.0,
        "t_end": 0.3,
        "dt_safety": 0.5,
    },
    "source": {
        "type": "E2N_POINT_PRESSURE_NEAREST",
        "amp": 2.0e7,
        "f0": 30.0,
        "duration": 0.1,
        "steps": 256,
        "x": 0.0,
        "y": 0.0,
        "component": "xy",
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
            "dt_frame": 0.0,
        },
        "seismo": {
            "dt_frame": 0.001,
            "grid": {"n_sensors": 360},
        },
        "zone_energy_lb": {
            "dt_frame": 0.001,
            "radius": 120.0,
            "t_begin": 0.28,
            "t_end": 0.3,
        },
        "zone_energy_rb": {
            "dt_frame": 0.001,
            "radius": 120.0,
            "t_begin": 0.0,
            "t_end": 0.1,
        },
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
            e_mod = 0.0
            nu = 0.0
        else:
            e_mod = mu * (3.0 * lam + 2.0 * mu) / (lam + mu)
            nu = lam / (2.0 * (lam + mu))
    elif "E" in props and "nu" in props:
        e_mod = float(props["E"])
        nu = float(props["nu"])
        mu = e_mod / (2.0 * (1.0 + nu))
        denom = (1.0 + nu) * (1.0 - 2.0 * nu)
        lam = 1e14 if abs(denom) < 1e-14 else e_mod * nu / denom
        cp = float(np.sqrt((lam + 2.0 * mu) / rho))
        cs = float(np.sqrt(mu / rho))
    else:
        raise ValueError(f"Material props must contain (rho, cp, cs) or (rho, E, nu). Got: {list(props.keys())}")
    return {"rho": float(rho), "E": float(e_mod), "nu": float(nu), "cp": float(cp), "cs": float(cs)}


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
    layer_v = float(layer)
    reflection_v = float(reflection)
    power_v = float(power)
    if layer_v <= 0.0:
        return None
    if not (0.0 < reflection_v < 1.0):
        raise ValueError(f"reflection must be in (0,1), got {reflection_v}")

    nodes_coords = np.asarray(mesh.nodes_coords, dtype=float)
    x = nodes_coords[:, 0]
    y = nodes_coords[:, 1]
    x_max = float(np.max(x))
    y_max = float(np.max(y))
    l_right = np.clip(x - (x_max - layer_v), 0.0, layer_v)
    l_top = np.clip(y - (y_max - layer_v), 0.0, layer_v)
    in_layer = (l_right > 0.0) | (l_top > 0.0)
    node_ids = np.flatnonzero(in_layer).astype(int)
    if node_ids.size == 0:
        return None

    n_nodes = int(nodes_coords.shape[0])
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
    idx_e = names.index("E")
    idx_nu = names.index("nu")
    rho = material.values[enid_sel, idx_rho].astype(float)
    e_mod = material.values[enid_sel, idx_e].astype(float)
    nu = np.clip(material.values[enid_sel, idx_nu].astype(float), 0.0, 0.49)
    c_p = np.sqrt(np.maximum(e_mod / rho * ((1.0 - nu) / (1.0 + nu) / (1.0 - 2.0 * nu)), 0.0))
    alpha_max = (2.0 * c_p / layer_v) * float(np.log(1.0 / reflection_v))
    rr = l_right[node_ids] / layer_v
    tt = l_top[node_ids] / layer_v
    alpha_vals = alpha_max * (rr ** power_v + tt ** power_v)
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


def _zone_energy_metrics_from_receiver_frame(frame: np.ndarray, n_points: int) -> Tuple[np.ndarray, float, float]:
    data = np.asarray(frame, dtype=float).reshape(4, n_points)
    h = data[0, :] + data[1, :] + data[2, :]
    size = data[3, :]
    denom = np.where(np.abs(size) > 1e-30, size, np.nan)
    hs_abs = np.abs(h) / denom
    hs_abs[~np.isfinite(hs_abs)] = 0.0
    hs_abs_max = float(np.nanmax(hs_abs)) if hs_abs.size else 0.0
    h_sum = float(np.nansum(h)) if h.size else 0.0
    if not np.isfinite(hs_abs_max):
        hs_abs_max = 0.0
    if not np.isfinite(h_sum):
        h_sum = 0.0
    return hs_abs, hs_abs_max, h_sum


def _build_cfg(n_value: int, k_value: int, kim_value: int) -> Dict[str, Any]:
    cfg = copy.deepcopy(BASE_MODEL_CFG)
    cfg["mesh"]["Ex"] = max(1, int(cfg["mesh"]["Lx"]) // int(k_value) // int(n_value))
    cfg["mesh"]["Ey"] = max(1, int(cfg["mesh"]["Ly"]) // int(k_value) // int(n_value))
    cfg["mesh"]["order"] = 2 * int(k_value) - 1
    cfg["solver"]["kim_beta"] = float(_kim_to_beta(kim_value))
    cfg["_research_meta"] = {
        "N": int(n_value),
        "K": int(k_value),
        "KIM": int(kim_value),
    }
    return cfg


def _build_model_and_state(cfg: Dict[str, Any]) -> Tuple[SGModel, Dict[str, Any]]:
    state: Dict[str, Any] = {
        "hist_graph": [],
        "hist_seismo": [],
        "hist_zone_lb": [],
        "hist_zone_rb": [],
    }

    t_begin = float(cfg["time"]["t_begin"])
    t_end = float(cfg["time"]["t_end"])
    mcfg = cfg["mesh"]
    mesh = create_structured_rectangle_mesh(
        Lx=float(mcfg["Lx"]),
        Ly=float(mcfg["Ly"]),
        Ex=int(mcfg["Ex"]),
        Ey=int(mcfg["Ey"]),
        order=int(mcfg["order"]),
        cx=float(mcfg.get("cx", 0.5 * float(mcfg["Lx"]))),
        cy=float(mcfg.get("cy", 0.5 * float(mcfg["Ly"]))),
        distortion=float(mcfg.get("distortion", 0.0)),
    )

    nodes_coords = np.asarray(mesh.nodes_coords, dtype=float)
    xs = nodes_coords[:, 0]
    ys = nodes_coords[:, 1]
    x_min, x_max = float(np.min(xs)), float(np.max(xs))
    y_min, y_max = float(np.min(ys)), float(np.max(ys))
    tol = 1e-9 + 1e-6 * max(1.0, abs(x_max - x_min), abs(y_max - y_min))

    mat_props = _get_elastic_properties(cfg["material"])
    material = build_homogeneous(mesh, {"rho": mat_props["rho"], "E": mat_props["E"], "nu": mat_props["nu"]})
    solver = SGSolver(
        kim_beta=float(cfg["solver"]["kim_beta"]),
        kim_gamma=float(cfg["solver"]["kim_gamma"]),
    )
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
    steps_total = int(round((t_end - t_begin) / dt))
    state["dt"] = dt
    state["steps_total"] = steps_total
    state["domain_bbox"] = (x_min, x_max, y_min, y_max)

    rcfg = cfg["receivers"]
    seismo_n = int(rcfg["seismo"]["grid"].get("n_sensors", 360))
    seismo_x = np.linspace(x_min, x_max, seismo_n)
    seismo_coords = np.zeros((seismo_n, 2), dtype=float)
    seismo_coords[:, 0] = seismo_x
    seismo_coords[:, 1] = y_min
    sens_nodes_seis, sens_frame_seis, sens_weights_seis = mesh_sampling_receivers(
        mesh,
        seismo_coords,
        extrapolation=False,
        dim=2,
    )
    state["seismo_x"] = seismo_x

    zone_lb_cfg = rcfg["zone_energy_lb"]
    zone_size_lb = float(zone_lb_cfg.get("radius", 120.0))
    zone_nodes_lb = np.flatnonzero(
        (xs >= x_min - tol)
        & (ys >= y_min - tol)
        & (xs <= x_min + zone_size_lb + tol)
        & (ys <= y_min + zone_size_lb + tol)
    ).astype(int)
    if zone_nodes_lb.size == 0:
        raise RuntimeError("zone_energy_lb has no nodes")
    state["zone_lb_nodes"] = zone_nodes_lb
    state["zone_lb_coords"] = nodes_coords[zone_nodes_lb]

    zone_rb_cfg = rcfg["zone_energy_rb"]
    zone_size_rb = float(zone_rb_cfg.get("radius", 120.0))
    zone_rb_x0 = x_max - zone_size_rb
    zone_rb_y0 = y_min
    zone_nodes_rb = np.flatnonzero(
        (xs >= zone_rb_x0 - tol)
        & (ys >= zone_rb_y0 - tol)
        & (xs <= x_max + tol)
        & (ys <= zone_rb_y0 + zone_size_rb + tol)
    ).astype(int)
    if zone_nodes_rb.size == 0:
        raise RuntimeError("zone_energy_rb has no nodes")
    state["zone_rb_nodes"] = zone_nodes_rb
    state["zone_rb_coords"] = nodes_coords[zone_nodes_rb]

    source_cfg = dict(cfg["source"])
    source_cfg["x"] = float(np.clip(float(source_cfg.get("x", x_min)), x_min, x_max))
    source_cfg["y"] = float(np.clip(float(source_cfg.get("y", y_min)), y_min, y_max))
    src_info = add_source_condition_nearest_node(
        model=model,
        mesh=mesh,
        source_cfg=source_cfg,
        t_begin=t_begin,
        dt=dt,
        x_min=x_min,
        x_max=x_max,
        y_min=y_min,
        y_max=y_max,
    )
    src_nodes = np.asarray(src_info["src_nodes"], dtype=int)
    state["src_coord"] = np.asarray(src_info["src_coord"], dtype=float).copy()
    state["source_type"] = str(src_info["source_type"])

    left_nodes = np.flatnonzero(np.abs(xs - x_min) <= tol).astype(int)
    bottom_nodes = np.flatnonzero(np.abs(ys - y_min) <= tol).astype(int)
    c_cfg = cfg["constraints"]
    if bool(c_cfg.get("exclude_source_from_dirichle", False)):
        left_nodes = left_nodes[~np.isin(left_nodes, src_nodes)]
        bottom_nodes = bottom_nodes[~np.isin(bottom_nodes, src_nodes)]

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
    if bool(c_cfg.get("bottom_uy_enabled", False)) and bottom_nodes.size > 0:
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

    damping_cfg = cfg["damping"]
    if bool(damping_cfg.get("enabled", False)):
        damping_cond = _build_mass_damping_layer_condition(
            mesh=mesh,
            material=material,
            layer=float(damping_cfg["layer"]),
            reflection=float(damping_cfg["reflection"]),
            power=float(damping_cfg["power"]),
            t_begin=t_begin,
            t_end=t_end,
        )
        if damping_cond is not None:
            model.conditions.append(damping_cond)

    if bool(cfg["abc"].get("enabled", False)):
        rho = float(mat_props["rho"])
        e_mod = float(mat_props["E"])
        nu = float(mat_props["nu"])
        mu = e_mod / (2.0 * (1.0 + nu))
        lam = e_mod * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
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
                enids.extend(range(int(e1_offsets[eid]), int(e1_offsets[eid + 1])))
            if not enids:
                continue
            enids_arr = np.asarray(enids, dtype=int)
            abc_data = np.tile(abc_data_value.reshape(1, 1, 2), (enids_arr.size, 1, 1))
            model.conditions.append(
                SGConditionModel(
                    f"abc_{edge_name}",
                    family_code=COND_FAM_ELEM_1D,
                    type_code=COND_CODE_E1N_ABC,
                    begin=t_begin,
                    end=t_end,
                    domain=enids_arr,
                    domain_space="E1N",
                    data=abc_data,
                    interp_degree=0,
                )
            )

    graph_steps = rec_steps_from_dt(t_begin, t_end, float(rcfg["energy_graph"]["dt_frame"]), dt)
    seismo_steps = rec_steps_from_dt(t_begin, t_end, float(rcfg["seismo"]["dt_frame"]), dt)
    zone_lb_steps = rec_steps_from_dt(t_begin, t_end, float(zone_lb_cfg["dt_frame"]), dt)
    zone_rb_steps = rec_steps_from_dt(t_begin, t_end, float(zone_rb_cfg["dt_frame"]), dt)

    n_nodes = int(nodes_coords.shape[0])
    n_zone_lb = int(zone_nodes_lb.size)
    n_zone_rb = int(zone_nodes_rb.size)

    def on_graph(frame: np.ndarray, _frame_id: int, frame_time: float, _receiver: SGReceiverModel, _model: SGModel):
        state["hist_graph"].append(
            (float(frame_time), float(frame[0]), float(frame[1]), float(frame[2]))
        )

    def on_seismo(frame: np.ndarray, _frame_id: int, frame_time: float, _receiver: SGReceiverModel, _model: SGModel):
        data = np.asarray(frame, dtype=float).reshape(6, seismo_n)
        state["hist_seismo"].append(
            (
                float(frame_time),
                data[0, :].astype(float),
                data[1, :].astype(float),
                data[2, :].astype(float),
                data[3, :].astype(float),
                data[4, :].astype(float),
                data[5, :].astype(float),
            )
        )

    def _make_zone_onframe(hist_key: str, n_points: int):
        def _on_zone(frame: np.ndarray, _frame_id: int, frame_time: float, _receiver: SGReceiverModel, _model: SGModel):
            hs_abs, hs_abs_max, h_sum = _zone_energy_metrics_from_receiver_frame(frame, n_points)
            state[hist_key].append((float(frame_time), hs_abs, float(hs_abs_max), float(h_sum)))

        return _on_zone

    model.receivers.append(
        SGReceiverModel(
            "energy_graph",
            begin=t_begin,
            end=t_end,
            steps=graph_steps,
            components=np.array(
                [STATE_CODE_KIN_ENERGY, STATE_CODE_F_INT_POT_ENERGY, STATE_CODE_F_EXT_POT_ENERGY],
                dtype=int,
            ),
            sens_nodes=np.arange(n_nodes, dtype=int),
            sens_frame=np.zeros(n_nodes, dtype=int),
            sens_weights=np.ones(n_nodes, dtype=float),
            onframe=on_graph,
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
    lb_req_begin = float(zone_lb_cfg.get("t_begin", t_begin))
    lb_req_end = float(zone_lb_cfg.get("t_end", t_end))
    lb_first_tick = max(0, int(np.ceil((lb_req_begin - t_begin) / dt - 1e-12)))
    lb_last_tick = min(max_tick, int(np.floor((lb_req_end - t_begin) / dt + 1e-12)))
    if lb_last_tick < lb_first_tick:
        raise RuntimeError("LB zone window has no solver ticks")
    lb_begin = t_begin + lb_first_tick * dt
    lb_end = t_begin + lb_last_tick * dt
    lb_steps = lb_last_tick - lb_first_tick + 1 if float(zone_lb_cfg.get("dt_frame", 0.0)) == 0.0 else zone_lb_steps
    state["zone_lb_window"] = (lb_begin, lb_end)
    model.receivers.append(
        SGReceiverModel(
            "zone_energy_lb",
            begin=lb_begin,
            end=lb_end,
            steps=lb_steps,
            components=np.array(
                [STATE_CODE_KIN_ENERGY, STATE_CODE_F_INT_POT_ENERGY, STATE_CODE_F_EXT_POT_ENERGY, STATE_CODE_SIZE],
                dtype=int,
            ),
            sens_nodes=zone_nodes_lb,
            sens_frame=np.arange(n_zone_lb, dtype=int),
            sens_weights=np.ones(n_zone_lb, dtype=float),
            onframe=_make_zone_onframe("hist_zone_lb", n_zone_lb),
        )
    )

    rb_req_begin = float(zone_rb_cfg.get("t_begin", t_begin))
    rb_req_end = float(zone_rb_cfg.get("t_end", t_end))
    rb_first_tick = max(0, int(np.ceil((rb_req_begin - t_begin) / dt - 1e-12)))
    rb_last_tick = min(max_tick, int(np.floor((rb_req_end - t_begin) / dt + 1e-12)))
    if rb_last_tick < rb_first_tick:
        raise RuntimeError("RB zone window has no solver ticks")
    rb_begin = t_begin + rb_first_tick * dt
    rb_end = t_begin + rb_last_tick * dt
    rb_steps = rb_last_tick - rb_first_tick + 1 if float(zone_rb_cfg.get("dt_frame", 0.0)) == 0.0 else zone_rb_steps
    state["zone_rb_window"] = (rb_begin, rb_end)
    model.receivers.append(
        SGReceiverModel(
            "zone_energy_rb",
            begin=rb_begin,
            end=rb_end,
            steps=rb_steps,
            components=np.array(
                [STATE_CODE_KIN_ENERGY, STATE_CODE_F_INT_POT_ENERGY, STATE_CODE_F_EXT_POT_ENERGY, STATE_CODE_SIZE],
                dtype=int,
            ),
            sens_nodes=zone_nodes_rb,
            sens_frame=np.arange(n_zone_rb, dtype=int),
            sens_weights=np.ones(n_zone_rb, dtype=float),
            onframe=_make_zone_onframe("hist_zone_rb", n_zone_rb),
        )
    )
    return model, state


def _hist_graph_to_arrays(hist: List[Tuple[float, float, float, float]]) -> Dict[str, np.ndarray]:
    if not hist:
        return {
            "times": np.array([], dtype=float),
            "kin": np.array([], dtype=float),
            "f_int_pot": np.array([], dtype=float),
            "f_ext_pot": np.array([], dtype=float),
            "H": np.array([], dtype=float),
            "L": np.array([], dtype=float),
        }
    times = np.asarray([h[0] for h in hist], dtype=float)
    kin = np.asarray([h[1] for h in hist], dtype=float)
    e_int = np.asarray([h[2] for h in hist], dtype=float)
    e_ext = np.asarray([h[3] for h in hist], dtype=float)
    h = kin + e_int + e_ext
    l = kin - (e_int + e_ext)
    return {
        "times": times,
        "kin": kin,
        "f_int_pot": e_int,
        "f_ext_pot": e_ext,
        "H": h,
        "L": l,
    }


def _hist_seismo_to_arrays(hist: List[Tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]) -> Dict[str, np.ndarray]:
    if not hist:
        return {
            "times": np.array([], dtype=float),
            "vx": np.zeros((0, 0), dtype=float),
            "vy": np.zeros((0, 0), dtype=float),
            "kin": np.zeros((0, 0), dtype=float),
            "f_int_pot": np.zeros((0, 0), dtype=float),
            "f_ext_pot": np.zeros((0, 0), dtype=float),
            "size": np.zeros((0, 0), dtype=float),
        }
    times = np.asarray([h[0] for h in hist], dtype=float)
    vx = np.vstack([h[1] for h in hist]).astype(float)
    vy = np.vstack([h[2] for h in hist]).astype(float)
    kin = np.vstack([h[3] for h in hist]).astype(float)
    e_int = np.vstack([h[4] for h in hist]).astype(float)
    e_ext = np.vstack([h[5] for h in hist]).astype(float)
    size = np.vstack([h[6] for h in hist]).astype(float)
    return {
        "times": times,
        "vx": vx,
        "vy": vy,
        "kin": kin,
        "f_int_pot": e_int,
        "f_ext_pot": e_ext,
        "size": size,
    }


def _hist_zone_to_arrays(hist: List[Tuple[float, np.ndarray, float, float]]) -> Dict[str, np.ndarray]:
    if not hist:
        return {
            "times": np.array([], dtype=float),
            "hs_abs_frames": np.zeros((0, 0), dtype=float),
            "hs_abs_max": np.array([], dtype=float),
            "h_sum": np.array([], dtype=float),
        }
    times = np.asarray([h[0] for h in hist], dtype=float)
    hs_abs_frames = np.vstack([h[1] for h in hist]).astype(float)
    hs_abs_max = np.asarray([h[2] for h in hist], dtype=float)
    h_sum = np.asarray([h[3] for h in hist], dtype=float)
    return {
        "times": times,
        "hs_abs_frames": hs_abs_frames,
        "hs_abs_max": hs_abs_max,
        "h_sum": h_sum,
    }


def _run_single_case(cfg: Dict[str, Any], out_dir: str) -> Dict[str, Any]:
    meta = cfg["_research_meta"]
    n_value = int(meta["N"])
    k_value = int(meta["K"])
    kim_value = int(meta["KIM"])
    t_begin = float(cfg["time"]["t_begin"])
    t_end = float(cfg["time"]["t_end"])

    os.makedirs(out_dir, exist_ok=True)
    out_name = f"run_N{n_value:02d}_K{k_value:02d}_KIM{kim_value}.npz"
    out_path = os.path.join(out_dir, out_name)

    print(f"[research_n_k_kim_npz] run N={n_value} K={k_value} KIM={kim_value} ...")
    model, state = _build_model_and_state(cfg)
    wall_start = time.perf_counter()
    model.run(time_end=t_end, sync=True)
    wall_total = time.perf_counter() - wall_start

    graph_data = _hist_graph_to_arrays(state["hist_graph"])
    seismo_data = _hist_seismo_to_arrays(state["hist_seismo"])
    zone_lb_data = _hist_zone_to_arrays(state["hist_zone_lb"])
    zone_rb_data = _hist_zone_to_arrays(state["hist_zone_rb"])

    dt = float(state["dt"])
    runtime_over_dt = wall_total * dt/0.3
    np.savez_compressed(
        out_path,
        # meta
        N=np.array([n_value], dtype=np.int64),
        K=np.array([k_value], dtype=np.int64),
        KIM=np.array([kim_value], dtype=np.int64),
        kim_beta=np.array([float(cfg["solver"]["kim_beta"])], dtype=float),
        kim_gamma=np.array([float(cfg["solver"]["kim_gamma"])], dtype=float),
        t_begin=np.array([t_begin], dtype=float),
        t_end=np.array([t_end], dtype=float),
        dt=np.array([dt], dtype=float),
        steps_total=np.array([int(state["steps_total"])], dtype=np.int64),
        runtime_wall_s=np.array([wall_total], dtype=float),
        runtime_wall_over_dt=np.array([runtime_over_dt], dtype=float),
        src_coord=np.asarray(state["src_coord"], dtype=float),
        source_type=np.array([str(state["source_type"])]),
        cfg_json=np.array([json.dumps(cfg, ensure_ascii=False)]),
        # energy_graph
        energy_times=graph_data["times"],
        energy_kin=graph_data["kin"],
        energy_f_int_pot=graph_data["f_int_pot"],
        energy_f_ext_pot=graph_data["f_ext_pot"],
        energy_H=graph_data["H"],
        energy_L=graph_data["L"],
        # seismo
        seismo_x=np.asarray(state["seismo_x"], dtype=float),
        seismo_times=seismo_data["times"],
        seismo_vx=seismo_data["vx"],
        seismo_vy=seismo_data["vy"],
        seismo_kin=seismo_data["kin"],
        seismo_f_int_pot=seismo_data["f_int_pot"],
        seismo_f_ext_pot=seismo_data["f_ext_pot"],
        seismo_size=seismo_data["size"],
        # zone LB
        zone_lb_coords=np.asarray(state["zone_lb_coords"], dtype=float),
        zone_lb_times=zone_lb_data["times"],
        zone_lb_hs_abs_frames=zone_lb_data["hs_abs_frames"],
        zone_lb_hs_abs_max=zone_lb_data["hs_abs_max"],
        zone_lb_h_sum=zone_lb_data["h_sum"],
        zone_lb_window=np.asarray(state["zone_lb_window"], dtype=float),
        # zone RB
        zone_rb_coords=np.asarray(state["zone_rb_coords"], dtype=float),
        zone_rb_times=zone_rb_data["times"],
        zone_rb_hs_abs_frames=zone_rb_data["hs_abs_frames"],
        zone_rb_hs_abs_max=zone_rb_data["hs_abs_max"],
        zone_rb_h_sum=zone_rb_data["h_sum"],
        zone_rb_window=np.asarray(state["zone_rb_window"], dtype=float),
    )
    print(
        "[research_n_k_kim_npz] "
        f"saved {os.path.basename(out_path)} "
        f"(dt={dt:.6e}, runtime={wall_total:.2f}s, runtime/dt={runtime_over_dt:.3e})"
    )
    return {
        "N": n_value,
        "K": k_value,
        "KIM": kim_value,
        "dt": dt,
        "runtime_wall_s": wall_total,
        "runtime_wall_over_dt": runtime_over_dt,
        "out_npz": out_path,
    }


def main() -> Dict[str, Any]:
    n_values = list(RESEARCH_CFG["sweep"]["N_values"])
    k_values = list(RESEARCH_CFG["sweep"]["K_values"])
    kim_values = list(RESEARCH_CFG["sweep"]["KIM_values"])
    out_dir = str(RESEARCH_CFG["output"]["dir"])
    manifest_csv = os.path.join(out_dir, str(RESEARCH_CFG["output"]["manifest_csv"]))
    os.makedirs(out_dir, exist_ok=True)

    all_results: List[Dict[str, Any]] = []
    for n_value in n_values:
        for k_value in k_values:
            for kim_value in kim_values:
                cfg = _build_cfg(int(n_value), int(k_value), int(kim_value))
                all_results.append(_run_single_case(cfg, out_dir))

    with open(manifest_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["N", "K", "KIM", "dt", "runtime_wall_s", "runtime_wall_over_dt", "out_npz"])
        for row in all_results:
            writer.writerow(
                [
                    row["N"],
                    row["K"],
                    row["KIM"],
                    f"{float(row['dt']):.16e}",
                    f"{float(row['runtime_wall_s']):.8f}",
                    f"{float(row['runtime_wall_over_dt']):.8e}",
                    row["out_npz"],
                ]
            )
    print(f"[research_n_k_kim_npz] done: {len(all_results)} runs. Manifest: {manifest_csv}")
    return {
        "runs": all_results,
        "manifest_csv": manifest_csv,
    }


if __name__ == "__main__":
    main()
