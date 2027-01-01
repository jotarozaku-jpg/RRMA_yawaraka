from dataclasses import dataclass
import numpy as np


@dataclass
class SoftBody:
    """Arrays that describe one soft object (metres; n nodes, c cells, s surface vertices, t triangles, a anchors).

    h           typical cell size
    node_x      (n,3) rest positions of the nodes
    cell_nodes  (c,8) nodes of each hexahedron, corner i+2j+4k with i, j, k in {0,1} along its x, y, z (right-handed)
    cell_fill   (c)   share of the cell that holds material, 0..1
    cell_mat    (c)   index into the list of materials
    surf_x      (s,3) surface vertices;  surf_tri (t,3) triangles, counter-clockwise seen from outside
    surf_cell   (s)   cell that carries the vertex;  surf_w (s,8) weights of its nodes
    surf_part   (s)   label: only vertices with different labels can collide with each other
    anchor_*    points tied to the base: position, outward normal (unit length is not needed), area, cell, weights
    fiber_dir   (c,3) fibre direction for Material.fiber_k
    anchor_slip (a)   multiplies Anchor.slip_limit for each anchor (1 if left out)
    mass_floor  smallest mass of a node in kg; keeps sliver cells from shortening the time step
    """
    h: float
    node_x: np.ndarray
    cell_nodes: np.ndarray
    cell_fill: np.ndarray
    cell_mat: np.ndarray
    surf_x: np.ndarray
    surf_tri: np.ndarray
    surf_cell: np.ndarray
    surf_w: np.ndarray
    surf_part: np.ndarray
    anchor_x: np.ndarray
    anchor_n: np.ndarray
    anchor_area: np.ndarray
    anchor_cell: np.ndarray
    anchor_w: np.ndarray
    fiber_dir: np.ndarray | None = None
    anchor_slip: np.ndarray | None = None
    mass_floor: float | None = None
