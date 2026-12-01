"""Geometry builders for radiative transfer simulation."""
import trimesh
import numpy as np

def box_with_baffle(subdivisions=4, box_extents=(2.0,2.0,2.0), baffle_extents=(0.15,1.0,1.0)):
    outer = trimesh.creation.box(extents=list(box_extents))
    outer.invert()
    baffle = trimesh.creation.box(extents=list(baffle_extents))
    mesh = trimesh.util.concatenate([outer, baffle])
    for _ in range(subdivisions):
        mesh = mesh.subdivide()
    mesh.merge_vertices()
    return mesh

def sphere_cavity(radius=1.0, subdivisions=4):
    mesh = trimesh.creation.icosphere(subdivisions=subdivisions, radius=radius)
    mesh.invert()
    return mesh

def cylinder_cavity(radius=1.0, height=2.0, sections=32):
    mesh = trimesh.creation.cylinder(radius=radius, height=height, sections=sections)
    mesh.invert()
    return mesh

def torus_cavity(major=1.0, minor=0.3, sections=32):
    mesh = trimesh.creation.torus(major_radius=major, minor_radius=minor, major_sections=sections, minor_sections=sections)
    mesh.invert()
    return mesh

GEOMETRIES = {
    "box_baffle": box_with_baffle,
    "sphere": sphere_cavity,
    "cylinder": cylinder_cavity,
    "torus": torus_cavity,
}
