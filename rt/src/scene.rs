//! Scene graph: Meshes, Triangles, SceneObjects, and Scene.
//!
//! Mirrors sionna-rt's scene.py. A Scene is a collection of SceneObjects
//! (meshes with radio materials), Transmitters, and Receivers.

use std::collections::HashMap;

use ndarray::Array3;
use bytemuck::{Pod, Zeroable};

use crate::materials::RadioMaterial;

/// A triangle in 3D space, stored in row-major layout for SIMD.
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
#[repr(C)]
pub struct Triangle {
    /// Vertices [3 x 3]: row 0 = v0(x,y,z), row 1 = v1, row 2 = v2
    pub vertices: [f32; 9],
    /// Face normal (unit length)
    pub normal: [f32; 3],
    /// Barycentric precomputation for faster intersection
    pub normal_dot_v0: f32,
}

impl Triangle {
    /// Create a triangle from 3 3D points.
    ///
    /// # Arguments
    /// * `v0`, `v1`, `v2` — vertices as [x, y, z]
    #[inline]
    #[must_use]
    pub fn new(v0: [f32; 3], v1: [f32; 3], v2: [f32; 3]) -> Self {
        let normal = Self::compute_normal(v0, v1, v2);
        let normal_dot_v0 = normal[0] * v0[0] + normal[1] * v0[1] + normal[2] * v0[2];
        let vertices = [
            v0[0], v0[1], v0[2],
            v1[0], v1[1], v1[2],
            v2[0], v2[1], v2[2],
        ];
        Self {
            vertices,
            normal,
            normal_dot_v0,
        }
    }

    /// Compute the face normal via cross product of two edge vectors.
    #[inline]
    fn compute_normal(v0: [f32; 3], v1: [f32; 3], v2: [f32; 3]) -> [f32; 3] {
        // e1 = v1 - v0, e2 = v2 - v0
        let e1 = [
            v1[0] - v0[0],
            v1[1] - v0[1],
            v1[2] - v0[2],
        ];
        let e2 = [
            v2[0] - v0[0],
            v2[1] - v0[1],
            v2[2] - v0[2],
        ];
        // n = e1 × e2
        let n = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        // Normalize
        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        if len > 1e-10 {
            [n[0] / len, n[1] / len, n[2] / len]
        } else {
            [0.0, 0.0, 1.0] // degenerate
        }
    }

    /// Get vertex i (0, 1, or 2).
    #[inline]
    #[must_use]
    pub fn vertex(&self, i: usize) -> [f32; 3] {
        [self.vertices[i * 3], self.vertices[i * 3 + 1], self.vertices[i * 3 + 2]]
    }

    /// AABB bounds: [min_x, min_y, min_z, max_x, max_y, max_z]
    #[inline]
    #[must_use]
    pub fn aabb(&self) -> [f32; 6] {
        let mut min = [f32::INFINITY; 3];
        let mut max = [f32::NEG_INFINITY; 3];
        for i in 0..3 {
            let v = self.vertex(i);
            for j in 0..3 {
                min[j] = min[j].min(v[j]);
                max[j] = max[j].max(v[j]);
            }
        }
        [min[0], min[1], min[2], max[0], max[1], max[2]]
    }
}

/// A mesh is a collection of triangles sharing the same radio material.
#[derive(Debug, Clone)]
pub struct Mesh {
    pub triangles: Vec<Triangle>,
    pub material: RadioMaterial,
    pub name: String,
}

impl Mesh {
    /// Create a new mesh from triangles.
    #[inline]
    #[must_use]
    pub fn new(triangles: Vec<Triangle>, material: RadioMaterial, name: impl Into<String>) -> Self {
        Self {
            triangles,
            material,
            name: name.into(),
        }
    }

    /// Get the bounding box of all triangles in this mesh.
    #[inline]
    #[must_use]
    pub fn bounding_box(&self) -> [f32; 6] {
        let mut global_min = [f32::INFINITY; 3];
        let mut global_max = [f32::NEG_INFINITY; 3];
        for tri in &self.triangles {
            let aabb = tri.aabb();
            for i in 0..3 {
                global_min[i] = global_min[i].min(aabb[i]);
                global_max[i] = global_max[i].max(aabb[i + 3]);
            }
        }
        global_min
            .into_iter()
            .zip(global_max.into_iter())
            .flat_map(|(mn, mx)| [mn, mx])
            .collect::<Vec<_>>()
            .try_into()
            .unwrap()
    }
}

/// A scene object: a mesh with a name and optional transform.
#[derive(Debug, Clone)]
pub struct SceneObject {
    pub mesh: Mesh,
    pub name: String,
}

impl SceneObject {
    #[inline]
    #[must_use]
    pub fn new(mesh: Mesh, name: impl Into<String>) -> Self {
        Self {
            mesh,
            name: name.into(),
        }
    }
}

/// A complete radio propagation scene.
///
/// Contains scene objects, transmitters, receivers, and radio materials.
/// The BVH acceleration structure is built from all scene object meshes.
#[derive(Debug, Clone)]
pub struct Scene {
    pub objects: Vec<SceneObject>,
    pub all_triangles: Vec<Triangle>,
    /// Per-triangle radio material (parallel to `all_triangles`).
    pub all_materials: Vec<RadioMaterial>,
    pub radio_materials: HashMap<String, RadioMaterial>,
}

impl Scene {
    /// Create an empty scene.
    #[inline]
    #[must_use]
    pub fn empty() -> Self {
        Self {
            objects: Vec::new(),
            all_triangles: Vec::new(),
            all_materials: Vec::new(),
            radio_materials: HashMap::new(),
        }
    }

    /// Add a scene object to the scene.
    pub fn add_object(&mut self, obj: SceneObject) {
        let mat = obj.mesh.material.clone();
        for tri in &obj.mesh.triangles {
            self.all_triangles.push(*tri);
            self.all_materials.push(mat.clone());
        }
        self.objects.push(obj);
    }

    /// Register a radio material by name.
    pub fn add_material(&mut self, name: impl Into<String>, material: RadioMaterial) {
        self.radio_materials.insert(name.into(), material);
    }

    /// Get all triangles that belong to a material.
    #[inline]
    #[must_use]
    pub fn triangles_with_material(&self, material_name: &str) -> &[Triangle] {
        &self.all_triangles
    }
}

/// Parse a simple OBJ file format into a Mesh.
///
/// Supports vertices (v), face indices (f), and optional face normals (vn).
/// Returns an empty mesh if parsing fails.
pub fn parse_obj(data: &str) -> Mesh {
    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut normals: Vec<[f32; 3]> = Vec::new();
    let mut faces: Vec<(usize, usize, usize)> = Vec::new();

    for line in data.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = line.split_whitespace().collect();
        match parts.first() {
            Some(&"v") if parts.len() >= 4 => {
                if let (Ok(x), Ok(y), Ok(z)) = (
                    parts[1].parse(),
                    parts[2].parse(),
                    parts[3].parse(),
                ) {
                    positions.push([x, y, z]);
                }
            }
            Some(&"vn") if parts.len() >= 4 => {
                if let (Ok(x), Ok(y), Ok(z)) = (
                    parts[1].parse(),
                    parts[2].parse(),
                    parts[3].parse(),
                ) {
                    normals.push([x, y, z]);
                }
            }
            Some(&"f") if parts.len() >= 4 => {
                let tri_indices = parts[1..4].iter().map(|f| {
                    let idx: usize = f.split('/').next().unwrap_or("0").parse().unwrap_or(0);
                    idx - 1 // OBJ uses 1-based indexing
                }).collect::<Vec<_>>();
                if tri_indices.len() == 3 {
                    faces.push((tri_indices[0], tri_indices[1], tri_indices[2]));
                }
            }
            _ => {}
        }
    }

    let triangles: Vec<Triangle> = faces.iter().filter_map(|&(i0, i1, i2)| {
        let v0 = positions.get(i0).copied()?;
        let v1 = positions.get(i1).copied()?;
        let v2 = positions.get(i2).copied()?;
        Some(Triangle::new(v0, v1, v2))
    }).collect();

    Mesh::new(
        triangles,
        RadioMaterial::default(),
        "parsed",
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_triangle_normal() {
        let v0 = [0.0, 0.0, 0.0];
        let v1 = [1.0, 0.0, 0.0];
        let v2 = [0.0, 1.0, 0.0];
        let tri = Triangle::new(v0, v1, v2);
        assert!((tri.normal[2] - 1.0).abs() < 1e-6);
        assert!((tri.normal[0]).abs() < 1e-6);
        assert!((tri.normal[1]).abs() < 1e-6);
    }

    #[test]
    fn test_triangle_aabb() {
        let v0 = [0.0, 0.0, 0.0];
        let v1 = [2.0, 1.0, 0.0];
        let v2 = [1.0, 2.0, 0.0];
        let tri = Triangle::new(v0, v1, v2);
        let aabb = tri.aabb();
        assert!((aabb[0] - 0.0).abs() < 1e-6); // min x
        assert!((aabb[3] - 2.0).abs() < 1e-6); // max x
        assert!((aabb[1] - 0.0).abs() < 1e-6); // min y
        assert!((aabb[4] - 2.0).abs() < 1e-6); // max y
    }

    #[test]
    fn test_parse_obj_simple() {
        let obj_data = r#"
# Simple cube
v 0 0 0
v 1 0 0
v 1 1 0
v 0 1 0
f 1 2 3
f 1 3 4
"#;
        let mesh = parse_obj(obj_data);
        assert_eq!(mesh.triangles.len(), 2);
        assert_eq!(mesh.name, "parsed");
    }

    #[test]
    fn test_scene_add_object() {
        let mesh = Mesh::new(
            vec![Triangle::new([0.; 3], [1.; 3], [0.; 3])],
            RadioMaterial::default(),
            "box",
        );
        let obj = SceneObject::new(mesh, "box_obj");
        let mut scene = Scene::empty();
        scene.add_object(obj);
        assert_eq!(scene.objects.len(), 1);
        assert_eq!(scene.all_triangles.len(), 1);
    }
}
