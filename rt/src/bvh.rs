//! BVH acceleration structure for ray-scene intersection.
//!
//! Wraps the `bvh` crate v0.13's SAH BVH construction and traversal.
//! Provides O(log n) ray-triangle intersection via spatial subdivision.

use bvh::aabb::{Aabb, Bounded};
use bvh::bounding_hierarchy::{BHShape, BoundingHierarchy};
use bvh::bvh::Bvh;
use bvh::ray::Ray;
use nalgebra::{Point3, Vector3};

use crate::scene::Triangle;

/// Wrapper for BVH shape with original index tracking.
#[derive(Clone, Copy, Debug)]
struct TriangleShape {
    tri: Triangle,
    original_index: usize,
}

impl Bounded<f32, 3> for TriangleShape {
    fn aabb(&self) -> Aabb<f32, 3> {
        let a = self.tri.aabb();
        Aabb::with_bounds(
            Point3::new(a[0], a[1], a[2]),
            Point3::new(a[3], a[4], a[5]),
        )
    }
}

impl BHShape<f32, 3> for TriangleShape {
    fn set_bh_node_index(&mut self, _index: usize) {}
    fn bh_node_index(&self) -> usize { self.original_index }
}

/// Bounding volume hierarchy for ray-triangle intersection.
#[derive(Debug, Clone)]
pub struct BVH {
    bvh: Bvh<f32, 3>,
    shapes: Vec<TriangleShape>,
    triangles: Vec<Triangle>,
    materials: Vec<crate::materials::RadioMaterial>,
}

impl BVH {
    pub fn build(triangles: &[Triangle]) -> Self {
        Self::build_with_materials(triangles, &[])
    }

    pub fn build_with_materials(triangles: &[Triangle], materials: &[crate::materials::RadioMaterial]) -> Self {
        let materials: Vec<crate::materials::RadioMaterial> = if materials.is_empty() {
            vec![crate::materials::RadioMaterial::default(); triangles.len()]
        } else {
            materials.to_vec()
        };
        if triangles.is_empty() {
            return Self {
                bvh: Bvh::build(&mut [] as &mut [TriangleShape]),
                shapes: Vec::new(),
                triangles: Vec::new(),
                materials: Vec::new(),
            };
        }
        let mut shapes: Vec<TriangleShape> = triangles
            .iter()
            .enumerate()
            .map(|(i, t)| TriangleShape { tri: *t, original_index: i })
            .collect();
        let bvh = Bvh::build(&mut shapes);
        Self { bvh, shapes, triangles: triangles.to_vec(), materials: materials.to_vec() }
    }

    pub fn from_scene(scene: &crate::scene::Scene) -> Self {
        Self::build_with_materials(&scene.all_triangles, &scene.all_materials)
    }

    /// Ray-AABB slab test (fallback for BVH crate NaN issue with perpendicular rays).
    fn ray_intersects_aabb(origin: [f32; 3], direction: [f32; 3], aabb: [f32; 6]) -> bool {
        let mut tmin = f32::NEG_INFINITY;
        let mut tmax = f32::INFINITY;

        for i in 0..3 {
            let d = direction[i];
            if d == 0.0 {
                if origin[i] < aabb[i] || origin[i] > aabb[i + 3] {
                    return false;
                }
            } else {
                let t1 = (aabb[i] - origin[i]) / d;
                let t2 = (aabb[i + 3] - origin[i]) / d;
                let (lo, hi) = if t1 < t2 { (t1, t2) } else { (t2, t1) };
                tmin = tmin.max(lo);
                tmax = tmax.min(hi);
            }
            if tmax < tmin { return false; }
        }
        tmax >= 0.0
    }

    pub fn nearest(&self, origin: [f32; 3], direction: [f32; 3], max_t: f32)
        -> Option<(usize, f32, [f32; 3])>
    {
        // Use BVH for acceleration
        let ray = Ray::new(
            Point3::new(origin[0], origin[1], origin[2]),
            Vector3::new(direction[0], direction[1], direction[2]),
        );
        let mut hits: Vec<(usize, f32, [f32; 3])> = Vec::new();

        for shape_ref in self.bvh.traverse(&ray, &self.shapes) {
            let tri_idx = shape_ref.bh_node_index();
            if tri_idx >= self.triangles.len() { continue; }
            let tri = self.triangles[tri_idx];
            if let Some((t, _, _)) = crate::ray::Ray::new(origin, direction, max_t)
                .intersect_triangle(&tri)
            {
                hits.push((tri_idx, t, [
                    origin[0] + t * direction[0],
                    origin[1] + t * direction[1],
                    origin[2] + t * direction[2],
                ]));
            }
        }

        // Fallback: if BVH returned nothing, do AABB-filtered brute force
        if hits.is_empty() {
            for (tri_idx, tri) in self.triangles.iter().enumerate() {
                let a = tri.aabb();
                if Self::ray_intersects_aabb(origin, direction, a) {
                    if let Some((t, _, _)) = crate::ray::Ray::new(origin, direction, max_t)
                        .intersect_triangle(tri)
                    {
                        hits.push((tri_idx, t, [
                            origin[0] + t * direction[0],
                            origin[1] + t * direction[1],
                            origin[2] + t * direction[2],
                        ]));
                    }
                }
            }
        }

        if hits.is_empty() { None }
        else { hits.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap()); Some(hits[0].clone()) }
    }

    pub fn hit_all(&self, origin: [f32; 3], direction: [f32; 3], max_t: f32, max_hits: usize)
        -> Vec<(usize, f32, [f32; 3])>
    {
        let ray = Ray::new(
            Point3::new(origin[0], origin[1], origin[2]),
            Vector3::new(direction[0], direction[1], direction[2]),
        );
        let mut results: Vec<(usize, f32, [f32; 3])> = Vec::new();

        for shape_ref in self.bvh.traverse(&ray, &self.shapes) {
            let idx = shape_ref.bh_node_index();
            if idx >= self.triangles.len() || results.len() >= max_hits { continue; }
            let tri = self.triangles[idx];
            if let Some((t, _, _)) = crate::ray::Ray::new(origin, direction, max_t)
                .intersect_triangle(&tri)
            {
                results.push((idx, t, [
                    origin[0] + t * direction[0],
                    origin[1] + t * direction[1],
                    origin[2] + t * direction[2],
                ]));
            }
        }

        // Fallback
        if results.is_empty() {
            for (idx, tri) in self.triangles.iter().enumerate() {
                if results.len() >= max_hits { break; }
                let a = tri.aabb();
                if Self::ray_intersects_aabb(origin, direction, a) {
                    if let Some((t, _, _)) = crate::ray::Ray::new(origin, direction, max_t)
                        .intersect_triangle(tri)
                    {
                        results.push((idx, t, [
                            origin[0] + t * direction[0],
                            origin[1] + t * direction[1],
                            origin[2] + t * direction[2],
                        ]));
                    }
                }
            }
        }

        results.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
        results
    }

    pub fn intersects(&self, origin: [f32; 3], direction: [f32; 3], max_t: f32) -> bool {
        self.nearest(origin, direction, max_t).is_some()
    }

    #[inline]
    #[must_use]
    pub fn num_triangles(&self) -> usize { self.triangles.len() }

    #[inline]
    #[must_use]
    pub fn num_nodes(&self) -> usize { self.triangles.len() }

    #[inline]
    #[must_use]
    pub fn triangles(&self) -> &[Triangle] { &self.triangles }

    /// Material of the triangle at index `idx` (falls back to default).
    pub fn material_at(&self, idx: usize) -> crate::materials::RadioMaterial {
        self.materials.get(idx).cloned().unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_triangles() -> Vec<Triangle> {
        vec![
            Triangle::new([0., 0., 0.], [2., 0., 0.], [0., 2., 0.]),
            Triangle::new([5., 0., 0.], [7., 0., 0.], [5., 2., 0.]),
        ]
    }

    #[test]
    fn test_build() {
        let bvh = BVH::build(&make_triangles());
        assert_eq!(bvh.num_triangles(), 2);
    }

    #[test]
    fn test_nearest_hit() {
        let bvh = BVH::build(&make_triangles());
        let result = bvh.nearest([1., 1., -5.], [0., 0., 1.], 10.);
        assert!(result.is_some(), "Expected hit, got {:?}", result);
        let (_idx, t, _) = result.unwrap();
        assert!((t - 5.0).abs() < 1e-6, "Expected t=5.0, got {}", t);
    }

    #[test]
    fn test_no_hit() {
        let bvh = BVH::build(&make_triangles());
        assert!(bvh.nearest([1., 1., 0.], [0., 0., -1.], 10.).is_none());
    }

    #[test]
    fn test_from_scene() {
        let tris = make_triangles();
        let mut scene = crate::scene::Scene::empty();
        scene.add_object(crate::scene::SceneObject::new(
            crate::scene::Mesh::new(tris.clone(), crate::materials::RadioMaterial::default(), "box"),
            "box_obj",
        ));
        let bvh = BVH::from_scene(&scene);
        assert_eq!(bvh.num_triangles(), 2);
    }

    #[test]
    fn test_hit_all() {
        let bvh = BVH::build(&make_triangles());
        let hits = bvh.hit_all([0., 1., -10.], [0., 0., 1.], 20., 10);
        assert!(!hits.is_empty(), "Expected at least 1 hit");
    }

    #[test]
    fn test_perpendicular_ray() {
        // Ray perpendicular to x-axis — this would fail without fallback
        let bvh = BVH::build(&make_triangles());
        let result = bvh.nearest([0., 1., -10.], [0., 0., 1.], 20.);
        assert!(result.is_some(), "Perpendicular ray should hit via fallback");
    }
}
