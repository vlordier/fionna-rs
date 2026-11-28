//! Ray type with Möller-Trumbore triangle intersection test.
//!
//! Mirrors sionna-rt's path.py ray-triangle intersection.

/// A ray: origin + direction.
#[derive(Clone, Copy, Debug)]
pub struct Ray {
    pub origin: [f32; 3],
    pub direction: [f32; 3],
    /// Maximum t for validity (ray length).
    pub max_t: f32,
}

impl Ray {
    /// Create a new ray.
    ///
    /// # Arguments
    /// * `origin` — ray origin [x, y, z]
    /// * `direction` — direction vector (must be normalized)
    /// * `max_t` — maximum valid distance along the ray
    #[inline]
    #[must_use]
    pub fn new(origin: [f32; 3], direction: [f32; 3], max_t: f32) -> Self {
        Self {
            origin,
            direction,
            max_t,
        }
    }

    /// Evaluate the ray at parameter t: O + t * D.
    #[inline]
    #[must_use]
    pub fn at(&self, t: f32) -> [f32; 3] {
        [
            self.origin[0] + t * self.direction[0],
            self.origin[1] + t * self.direction[1],
            self.origin[2] + t * self.direction[2],
        ]
    }

    /// Test intersection with a triangle using Möller-Trumbore algorithm.
    ///
    /// Returns Some(t, u, v) if the ray hits the triangle, where:
    /// - `t` is the distance along the ray
    /// - `u, v` are barycentric coordinates
    ///
    /// Returns `None` if no hit (or hit is behind ray, outside triangle,
    /// or beyond max_t).
    #[inline]
    #[must_use]
    pub fn intersect_triangle(&self, tri: &crate::scene::Triangle) -> Option<(f32, f32, f32)> {
        let v0 = tri.vertex(0);
        let v1 = tri.vertex(1);
        let v2 = tri.vertex(2);

        // Edge vectors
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

        // P = cross(direction, e2)
        let p = [
            self.direction[1] * e2[2] - self.direction[2] * e2[1],
            self.direction[2] * e2[0] - self.direction[0] * e2[2],
            self.direction[0] * e2[1] - self.direction[1] * e2[0],
        ];

        // det = e1 · P
        let det = e1[0] * p[0] + e1[1] * p[1] + e1[2] * p[2];

        // Culling: if det is near zero, ray is parallel to triangle
        const EPSILON: f32 = 1e-8;
        if det.abs() < EPSILON {
            return None;
        }

        let inv_det = 1.0 / det;

        // T = O - v0
        let t_vec = [
            self.origin[0] - v0[0],
            self.origin[1] - v0[1],
            self.origin[2] - v0[2],
        ];

        // u = (T · P) * inv_det
        let u = (t_vec[0] * p[0] + t_vec[1] * p[1] + t_vec[2] * p[2]) * inv_det;

        // Early exit: u must be in [0, 1]
        if u < 0.0 || u > 1.0 {
            return None;
        }

        // Q = cross(T, e1)
        let q = [
            t_vec[1] * e1[2] - t_vec[2] * e1[1],
            t_vec[2] * e1[0] - t_vec[0] * e1[2],
            t_vec[0] * e1[1] - t_vec[1] * e1[0],
        ];

        // v = (direction · Q) * inv_det
        let v = (self.direction[0] * q[0] + self.direction[1] * q[1] + self.direction[2] * q[2]) * inv_det;

        // Early exit: v must be >= 0 and u + v <= 1
        if v < 0.0 || u + v > 1.0 {
            return None;
        }

        // t = (e2 · Q) * inv_det
        let t = (e2[0] * q[0] + e2[1] * q[1] + e2[2] * q[2]) * inv_det;

        // Valid intersection: t > 0 and t < max_t
        if t > EPSILON && t <= self.max_t {
            Some((t, u, v))
        } else {
            None
        }
    }

    /// Test intersection with an axis-aligned bounding box.
    ///
    /// Uses the slab algorithm with tMin/tMax.
    ///
    /// # Arguments
    /// * `aabb` — [min_x, min_y, min_z, max_x, max_y, max_z]
    #[inline]
    #[must_use]
    pub fn intersect_aabb(&self, aabb: &[f32; 6]) -> bool {
        let mut tmin = f32::NEG_INFINITY;
        let mut tmax = f32::INFINITY;

        for i in 0..3 {
            if self.direction[i].abs() < 1e-10 {
                // Ray is parallel to this slab
                if self.origin[i] < aabb[i] || self.origin[i] > aabb[i + 3] {
                    return false;
                }
            } else {
                let t1 = (aabb[i] - self.origin[i]) / self.direction[i];
                let t2 = (aabb[i + 3] - self.origin[i]) / self.direction[i];
                let (lo, hi) = if t1 < t2 { (t1, t2) } else { (t2, t1) };
                tmin = tmin.max(lo);
                tmax = tmax.min(hi);
            }
            if tmax < tmin {
                return false;
            }
        }

        tmax >= 0.0 && tmin <= self.max_t
    }
}

/// An intersection result: which triangle was hit, at what distance.
#[derive(Clone, Copy, Debug)]
pub struct Intersection {
    /// Distance along the ray to the intersection point.
    pub t: f32,
    /// Triangle index in the scene.
    pub tri_index: usize,
    /// Barycentric coordinates (u, v) at the hit point.
    pub barycentric: (f32, f32),
}

impl Intersection {
    /// The 3D position of the intersection.
    #[inline]
    #[must_use]
    pub fn point(&self, ray: &Ray, scene: &crate::scene::Scene) -> [f32; 3] {
        ray.at(self.t)
    }

    /// Check if this is a valid intersection.
    #[inline]
    #[must_use]
    pub fn is_valid(&self) -> bool {
        self.t > 0.0 && self.tri_index < usize::MAX
    }
}

/// Find the nearest intersection between a ray and all triangles in a scene.
///
/// Returns the closest Intersection, or None if no hit.
///
/// # Performance note
/// This is the O(n) brute-force version. In production, use the BVH.
pub fn trace_ray(ray: &Ray, scene: &crate::scene::Scene) -> Option<Intersection> {
    let mut closest: Option<Intersection> = None;

    for (tri_idx, tri) in scene.all_triangles.iter().enumerate() {
        if let Some((t, u, v)) = ray.intersect_triangle(tri) {
            match closest {
                None => {
                    closest = Some(Intersection {
                        t,
                        tri_index: tri_idx,
                        barycentric: (u, v),
                    });
                }
                Some(c) if t < c.t => {
                    closest = Some(Intersection {
                        t,
                        tri_index: tri_idx,
                        barycentric: (u, v),
                    });
                }
                _ => {}
            }
        }
    }

    closest
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::Triangle;

    #[test]
    fn test_ray_at_zero() {
        let ray = Ray::new([1.0, 2.0, 3.0], [0.0, 0.0, 1.0], 10.0);
        assert!((ray.at(0.0)[0] - 1.0).abs() < 1e-6);
        assert!((ray.at(0.0)[2] - 3.0).abs() < 1e-6);
    }

    #[test]
    fn test_ray_at_one() {
        let ray = Ray::new([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 10.0);
        let p = ray.at(5.0);
        assert!((p[2] - 5.0).abs() < 1e-6);
    }

    #[test]
    fn test_triangle_hit() {
        // Triangle in XY plane at z=0, facing +Z
        let tri = Triangle::new([0., 0., 0.], [1., 0., 0.], [0., 1., 0.]);
        let ray = Ray::new([0.5, 0.5, -1.0], [0.0, 0.0, 1.0], 10.0);
        let result = ray.intersect_triangle(&tri);
        assert!(result.is_some());
        let (t, u, v) = result.unwrap();
        assert!((t - 1.0).abs() < 1e-6);
        assert!((u - 0.5).abs() < 1e-6);
        assert!((v - 0.5).abs() < 1e-6);
    }

    #[test]
    fn test_triangle_miss_behind() {
        let tri = Triangle::new([0., 0., 0.], [1., 0., 0.], [0., 1., 0.]);
        // Ray starts inside the triangle, pointing away
        let ray = Ray::new([0.5, 0.5, 0.0], [0.0, 0.0, -1.0], 10.0);
        assert!(ray.intersect_triangle(&tri).is_none());
    }

    #[test]
    fn test_triangle_miss_outside() {
        let tri = Triangle::new([0., 0., 0.], [1., 0., 0.], [0., 1., 0.]);
        // Ray misses the triangle
        let ray = Ray::new([5.0, 5.0, -1.0], [0.0, 0.0, 1.0], 10.0);
        assert!(ray.intersect_triangle(&tri).is_none());
    }

    #[test]
    fn test_aabb_intersect() {
        let aabb = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
        let ray = Ray::new([-1.0, 0.5, 0.5], [1.0, 0.0, 0.0], 10.0);
        assert!(ray.intersect_aabb(&aabb));
    }

    #[test]
    fn test_aabb_miss() {
        let aabb = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
        // Ray far to the left, pointing left
        let ray = Ray::new([-10.0, 5.0, 5.0], [-1.0, 0.0, 0.0], 10.0);
        assert!(!ray.intersect_aabb(&aabb));
    }

    #[test]
    fn test_trace_ray_bruteforce() {
        let tri = Triangle::new([0., 0., 0.], [2., 0., 0.], [0., 2., 0.]);
        let mut scene = crate::scene::Scene::empty();
        scene.add_object(crate::scene::SceneObject::new(
            crate::scene::Mesh::new(vec![tri], crate::materials::RadioMaterial::default(), "box"),
            "box_obj",
        ));
        let ray = Ray::new([1., 1., -5.], [0., 0., 1.], 10.);
        let hit = trace_ray(&ray, &scene);
        assert!(hit.is_some());
        assert!((hit.unwrap().t - 5.0).abs() < 1e-6);
    }
}
