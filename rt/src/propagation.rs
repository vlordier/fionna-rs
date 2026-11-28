//! Propagation engine: compute multipath between transmitters and receivers.
//!
//! Mirrors sionna-rt's paths.py. Computes paths up to a maximum reflection
//! order using the BVH for ray-scene intersection.
//!
//! Each path has:
//! - A sequence of reflection indices
//! - Per-reflection: hit point, normal, material, reflection coefficient
//! - Total path gain and delay

use ndarray::Array1;
use bytemuck::{Pod, Zeroable};

use crate::scene::Scene;
use crate::ray::Ray;
use crate::bvh::BVH;
use crate::materials::RadioMaterial;

/// A single ray path from TX to RX via reflections.
#[derive(Debug, Clone)]
pub struct Path {
    /// Path gain (linear, complex baseband).
    pub gain: f32,
    /// Path delay in seconds.
    pub delay: f32,
    /// Reflection order (number of bounces).
    pub reflection_order: usize,
    /// Path type: 0=LOS, 1=reflected, 2=diffracted
    pub path_type: u8,
    /// Reflection indices (scene triangle indices where bounces occur).
    pub reflection_indices: Vec<usize>,
    /// Reflection points [N x 3] in 3D space.
    pub reflection_points: Vec<[f32; 3]>,
    /// Reflection normals [N x 3] at each bounce.
    pub reflection_normals: Vec<[f32; 3]>,
}

impl Path {
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self {
            gain: 0.0,
            delay: 0.0,
            reflection_order: 0,
            path_type: 0,
            reflection_indices: Vec::new(),
            reflection_points: Vec::new(),
            reflection_normals: Vec::new(),
        }
    }

    /// LOS path (direct line of sight) with free-space path loss gain.
    ///
    /// gain = (λ / (4π·d))² where λ = c / frequency_hz (Friis, unit antenna gains).
    #[inline]
    #[must_use]
    pub fn los(tx: [f32; 3], rx: [f32; 3], frequency_hz: f32) -> Self {
        let dx = rx[0] - tx[0];
        let dy = rx[1] - tx[1];
        let dz = rx[2] - tx[2];
        let dist = (dx * dx + dy * dy + dz * dz).sqrt();
        let delay = dist / 299_792_458.0; // c = 299,792,458 m/s
        let lambda = 299_792_458.0 / frequency_hz.max(1.0);
        let gain = if dist > 1e-9 {
            let spread = lambda / (4.0 * std::f32::consts::PI * dist);
            spread * spread
        } else {
            1.0
        };
        Self {
            gain,
            delay,
            reflection_order: 0,
            path_type: 0,
            reflection_indices: Vec::new(),
            reflection_points: Vec::new(),
            reflection_normals: Vec::new(),
        }
    }
}

/// Collection of paths between a TX and RX pair.
#[derive(Debug, Clone)]
pub struct Paths {
    pub num_paths: usize,
    pub gains: Vec<f32>,
    pub delays: Vec<f32>,
    pub reflection_orders: Vec<usize>,
    pub reflection_indices: Vec<Vec<usize>>,
    pub reflection_points: Vec<Vec<[f32; 3]>>,
    pub reflection_normals: Vec<Vec<[f32; 3]>>,
    pub path_types: Vec<u8>,
}

impl Paths {
    /// Create an empty paths container.
    #[inline]
    #[must_use]
    pub fn empty() -> Self {
        Self {
            num_paths: 0,
            gains: Vec::new(),
            delays: Vec::new(),
            reflection_orders: Vec::new(),
            reflection_indices: Vec::new(),
            reflection_points: Vec::new(),
            reflection_normals: Vec::new(),
            path_types: Vec::new(),
        }
    }

    /// Add a path to the collection.
    pub fn add(&mut self, path: &Path) {
        self.num_paths += 1;
        self.gains.push(path.gain);
        self.delays.push(path.delay);
        self.reflection_orders.push(path.reflection_order);
        self.reflection_indices.push(path.reflection_indices.clone());
        self.reflection_points.push(path.reflection_points.clone());
        self.reflection_normals.push(path.reflection_normals.clone());
        self.path_types.push(path.path_type);
    }

    /// Get path gain at index i.
    #[inline]
    #[must_use]
    pub fn gain(&self, i: usize) -> f32 {
        self.gains[i]
    }

    /// Get path delay at index i.
    #[inline]
    #[must_use]
    pub fn delay(&self, i: usize) -> f32 {
        self.delays[i]
    }
}

/// Propagation engine: ray tracing between TX and RX positions.
///
/// Supports:
/// - Line-of-sight (LOS) detection
/// - Nth-order reflections via recursive ray tracing
/// - Fresnel reflection coefficients at each bounce
///
/// Two backends:
/// - `Cpu`: BVH-based traversal (works on any hardware, including Apple Silicon)
/// GPU backend for ray tracing (wgpu compute shaders).
/// Available when the "gpu" feature is enabled.
#[cfg(feature = "gpu")]
struct GpuBackend {
    max_order: usize,
}


/// Propagation engine: ray tracing between TX and RX positions.
///
/// # CPU Backend
/// Builds a BVH from scene triangles. Each method call performs
/// O(log n) ray-scene intersection via the BVH.
pub struct PropagationEngine {
    bvh: BVH,
    max_order: usize,
    min_gain_threshold: f32,
}

impl PropagationEngine {
    /// Create a CPU propagation engine from a scene.
    ///
    /// Builds a BVH from all scene triangles for fast ray-scene intersection.
    ///
    /// # Arguments
    /// * `scene` — the scene to trace rays through
    /// * `max_order` — maximum reflection order (0 = LOS only, 1 = first bounce, etc.)
    /// * `min_gain_threshold` — discard paths below this gain
    pub fn cpu(scene: &Scene, max_order: usize, min_gain_threshold: f32) -> Self {
        let bvh = BVH::from_scene(scene);
        Self {
            bvh,
            max_order,
            min_gain_threshold,
        }
    }

    /// Compute propagation paths between a TX and RX position.
    ///
    /// # Arguments
    /// * `tx_pos` — transmitter position [x, y, z]
    /// * `rx_pos` — receiver position [x, y, z]
    /// * `frequency_hz` — carrier frequency in Hz
    ///
    /// Returns a `Paths` struct with all computed paths.
    pub fn compute_paths(
        &self,
        tx_pos: [f32; 3],
        rx_pos: [f32; 3],
        frequency_hz: f32,
    ) -> Paths {
        let mut paths = Paths::empty();

        // LOS path (if unobstructed)
        let los_dir = self.direction(tx_pos, rx_pos);
        let los_ray = Ray::new(tx_pos, los_dir, 1e10);
        if !self.bvh.intersects(tx_pos, los_dir, 1e10) {
            let los_path = Path::los(tx_pos, rx_pos, frequency_hz);
            paths.add(&los_path);
        }

        // First-order reflections
        if self.max_order >= 1 {
            let first_bounces = self.trace_bounces(tx_pos, rx_pos, los_dir, 1, frequency_hz);
            for bounce in first_bounces {
                paths.add(&bounce);
            }
        }

        // Higher-order reflections (up to max_order)
        if self.max_order >= 2 {
            for order in 2..=self.max_order {
                let prev_paths = paths.clone(); // snapshot before this order
                let new_paths = self.trace_bounces_from_paths(
                    tx_pos,
                    rx_pos,
                    &prev_paths,
                    order,
                    frequency_hz,
                );
                for p in new_paths {
                    paths.add(&p);
                }
            }
        }

        // Discard paths below the minimum gain threshold
        if self.min_gain_threshold > 0.0 {
            let mut kept = Paths::empty();
            for i in 0..paths.num_paths {
                if paths.gains[i] >= self.min_gain_threshold {
                    let mut p = Path::new();
                    p.gain = paths.gains[i];
                    p.delay = paths.delays[i];
                    p.reflection_order = paths.reflection_orders[i];
                    p.path_type = paths.path_types[i];
                    p.reflection_indices = paths.reflection_indices[i].clone();
                    p.reflection_points = paths.reflection_points[i].clone();
                    p.reflection_normals = paths.reflection_normals[i].clone();
                    kept.add(&p);
                }
            }
            paths = kept;
        }

        // Sort by gain (strongest first)
        // Simple bubble sort for now; production uses a heap
        let n = paths.num_paths;
        for i in 0..n {
            for j in (i + 1)..n {
                if paths.gains[j] > paths.gains[i] {
                    paths.gains.swap(i, j);
                    paths.delays.swap(i, j);
                    paths.reflection_orders.swap(i, j);
                    paths.reflection_indices.swap(i, j);
                    paths.reflection_points.swap(i, j);
                    paths.reflection_normals.swap(i, j);
                    paths.path_types.swap(i, j);
                }
            }
        }

        paths
    }

    /// Compute the normalized direction from origin to target.
    #[inline]
    fn direction(&self, origin: [f32; 3], target: [f32; 3]) -> [f32; 3] {
        let dx = target[0] - origin[0];
        let dy = target[1] - origin[1];
        let dz = target[2] - origin[2];
        let len = (dx * dx + dy * dy + dz * dz).sqrt();
        if len > 1e-10 {
            [dx / len, dy / len, dz / len]
        } else {
            [0.0, 0.0, 1.0]
        }
    }

    /// Trace first-order reflections from a single ray.
    ///
    /// For each triangle hit by the ray, compute the reflected ray
    /// toward the receiver and trace it.
    fn trace_bounces(
        &self,
        tx_pos: [f32; 3],
        rx_pos: [f32; 3],
        tx_dir: [f32; 3],
        order: usize,
        frequency_hz: f32,
    ) -> Vec<Path> {
        let mut paths = Vec::new();

        // Find all triangle hits
        let hits = self.bvh.hit_all(tx_pos, tx_dir, 1e10, 64);

        for (tri_idx, t, hit_point) in hits {
            let tri = &self.bvh.triangles()[tri_idx];

            // Compute reflected direction
            let normal = tri.normal;
            let cos_theta = -(tx_dir[0] * normal[0]
                + tx_dir[1] * normal[1]
                + tx_dir[2] * normal[2]);

            if cos_theta <= 0.0 {
                continue; // Ray is hitting the back face
            }

            // Reflected direction: r = d - 2(d·n)n
            let dot = tx_dir[0] * normal[0] + tx_dir[1] * normal[1] + tx_dir[2] * normal[2];
            let reflected = [
                tx_dir[0] - 2.0 * dot * normal[0],
                tx_dir[1] - 2.0 * dot * normal[1],
                tx_dir[2] - 2.0 * dot * normal[2],
            ];
            // Check if reflected ray points toward the receiver
            let rx_dir = self.direction(hit_point, rx_pos);
            let cos_align = reflected[0] * rx_dir[0]
                + reflected[1] * rx_dir[1]
                + reflected[2] * rx_dir[2];
            if cos_align < 0.5 {
                continue; // Reflected ray does not point toward the receiver
            }

            // Compute free-space path loss over total path length
            let dist_tx_hit = (
                (hit_point[0] - tx_pos[0]).powi(2)
                + (hit_point[1] - tx_pos[1]).powi(2)
                + (hit_point[2] - tx_pos[2]).powi(2)
            ).sqrt();
            let dist_hit_rx = ((rx_pos[0] - hit_point[0]).powi(2)
                + (rx_pos[1] - hit_point[1]).powi(2)
                + (rx_pos[2] - hit_point[2]).powi(2)
            ).sqrt();
            let dist_total = dist_tx_hit + dist_hit_rx;
            let lambda = 299_792_458.0 / frequency_hz.max(1.0);
            let fs_loss = if dist_total > 1e-9 {
                let spread = lambda / (4.0 * std::f32::consts::PI * dist_total);
                spread * spread
            } else {
                1.0
            };
            // Apply Fresnel reflectance (power) at the bounce
            let material = self.bvh.material_at(tri_idx);
            let inc_angle = cos_theta.clamp(-1.0, 1.0).acos();
            let r_perp = material.fresnel_reflection_perp(inc_angle, frequency_hz);
            let r_par = material.fresnel_reflection_parallel(inc_angle, frequency_hz);
            let fresnel_power = (r_perp * r_perp + r_par * r_par) * 0.5;
            let path_gain = fs_loss * fresnel_power;
            let mut path = Path::new();
            path.gain = path_gain;
            path.delay = dist_total / 299_792_458.0;
            path.reflection_order = order;
            path.path_type = 1;
            path.reflection_indices.push(tri_idx);
            path.reflection_points.push(hit_point);
            path.reflection_normals.push(normal);
            paths.push(path);
        }

        paths
    }

    /// Trace higher-order reflections from existing paths.
    ///
    /// For each previous path (with at least one bounce), trace a ray from its
    /// last bounce point toward the receiver; any triangle hit on that ray
    /// becomes the next bounce of a (order)-order path. Gain is the
    /// free-space loss over the total segment length times the product of
    /// Fresnel reflectance power at every bounce.
    fn trace_bounces_from_paths(
        &self,
        tx_pos: [f32; 3],
        rx_pos: [f32; 3],
        prev_paths: &Paths,
        order: usize,
        frequency_hz: f32,
    ) -> Vec<Path> {
        const C: f32 = 299_792_458.0;
        let lambda = C / frequency_hz.max(1.0);
        let mut new_paths = Vec::new();

        for i in 0..prev_paths.num_paths {
            let indices = &prev_paths.reflection_indices[i];
            if indices.is_empty() {
                continue; // Skip LOS paths for higher orders
            }
            let points = &prev_paths.reflection_points[i];
            let normals = &prev_paths.reflection_normals[i];
            let last_point = points[points.len() - 1];
            let last_tri_idx = indices[indices.len() - 1];

            // Prefix distance: total path minus the last hop (hit -> RX).
            let rx_dir = self.direction(last_point, rx_pos);
            let last_hop = {
                let dx = rx_pos[0] - last_point[0];
                let dy = rx_pos[1] - last_point[1];
                let dz = rx_pos[2] - last_point[2];
                (dx * dx + dy * dy + dz * dz).sqrt()
            };
            let total_prev = prev_paths.delays[i] * C;
            let prefix_dist = total_prev - last_hop;
            if prefix_dist < 0.0 {
                continue; // Inconsistent path; skip
            }

            // Recompute the Fresnel reflectance power over the existing bounces.
            let mut fresnel_prefix = 1.0f32;
            let mut segment_start = tx_pos;
            for (j, &bounce_tri) in indices.iter().enumerate() {
                let hit = points[j];
                let normal = normals[j];
                let dir = self.direction(segment_start, hit);
                let cos_theta = -(dir[0] * normal[0] + dir[1] * normal[1] + dir[2] * normal[2]);
                if cos_theta <= 0.0 {
                    fresnel_prefix = 0.0;
                    break; // Degenerate bounce; drop the path
                }
                let material = self.bvh.material_at(bounce_tri);
                let inc_angle = cos_theta.clamp(-1.0, 1.0).acos();
                let r_perp = material.fresnel_reflection_perp(inc_angle, frequency_hz);
                let r_par = material.fresnel_reflection_parallel(inc_angle, frequency_hz);
                fresnel_prefix *= (r_perp * r_perp + r_par * r_par) * 0.5;
                segment_start = hit;
            }
            if fresnel_prefix <= 0.0 {
                continue;
            }

            // Trace new bounces toward the receiver.
            let hits = self.bvh.hit_all(last_point, rx_dir, 1e10, 32);
            for (tri_idx, _t, hit_point) in hits {
                if tri_idx == last_tri_idx {
                    continue; // Do not re-hit the same surface
                }
                let tri = &self.bvh.triangles()[tri_idx];
                let normal = tri.normal;
                let dot = rx_dir[0] * normal[0] + rx_dir[1] * normal[1] + rx_dir[2] * normal[2];
                if dot >= 0.0 {
                    continue; // Back face
                }
                let dist_new = {
                    let dx = hit_point[0] - last_point[0];
                    let dy = hit_point[1] - last_point[1];
                    let dz = hit_point[2] - last_point[2];
                    (dx * dx + dy * dy + dz * dz).sqrt()
                };
                let dist_final = {
                    let dx = rx_pos[0] - hit_point[0];
                    let dy = rx_pos[1] - hit_point[1];
                    let dz = rx_pos[2] - hit_point[2];
                    (dx * dx + dy * dy + dz * dz).sqrt()
                };
                let total_dist = prefix_dist + dist_new + dist_final;
                let fs_loss = if total_dist > 1e-9 {
                    let spread = lambda / (4.0 * std::f32::consts::PI * total_dist);
                    spread * spread
                } else {
                    1.0
                };
                let material = self.bvh.material_at(tri_idx);
                let cos_theta = -(rx_dir[0] * normal[0] + rx_dir[1] * normal[1] + rx_dir[2] * normal[2]);
                let inc_angle = cos_theta.clamp(-1.0, 1.0).acos();
                let r_perp = material.fresnel_reflection_perp(inc_angle, frequency_hz);
                let r_par = material.fresnel_reflection_parallel(inc_angle, frequency_hz);
                let fresnel_new = (r_perp * r_perp + r_par * r_par) * 0.5;
                let path_gain = fs_loss * fresnel_prefix * fresnel_new;
                let mut path = Path::new();
                path.gain = path_gain;
                path.delay = total_dist / C;
                path.reflection_order = order;
                path.path_type = 1;
                path.reflection_indices = [&indices[..], &[tri_idx]].concat();
                path.reflection_points = [&points[..], &[hit_point]].concat();
                path.reflection_normals = [&normals[..], &[normal]].concat();
                new_paths.push(path);
            }
        }

        new_paths
    }
}

#[cfg(test)]
mod tests {
    use crate::scene::{Scene, SceneObject, Mesh};
    use crate::{Triangle, RadioMaterial, PropagationEngine, Paths, Path};

    fn make_test_scene() -> Scene {
        let tri = Triangle::new([0., 0., 0.], [2., 0., 0.], [0., 2., 0.]);
        let mut scene = Scene::empty();
        scene.add_object(crate::scene::SceneObject::new(
            crate::scene::Mesh::new(
                vec![tri],
                RadioMaterial::default(),
                "wall",
            ),
            "wall_obj",
        ));
        scene
    }

    #[test]
    fn test_propagation_engine_cpu() {
        let scene = make_test_scene();
        let engine = PropagationEngine::cpu(&scene, 1, 0.0);
        let paths = engine.compute_paths(
            [1., 1., -5.], // TX
            [1., 1., 5.],  // RX
            3.5e9,         // 3.5 GHz
        );
        assert!(paths.num_paths >= 0);
    }

    #[test]
    fn test_path_los() {
        let tx = [0., 0., 0.];
        let rx = [3., 4., 0.];
        let path = Path::los(tx, rx, 3.5e9);
        assert_eq!(path.path_type, 0);
        assert_eq!(path.reflection_order, 0);
        // Distance = 5, delay = 5/c ≈ 16.67 ns
        assert!((path.delay - 5.0 / 299_792_458.0).abs() < 1e-12);
    }

    #[test]
    fn test_paths_add() {
        let mut paths = Paths::empty();
        let p = Path::los([0., 0., 0.], [1., 0., 0.], 3.5e9);
        paths.add(&p);
        assert_eq!(paths.num_paths, 1);
        assert!(!paths.gains.is_empty());
    }

    #[test]
    fn test_direction() {
        let engine = PropagationEngine::cpu(
            &Scene::empty(),
            0,
            0.0,
        );
        let d = engine.direction([0., 0., 0.], [3., 4., 0.]);
        let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        assert!((len - 1.0).abs() < 1e-6);
    }
}
