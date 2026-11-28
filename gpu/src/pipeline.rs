//! GPU compute context with pipeline caching and batched dispatch.

use std::collections::HashMap;
use std::sync::Arc;
use wgpu::util::DeviceExt;

use crate::GpuError;

struct CachedPipeline {
    pipeline: Arc<wgpu::ComputePipeline>,
}

pub struct GpuContext {
    pub(crate) device: Arc<wgpu::Device>,
    pub(crate) queue: Arc<wgpu::Queue>,
    /// Cache key: pointer addresses of shader source string and bind group layout.
    pipelines: std::sync::Mutex<HashMap<(usize, usize), CachedPipeline>>,
}

impl GpuContext {
    pub fn from_parts(device: Arc<wgpu::Device>, queue: Arc<wgpu::Queue>) -> Self {
        Self { device, queue, pipelines: HashMap::new().into() }
    }

    pub async fn create() -> Option<Self> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::default());
        let adapter = instance.request_adapter(&wgpu::RequestAdapterOptions::default()).await?;
        let (device, queue) = adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: None, required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::downlevel_defaults(), memory_hints: Default::default(),
            }, None,
        ).await.ok()?;
        Some(Self { device: Arc::new(device), queue: Arc::new(queue), pipelines: HashMap::new().into() })
    }

    pub fn device(&self) -> &wgpu::Device { &self.device }
    pub fn queue(&self) -> &wgpu::Queue { &self.queue }
    pub fn poll(&self) { self.device.poll(wgpu::Maintain::Poll); }
    pub fn poll_wait(&self) { self.device.poll(wgpu::Maintain::Wait); }

    pub fn upload<T: bytemuck::Pod>(&self, data: &[T]) -> wgpu::Buffer {
        self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("upload"), contents: bytemuck::cast_slice(data),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        })
    }

    pub fn upload_uniform<T: bytemuck::Pod>(&self, data: &[T]) -> wgpu::Buffer {
        self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("upload_uniform"), contents: bytemuck::cast_slice(data),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_SRC,
        })
    }

    pub fn create_rw<T: bytemuck::Pod>(&self, len: usize) -> wgpu::Buffer {
        let size = (std::mem::size_of::<T>() * len) as u64;
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rw"), size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    }

    pub fn download<T: bytemuck::Pod>(&self, gpu_buf: &wgpu::Buffer, _len: usize) -> Vec<T> {
        let size = gpu_buf.size();
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("staging"), size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("download"),
        });
        encoder.copy_buffer_to_buffer(gpu_buf, 0, &staging, 0, size);
        self.queue.submit(std::iter::once(encoder.finish()));
        let slice = staging.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        self.device.poll(wgpu::Maintain::Wait);
        let mapped = slice.get_mapped_range();
        let result = bytemuck::cast_slice(&mapped).to_vec();
        drop(mapped); drop(staging); result
    }

    /// Get or create a cached compute pipeline.
    /// Keyed by shader_source pointer and bind_group_layout pointer.
    /// Since the same shader source string has the same address within a single
    /// run (string literals), this works for the same kernel called multiple times.
    /// Different kernels use different shader sources (different addresses).
    pub fn get_or_create_pipeline(
        &self,
        shader_source: &str,
        bind_group_layout: &wgpu::BindGroupLayout,
    ) -> Arc<wgpu::ComputePipeline> {
        let shader_ptr = shader_source.as_ptr() as usize;
        let bgl_ptr = std::ptr::from_ref(bind_group_layout) as usize;
        let key = (shader_ptr, bgl_ptr);

        {
            let cache = self.pipelines.lock().unwrap();
            if let Some(cached) = cache.get(&key) {
                return cached.pipeline.clone();
            }
            drop(cache);
        }

        let shader = self.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("cached_shader"),
            source: wgpu::ShaderSource::Wgsl(shader_source.into()),
        });

        let bgl_arc = Arc::new(bind_group_layout.clone());
        let layout = self.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("cached_layout"),
            bind_group_layouts: &[bgl_arc.as_ref()],
            push_constant_ranges: &[],
        });

        let pipeline = self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cached_pipeline"),
            layout: Some(&layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        let arc = Arc::new(pipeline);
        let mut cache = self.pipelines.lock().unwrap();
        cache.insert(key, CachedPipeline { pipeline: arc.clone() });
        arc
    }
}


// ─── Batched dispatch ───────────────────────────────────────────────────────

pub struct GpuBatch {
    entries: Vec<BatchEntry>,
}

struct BatchEntry {
    pipeline: Arc<wgpu::ComputePipeline>,
    bind_group: Arc<wgpu::BindGroup>,
    workgroups: [u32; 3],
    output_buffers: Vec<(wgpu::Buffer, usize)>,
}

impl GpuBatch {
    pub fn new() -> Self { Self { entries: Vec::new() } }

    pub fn dispatch(
        &mut self,
        ctx: &GpuContext,
        shader_source: &str,
        bind_group: Arc<wgpu::BindGroup>,
        bind_group_layout: Arc<wgpu::BindGroupLayout>,
        workgroups: [u32; 3],
        output_buffers: Vec<(wgpu::Buffer, usize)>,
    ) {
        let pipeline = ctx.get_or_create_pipeline(shader_source, &bind_group_layout);
        self.entries.push(BatchEntry {
            pipeline, bind_group, workgroups, output_buffers,
        });
    }

    /// Submit all dispatches and download results (blocking).
    pub fn submit_sync<T: bytemuck::Pod>(
        &self, ctx: &GpuContext,
    ) -> Result<Vec<Vec<T>>, GpuError> {
        let mut encoder = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("batch_submit"),
        });

        for entry in &self.entries {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&entry.pipeline);
            pass.set_bind_group(0, &*entry.bind_group, &[]);
            pass.dispatch_workgroups(entry.workgroups[0], entry.workgroups[1], entry.workgroups[2]);
            drop(pass);
        }

        let mut results: Vec<Vec<T>> = Vec::with_capacity(
            self.entries.iter().map(|e| e.output_buffers.len()).sum()
        );

        for entry in &self.entries {
            for (buf, _buf_len) in &entry.output_buffers {
                let size = buf.size();
                let staging = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("batch_staging"), size,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                encoder.copy_buffer_to_buffer(buf, 0, &staging, 0, size);
                let slice = staging.slice(..);
                slice.map_async(wgpu::MapMode::Read, |_| {});
                ctx.device.poll(wgpu::Maintain::Wait);
                let mapped = slice.get_mapped_range();
                let flat: Vec<T> = bytemuck::cast_slice(&mapped).to_vec();
                results.push(flat);
                drop(mapped); drop(staging);
            }
        }

        ctx.queue.submit(std::iter::once(encoder.finish()));
        Ok(results)
    }
}

impl Clone for GpuContext {
    fn clone(&self) -> Self {
        let cache = {
            let guard = self.pipelines.lock().unwrap();
            let mut cloned = HashMap::with_capacity(guard.len());
            for (k, v) in guard.iter() {
                cloned.insert(*k, CachedPipeline { pipeline: v.pipeline.clone() });
            }
            cloned
        };
        Self {
            device: self.device.clone(),
            queue: self.queue.clone(),
            pipelines: cache.into(),
        }
    }
}
