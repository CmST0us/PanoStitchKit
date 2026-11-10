// SPDX-License-Identifier: LicenseRef-Proprietary

//! 网格的顶点数组对象与它的五个缓冲。
//!
//! 拆出来的理由与资源缓存相同：**每个用网格的 kernel 都需要它，但没有一个 kernel 应该
//! 拥有它**。顶点位置与索引只随网格尺寸变，两眼 UV 每帧都变，model UV 只有柱面路径
//! 要——三种更新频率不混在一个类里。
//!
//! 重建的判据是**几何变了**：尺寸变或 model UV 的需求变。只有 UV 内容变时走
//! `glBufferSubData`，不重建 VAO。
//!
//! attribute 布局固定：0=位置(float4)、1=master UV(float2)、2=slave UV(float2)、
//! 3=model UV(float2)。着色器里的 `layout(location=)` 必须与此一致。

use std::sync::Arc;

use pano_contracts::WarpMeshView;
use pano_core::{Error, ErrorCode, Status, domain};

use crate::gl_api::{GlApi, check_gl_error};
use crate::gl_types::{
    GL_ARRAY_BUFFER, GL_DYNAMIC_DRAW, GL_ELEMENT_ARRAY_BUFFER, GL_FALSE, GL_FLOAT, GL_STATIC_DRAW,
    GlBoolean, GlEnum, GlInt, GlSizei, GlUint,
};

/// 网格的**拓扑**：顶点位置与索引。它们只由网格尺寸决定，整段视频里不变。
#[derive(Clone, Copy, Debug, Default)]
pub struct MeshTopology<'a> {
    /// 网格宽（顶点）。
    pub width: usize,
    /// 网格高（顶点）。
    pub height: usize,
    /// 顶点位置，每个顶点四个 float，长度 width*height*4。
    pub positions: &'a [f32],
    /// triangle strip 索引。
    pub indices: &'a [u32],
}

impl MeshTopology<'_> {
    /// 校验尺寸、长度与索引范围。
    ///
    /// # Errors
    ///
    /// 尺寸或长度不符返回 [`ErrorCode::InvalidArgument`]；索引越界返回
    /// [`ErrorCode::OutOfBounds`]。
    pub fn validate(&self) -> Status {
        let invalid = |message: &str| {
            Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                message,
            ))
        };
        if self.width < 2 || self.height < 2 {
            return invalid("网格至少要 2×2 个顶点");
        }
        let vertices = self.width.checked_mul(self.height);
        if vertices.and_then(|count| count.checked_mul(4)) != Some(self.positions.len()) {
            return invalid("顶点位置的长度与网格尺寸不符");
        }
        if self.indices.is_empty() {
            return invalid("网格没有索引");
        }
        // 索引必须落在顶点范围内。越界索引在驱动里是未定义行为——有的驱动读到垃圾，有的
        // 直接掉设备，**都不会报错**。
        let vertices = vertices.unwrap_or(0);
        if self
            .indices
            .iter()
            .any(|&index| usize::try_from(index).map_or(true, |index| index >= vertices))
        {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::OutOfBounds,
                "网格索引超出顶点数量",
            ));
        }
        Ok(())
    }
}

/// model UV 是 column/(W-1)、row/(H-1)。两个整数分母先各自转 double 再相除，与旧实现
/// 逐字一致。
///
/// 这一条**不是**承重的：double 有 53 位有效，而 2×24+2 = 50 ≤ 53，因此对任意 float
/// 操作数，`float(double(a)/double(b))` 恒等于 `float(a)/float(b)`。保留 double 写法是
/// 因为迁移的规则是逐字搬运。
fn model_uv(width: usize, height: usize) -> Vec<f32> {
    let mut uv = vec![0.0_f32; width * height * 2];
    for (at, pair) in uv.chunks_exact_mut(2).enumerate() {
        let row = at / width;
        let column = at % width;
        pair[0] = (column as f64 / (width - 1) as f64) as f32;
        pair[1] = (row as f64 / (height - 1) as f64) as f32;
    }
    uv
}

/// 网格 VAO 与它的缓冲。见模块文档。
///
/// 只引用入口表；上下文的生存期覆盖本对象。析构时上下文必须仍然 current。
#[derive(Debug)]
pub struct GlesMeshSlot {
    api: Arc<GlApi>,
    vertex_array: GlUint,
    positions: GlUint,
    master_uv: GlUint,
    slave_uv: GlUint,
    model_uv: GlUint,
    indices: GlUint,
    grid_width: usize,
    grid_height: usize,
    with_model_uv: bool,
    index_count: GlSizei,
    generation: u64,
}

fn not_loaded() -> Error {
    Error::new(domain::PLATFORM, ErrorCode::NotReady, "GLES 入口表尚未加载")
}

impl GlesMeshSlot {
    /// 新建一个空槽。
    #[must_use]
    pub fn new(api: Arc<GlApi>) -> Self {
        Self {
            api,
            vertex_array: 0,
            positions: 0,
            master_uv: 0,
            slave_uv: 0,
            model_uv: 0,
            indices: 0,
            grid_width: 0,
            grid_height: 0,
            with_model_uv: false,
            index_count: 0,
            generation: 0,
        }
    }

    /// 已上传网格的索引数量。上传之前是 0。
    #[must_use]
    pub fn index_count(&self) -> GlSizei {
        self.index_count
    }

    /// VAO 重建过几次。
    #[must_use]
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// 释放全部对象。上下文必须仍然 current。
    pub fn clear(&mut self) {
        if self.api.loaded() {
            for buffer in [
                &mut self.positions,
                &mut self.master_uv,
                &mut self.slave_uv,
                &mut self.model_uv,
                &mut self.indices,
            ] {
                if *buffer != 0 {
                    self.api.delete_buffer(*buffer);
                }
                *buffer = 0;
            }
            if self.vertex_array != 0 {
                self.api.delete_vertex_array(self.vertex_array);
            }
        }
        self.vertex_array = 0;
        self.positions = 0;
        self.master_uv = 0;
        self.slave_uv = 0;
        self.model_uv = 0;
        self.indices = 0;
        self.grid_width = 0;
        self.grid_height = 0;
        self.index_count = 0;
        self.with_model_uv = false;
    }

    fn needs_rebuild(&self, width: usize, height: usize, with_model_uv: bool) -> bool {
        self.vertex_array == 0
            || self.grid_width != width
            || self.grid_height != height
            || self.with_model_uv != with_model_uv
    }

    /// 生成一个缓冲、写入内容并接到 attribute `location` 上。`data` 为 `None` 时只分配
    /// `bytes` 字节。
    fn attribute(
        &self,
        location: GlUint,
        data: Option<&[f32]>,
        bytes: usize,
        components: GlInt,
        usage: GlEnum,
    ) -> GlUint {
        let api = &self.api;
        let buffer = api.gen_buffer();
        api.bind_buffer(GL_ARRAY_BUFFER, buffer);
        match data {
            Some(data) => api.buffer_data(GL_ARRAY_BUFFER, data, usage),
            None => api.buffer_data_uninit(GL_ARRAY_BUFFER, bytes, usage),
        }
        api.enable_vertex_attrib_array(location);
        api.vertex_attrib_pointer(location, components, GL_FLOAT, GL_FALSE as GlBoolean, 0, 0);
        buffer
    }

    fn create_vertex_array(&mut self) -> Status {
        self.vertex_array = self.api.gen_vertex_array();
        if self.vertex_array == 0 {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::IoError,
                "无法创建网格 VAO",
            ));
        }
        self.api.bind_vertex_array(self.vertex_array);
        Ok(())
    }

    fn upload_indices(&mut self, indices: &[u32]) {
        self.indices = self.api.gen_buffer();
        self.api.bind_buffer(GL_ELEMENT_ARRAY_BUFFER, self.indices);
        self.api
            .buffer_data(GL_ELEMENT_ARRAY_BUFFER, indices, GL_STATIC_DRAW);
    }

    /// 上传网格并把 VAO 绑成当前。`with_model_uv` 为 true 时额外提供 attribute 3——柱面
    /// 路径要它，矩形路径不要。
    ///
    /// # Errors
    ///
    /// 入口表失效返回 [`ErrorCode::NotReady`]；网格非法或 GL 失败时返回对应错误。
    pub fn upload(&mut self, mesh: &WarpMeshView<'_>, with_model_uv: bool) -> Status {
        if !self.api.loaded() {
            return Err(not_loaded());
        }
        mesh.validate()?;

        let uv_bytes = size_of_val(mesh.master_uv);
        if self.needs_rebuild(mesh.width, mesh.height, with_model_uv) {
            self.clear();
            let model = if with_model_uv {
                model_uv(mesh.width, mesh.height)
            } else {
                Vec::new()
            };
            self.create_vertex_array()?;
            self.positions = self.attribute(
                0,
                Some(mesh.positions),
                size_of_val(mesh.positions),
                4,
                GL_STATIC_DRAW,
            );
            // 两眼 UV 每帧变化，分配为 DYNAMIC_DRAW；内容在下面统一写。
            self.master_uv = self.attribute(1, None, uv_bytes, 2, GL_DYNAMIC_DRAW);
            self.slave_uv = self.attribute(2, None, uv_bytes, 2, GL_DYNAMIC_DRAW);
            if with_model_uv {
                self.model_uv = self.attribute(
                    3,
                    Some(&model),
                    size_of_val(model.as_slice()),
                    2,
                    GL_STATIC_DRAW,
                );
            }
            self.upload_indices(mesh.indices);
            self.grid_width = mesh.width;
            self.grid_height = mesh.height;
            self.with_model_uv = with_model_uv;
            self.index_count = mesh.indices.len() as GlSizei;
            self.generation += 1;
        } else {
            self.api.bind_vertex_array(self.vertex_array);
        }

        let api = &self.api;
        api.bind_buffer(GL_ARRAY_BUFFER, self.master_uv);
        api.buffer_sub_data(GL_ARRAY_BUFFER, 0, mesh.master_uv);
        api.bind_buffer(GL_ARRAY_BUFFER, self.slave_uv);
        api.buffer_sub_data(GL_ARRAY_BUFFER, 0, mesh.slave_uv);
        check_gl_error(api, "更新网格顶点缓冲")
    }

    /// 拓扑仍由槽自己持有，两眼 UV **绑到调用方给的设备缓冲**。
    ///
    /// 当 UV 已经在 GLES 域的缓冲里时，走 [`GlesMeshSlot::upload`] 就是**设备 → 主机 →
    /// 设备**绕一圈。两个 UV 缓冲的句柄每次都重新绑到 attribute 1/2：调用方给的可能是
    /// 不同的分配，而 VAO 记的是"当时绑的那一个"。这两块缓冲由调用方拥有，槽不会删除
    /// 它们。
    ///
    /// # Errors
    ///
    /// 入口表失效返回 [`ErrorCode::NotReady`]；拓扑非法或缓冲为空返回
    /// [`ErrorCode::InvalidArgument`]；GL 失败返回对应错误。
    pub fn bind_device_uv(
        &mut self,
        topology: &MeshTopology<'_>,
        with_model_uv: bool,
        master_uv: GlUint,
        slave_uv: GlUint,
    ) -> Status {
        if !self.api.loaded() {
            return Err(not_loaded());
        }
        topology.validate()?;
        if master_uv == 0 || slave_uv == 0 {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "两眼 UV 的设备缓冲不能为空",
            ));
        }

        if self.needs_rebuild(topology.width, topology.height, with_model_uv) {
            self.clear();
            // model UV 的算法与 `upload()` 逐字相同——两条路必须给出同一份数据。
            let model = if with_model_uv {
                model_uv(topology.width, topology.height)
            } else {
                Vec::new()
            };
            self.create_vertex_array()?;
            self.positions = self.attribute(
                0,
                Some(topology.positions),
                size_of_val(topology.positions),
                4,
                GL_STATIC_DRAW,
            );
            if with_model_uv {
                self.model_uv = self.attribute(
                    3,
                    Some(&model),
                    size_of_val(model.as_slice()),
                    2,
                    GL_STATIC_DRAW,
                );
            }
            self.upload_indices(topology.indices);
            self.grid_width = topology.width;
            self.grid_height = topology.height;
            self.with_model_uv = with_model_uv;
            self.index_count = topology.indices.len() as GlSizei;
            self.generation += 1;
        } else {
            self.api.bind_vertex_array(self.vertex_array);
        }

        // **每次都重绑 attribute 1/2。** VAO 记的是"调用 glVertexAttribPointer 那一刻绑着
        // 的缓冲"，不重绑就会继续画上一帧的 UV，而且不会有任何地方报错。
        let api = &self.api;
        api.bind_buffer(GL_ARRAY_BUFFER, master_uv);
        api.enable_vertex_attrib_array(1);
        api.vertex_attrib_pointer(1, 2, GL_FLOAT, GL_FALSE as GlBoolean, 0, 0);
        api.bind_buffer(GL_ARRAY_BUFFER, slave_uv);
        api.enable_vertex_attrib_array(2);
        api.vertex_attrib_pointer(2, 2, GL_FLOAT, GL_FALSE as GlBoolean, 0, 0);
        check_gl_error(api, "绑定调用方的网格 UV 缓冲")
    }
}

impl Drop for GlesMeshSlot {
    fn drop(&mut self) {
        self.clear();
    }
}
