// SPDX-License-Identifier: LicenseRef-Proprietary

//! 把意图变成合法计划并执行。
//!
//! 拥有配对、调度、状态提交、取消与预算；不含机型参数和算法数学。

pub mod channel;
pub mod decode_scheduler;
pub mod execution_plan;
pub mod frame_joiner;
pub mod frame_set;
pub mod plan_compiler;
pub mod session;
pub mod stage_executor;

pub use channel::BoundedChannel;
pub use decode_scheduler::DecodeScheduler;
pub use execution_plan::{ExecutionPlan, PlannedStage, PlannedTransfer};
pub use frame_joiner::{FrameJoiner, JoinPolicy};
pub use frame_set::{CameraObservation, FrameSet};
pub use plan_compiler::{ExecutionPolicy, PlanCompiler, PlanFailure, StageGraph, StageRequirement};
pub use session::{SessionCoordinator, SessionState, StageStateCandidate};
pub use stage_executor::{
    Attachment, PreparedCompute, PreparedExecution, StageBinding, StageDirective, StageExecutor,
    StageInputs, StageOutputs, StageTiming, TransferredImage,
};
