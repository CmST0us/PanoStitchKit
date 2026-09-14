; Source-level AIR translation of the 1.2.11 global rotation algorithm.
; Built with the system Metal toolchain; no DJI library is needed.
; Preserve operation order and helper call boundaries for binary16 parity.
source_filename = "psk_global_rotation_coordinates"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64-apple-macosx10.14.0"

%struct._texture_2d_t = type opaque
%"struct.metal::matrix.13" = type { [3 x <3 x float>] }
%struct._sampler_t = type opaque

@__air_sampler_state = internal addrspace(2) constant i64 -9188470239253755319, align 8

; Function Attrs: convergent nounwind readonly
define <4 x float> @psk_global_rotation_coordinates(<4 x float> %0, <3 x float> %1, <2 x float> %2, <2 x float> %3, <2 x float> %4, %struct._texture_2d_t addrspace(1)* %5, %"struct.metal::matrix.13" addrspace(2)* nocapture readnone dereferenceable(48) "air-buffer-no-alias" %6, <2 x float> addrspace(2)* nocapture readonly dereferenceable(8) "air-buffer-no-alias" %7, <2 x float> addrspace(2)* nocapture readnone dereferenceable(8) "air-buffer-no-alias" %8) local_unnamed_addr #0 {
  %10 = shufflevector <2 x float> %2, <2 x float> zeroinitializer, <4 x i32> <i32 0, i32 1, i32 2, i32 3>
  ret <4 x float> %10
}

attributes #0 = { convergent nounwind readonly "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="128" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" }
attributes #1 = { nounwind readnone }
attributes #2 = { argmemonly convergent nounwind readonly }
attributes #3 = { nounwind readnone "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="96" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" }
attributes #4 = { nobuiltin "no-builtins" }

!llvm.module.flags = !{!0, !1}
!llvm.ident = !{!2}
!air.version = !{!3}
!air.language_version = !{!4}
!air.compile_options = !{!5, !6, !7}
!air.fragment = !{!8}
!air.sampler_states = !{!21}

!0 = !{i32 2, !"SDK Version", [2 x i32] [i32 26, i32 4]}
!1 = !{i32 1, !"wchar_size", i32 4}
!2 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!3 = !{i32 2, i32 1, i32 0}
!4 = !{!"Metal", i32 2, i32 1, i32 0}
!5 = !{!"air.compile.denorms_disable"}
!6 = !{!"air.compile.fast_math_enable"}
!7 = !{!"air.compile.framebuffer_fetch_disable"}
!8 = !{<4 x float> (<4 x float>, <3 x float>, <2 x float>, <2 x float>, <2 x float>, %struct._texture_2d_t addrspace(1)*, %"struct.metal::matrix.13" addrspace(2)*, <2 x float> addrspace(2)*, <2 x float> addrspace(2)*)* @psk_global_rotation_coordinates, !9, !11}
!9 = !{!10}
!10 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4"}
!11 = !{!12, !13, !14, !15, !16, !17, !18, !19, !20}
!12 = !{i32 0, !"air.position", !"air.center", !"air.no_perspective", !"air.arg_type_name", !"float4", !"air.arg_name", !"clipSpacePosition"}
!13 = !{i32 1, !"air.fragment_input", !"generated(13modelPositionDv3_f)", !"air.center", !"air.perspective", !"air.arg_type_name", !"float3", !"air.arg_name", !"modelPosition"}
!14 = !{i32 2, !"air.fragment_input", !"generated(15texCoordinate00Dv2_f)", !"air.center", !"air.perspective", !"air.arg_type_name", !"float2", !"air.arg_name", !"texCoordinate00"}
!15 = !{i32 3, !"air.fragment_input", !"generated(15texCoordinate01Dv2_f)", !"air.center", !"air.perspective", !"air.arg_type_name", !"float2", !"air.arg_name", !"texCoordinate01"}
!16 = !{i32 4, !"air.fragment_input", !"generated(15texCoordinate02Dv2_f)", !"air.center", !"air.perspective", !"air.arg_type_name", !"float2", !"air.arg_name", !"texCoordinate02"}
!17 = !{i32 5, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<half, sample>", !"air.arg_name", !"colorTexture"}
!18 = !{i32 6, !"air.buffer", !"air.buffer_size", i32 48, !"air.location_index", i32 0, i32 1, !"air.read", !"air.arg_type_size", i32 48, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"float3x3", !"air.arg_name", !"rotate_matrix"}
!19 = !{i32 7, !"air.buffer", !"air.buffer_size", i32 8, !"air.location_index", i32 1, i32 1, !"air.read", !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"float2", !"air.arg_name", !"outputSize"}
!20 = !{i32 8, !"air.buffer", !"air.buffer_size", i32 8, !"air.location_index", i32 2, i32 1, !"air.read", !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"float2", !"air.arg_name", !"inputSize"}
!21 = !{!"air.sampler_state", i64 addrspace(2)* @__air_sampler_state}
!22 = !{!23}
!23 = distinct !{!23, !24, !"air-alias-scope-arg(7)"}
!24 = distinct !{!24, !"air-alias-scopes(psk_global_rotation_fragment)"}
!25 = !{!26, !27}
!26 = distinct !{!26, !24, !"air-alias-scope-textures"}
!27 = distinct !{!27, !24, !"air-alias-scope-arg(6)"}
