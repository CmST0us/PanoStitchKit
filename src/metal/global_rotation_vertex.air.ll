; Source-level AIR translation of the 1.2.11 global rotation algorithm.
; Built with the system Metal toolchain; no DJI library is needed.
; Preserve operation order and helper call boundaries for binary16 parity.
source_filename = "psk_global_rotation_vertex"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64-apple-macosx10.14.0"

; Function Attrs: norecurse nounwind readnone
define <{ <4 x float>, <3 x float>, <2 x float>, <2 x float>, <2 x float> }> @psk_global_rotation_vertex(i32 %0, <4 x float> addrspace(2)* nocapture readonly "air-buffer-no-alias" %1, <2 x float> addrspace(2)* nocapture readonly "air-buffer-no-alias" %2) local_unnamed_addr #0 {
  %4 = zext i32 %0 to i64
  %5 = getelementptr inbounds <4 x float>, <4 x float> addrspace(2)* %1, i64 %4
  %6 = load <4 x float>, <4 x float> addrspace(2)* %5, align 16, !alias.scope !19, !noalias !22
  %7 = getelementptr inbounds <2 x float>, <2 x float> addrspace(2)* %2, i64 %4
  %8 = load <2 x float>, <2 x float> addrspace(2)* %7, align 8, !tbaa !24, !alias.scope !22, !noalias !19
  %9 = shufflevector <4 x float> %6, <4 x float> undef, <3 x i32> <i32 0, i32 1, i32 2>
  %10 = insertvalue <{ <4 x float>, <3 x float>, <2 x float>, <2 x float>, <2 x float> }> undef, <4 x float> %6, 0
  %11 = insertvalue <{ <4 x float>, <3 x float>, <2 x float>, <2 x float>, <2 x float> }> %10, <3 x float> %9, 1
  %12 = insertvalue <{ <4 x float>, <3 x float>, <2 x float>, <2 x float>, <2 x float> }> %11, <2 x float> %8, 2
  ret <{ <4 x float>, <3 x float>, <2 x float>, <2 x float>, <2 x float> }> %12
}

attributes #0 = { norecurse nounwind readnone "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" }

!llvm.module.flags = !{!0, !1}
!llvm.ident = !{!2}
!air.version = !{!3}
!air.language_version = !{!4}
!air.compile_options = !{!5, !6, !7}
!air.vertex = !{!8}

!0 = !{i32 2, !"SDK Version", [2 x i32] [i32 26, i32 4]}
!1 = !{i32 1, !"wchar_size", i32 4}
!2 = !{!"Apple metal version 32023.883 (metalfe-32023.883)"}
!3 = !{i32 2, i32 1, i32 0}
!4 = !{!"Metal", i32 2, i32 1, i32 0}
!5 = !{!"air.compile.denorms_disable"}
!6 = !{!"air.compile.fast_math_enable"}
!7 = !{!"air.compile.framebuffer_fetch_disable"}
!8 = !{<{ <4 x float>, <3 x float>, <2 x float>, <2 x float>, <2 x float> }> (i32, <4 x float> addrspace(2)*, <2 x float> addrspace(2)*)* @psk_global_rotation_vertex, !9, !15}
!9 = !{!10, !11, !12, !13, !14}
!10 = !{!"air.position", !"air.arg_type_name", !"float4", !"air.arg_name", !"clipSpacePosition"}
!11 = !{!"air.vertex_output", !"generated(13modelPositionDv3_f)", !"air.arg_type_name", !"float3", !"air.arg_name", !"modelPosition"}
!12 = !{!"air.vertex_output", !"generated(15texCoordinate00Dv2_f)", !"air.arg_type_name", !"float2", !"air.arg_name", !"texCoordinate00"}
!13 = !{!"air.vertex_output", !"generated(15texCoordinate01Dv2_f)", !"air.arg_type_name", !"float2", !"air.arg_name", !"texCoordinate01"}
!14 = !{!"air.vertex_output", !"generated(15texCoordinate02Dv2_f)", !"air.arg_type_name", !"float2", !"air.arg_name", !"texCoordinate02"}
!15 = !{!16, !17, !18}
!16 = !{i32 0, !"air.vertex_id", !"air.arg_type_name", !"uint", !"air.arg_name", !"vertexID"}
!17 = !{i32 1, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"float4", !"air.arg_name", !"vertexArray"}
!18 = !{i32 2, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"float2", !"air.arg_name", !"texCoordArray00"}
!19 = !{!20}
!20 = distinct !{!20, !21, !"air-alias-scope-arg(1)"}
!21 = distinct !{!21, !"air-alias-scopes(psk_global_rotation_vertex)"}
!22 = !{!23}
!23 = distinct !{!23, !21, !"air-alias-scope-arg(2)"}
!24 = !{!25, !25, i64 0}
!25 = !{!"omnipotent char", !26, i64 0}
!26 = !{!"Simple C++ TBAA"}
