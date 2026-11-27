; Source-level AIR translation of the Studio global rotation algorithm.
; Built with the system Metal toolchain; no DJI library is needed.
; Preserve operation order and helper call boundaries for binary16 parity.
source_filename = "psk_global_rotation_fragment"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64-apple-macosx10.14.0"

%struct._texture_2d_t = type opaque
%"struct.metal::matrix.13" = type { [3 x <3 x float>] }
%struct._sampler_t = type opaque

@__air_sampler_state = internal addrspace(2) constant i64 -9188470239253755319, align 8

; Function Attrs: convergent nounwind readonly
define <4 x float> @psk_global_rotation_fragment(<4 x float> %0, <3 x float> %1, <2 x float> %2, <2 x float> %3, <2 x float> %4, %struct._texture_2d_t addrspace(1)* %5, %"struct.metal::matrix.13" addrspace(2)* nocapture readnone dereferenceable(48) "air-buffer-no-alias" %6, <2 x float> addrspace(2)* nocapture readonly dereferenceable(8) "air-buffer-no-alias" %7, <2 x float> addrspace(2)* nocapture readnone dereferenceable(8) "air-buffer-no-alias" %8) local_unnamed_addr #0 {
  %10 = load <2 x float>, <2 x float> addrspace(2)* %7, align 8, !alias.scope !22, !noalias !25
  %11 = extractelement <2 x float> %10, i64 0
  %12 = fcmp fast ugt float %11, 0.000000e+00
  br i1 %12, label %13, label %16

13:                                               ; preds = %9
  %14 = extractelement <2 x float> %10, i64 1
  %15 = fcmp fast ugt float %14, 0.000000e+00
  br i1 %15, label %20, label %16

16:                                               ; preds = %13, %9
  %17 = tail call fast fastcc <2 x float> @psk_sphere_rotate(<2 x float> %2, %"struct.metal::matrix.13" addrspace(2)* dereferenceable(48) %6) #4
  %18 = tail call fast <4 x half> @air.sample_texture_2d.v4f16(%struct._texture_2d_t addrspace(1)* nocapture readonly %5, %struct._sampler_t addrspace(2)* nocapture readonly bitcast (i64 addrspace(2)* @__air_sampler_state to %struct._sampler_t addrspace(2)*), <2 x float> %17, i1 true, <2 x i32> zeroinitializer, i1 false, float 0.000000e+00, i32 0) #2
  %19 = tail call fast <4 x float> @air.convert.f.v4f32.f.v4f16(<4 x half> %18) #1
  br label %32

20:                                               ; preds = %13
  %21 = fmul fast float %11, 5.000000e-01
  %22 = fsub fast float %21, %14
  %23 = fmul fast float %22, 5.000000e-01
  %24 = extractelement <2 x float> %2, i64 1
  %25 = fmul fast float %14, %24
  %26 = fadd fast float %23, %25
  %27 = fdiv fast float %26, %21
  %28 = insertelement <2 x float> %2, float %27, i64 1
  %29 = tail call fast fastcc <2 x float> @psk_sphere_rotate(<2 x float> %28, %"struct.metal::matrix.13" addrspace(2)* dereferenceable(48) %6) #4
  %30 = tail call fast <4 x half> @air.sample_texture_2d.v4f16(%struct._texture_2d_t addrspace(1)* nocapture readonly %5, %struct._sampler_t addrspace(2)* nocapture readonly bitcast (i64 addrspace(2)* @__air_sampler_state to %struct._sampler_t addrspace(2)*), <2 x float> %29, i1 true, <2 x i32> zeroinitializer, i1 false, float 0.000000e+00, i32 0) #2
  %31 = tail call fast <4 x float> @air.convert.f.v4f32.f.v4f16(<4 x half> %30) #1
  br label %32

32:                                               ; preds = %20, %16
  %33 = phi <4 x float> [ %19, %16 ], [ %31, %20 ]
  ret <4 x float> %33
}

; Function Attrs: nounwind readnone
declare <4 x float> @air.convert.f.v4f32.f.v4f16(<4 x half>) local_unnamed_addr #1

; Function Attrs: argmemonly convergent nounwind readonly
declare <4 x half> @air.sample_texture_2d.v4f16(%struct._texture_2d_t addrspace(1)* nocapture readonly, %struct._sampler_t addrspace(2)* nocapture readonly, <2 x float>, i1, <2 x i32>, i1, float, i32) local_unnamed_addr #2

; Function Attrs: nounwind readnone
define internal fastcc <2 x float> @psk_sphere_rotate(<2 x float> %0, %"struct.metal::matrix.13" addrspace(2)* nocapture readonly dereferenceable(48) %1) unnamed_addr #3 {
  %3 = extractelement <2 x float> %0, i64 1
  %4 = fmul fast float %3, 0x400921FB40000000
  %5 = tail call fast float @air.fast_sin.f32(float %4) #1
  %6 = extractelement <2 x float> %0, i64 0
  %7 = fmul fast float %6, 0x401921FB40000000
  %8 = fsub fast float 0x401921FB40000000, %7
  %9 = tail call fast float @air.fast_cos.f32(float %8) #1
  %10 = fmul fast float %9, %5
  %11 = tail call fast float @air.fast_sin.f32(float %8) #1
  %12 = fmul fast float %11, %5
  %13 = tail call fast float @air.fast_cos.f32(float %4) #1
  %14 = bitcast %"struct.metal::matrix.13" addrspace(2)* %1 to <4 x float> addrspace(2)*
  %15 = load <4 x float>, <4 x float> addrspace(2)* %14, align 16
  %16 = shufflevector <4 x float> %15, <4 x float> undef, <3 x i32> <i32 0, i32 1, i32 2>
  %17 = insertelement <3 x float> undef, float %10, i64 0
  %18 = shufflevector <3 x float> %17, <3 x float> undef, <3 x i32> zeroinitializer
  %19 = fmul fast <3 x float> %16, %18
  %20 = getelementptr inbounds %"struct.metal::matrix.13", %"struct.metal::matrix.13" addrspace(2)* %1, i64 0, i32 0, i64 1
  %21 = bitcast <3 x float> addrspace(2)* %20 to <4 x float> addrspace(2)*
  %22 = load <4 x float>, <4 x float> addrspace(2)* %21, align 16
  %23 = shufflevector <4 x float> %22, <4 x float> undef, <3 x i32> <i32 0, i32 1, i32 2>
  %24 = insertelement <3 x float> undef, float %12, i64 0
  %25 = shufflevector <3 x float> %24, <3 x float> undef, <3 x i32> zeroinitializer
  %26 = fmul fast <3 x float> %23, %25
  %27 = fadd fast <3 x float> %26, %19
  %28 = getelementptr inbounds %"struct.metal::matrix.13", %"struct.metal::matrix.13" addrspace(2)* %1, i64 0, i32 0, i64 2
  %29 = bitcast <3 x float> addrspace(2)* %28 to <4 x float> addrspace(2)*
  %30 = load <4 x float>, <4 x float> addrspace(2)* %29, align 16
  %31 = shufflevector <4 x float> %30, <4 x float> undef, <3 x i32> <i32 0, i32 1, i32 2>
  %32 = insertelement <3 x float> undef, float %13, i64 0
  %33 = shufflevector <3 x float> %32, <3 x float> undef, <3 x i32> zeroinitializer
  %34 = fmul fast <3 x float> %31, %33
  %35 = fadd fast <3 x float> %27, %34
  %36 = tail call fast float @air.dot.v3f32(<3 x float> %35, <3 x float> %35) #1
  %37 = tail call fast float @air.fast_rsqrt.f32(float %36) #1
  %38 = insertelement <3 x float> undef, float %37, i64 0
  %39 = shufflevector <3 x float> %38, <3 x float> undef, <3 x i32> zeroinitializer
  %40 = fmul fast <3 x float> %39, %35
  %41 = extractelement <3 x float> %40, i64 1
  %42 = extractelement <3 x float> %40, i64 0
  %43 = tail call fast float @air.fast_atan2.f32(float %41, float %42) #1
  %44 = fadd fast float %43, 0x400921FB40000000
  %45 = fcmp fast olt float %44, 0.000000e+00
  br i1 %45, label %46, label %48

46:                                               ; preds = %2
  %47 = fadd fast float %43, 0x4022D97C80000000
  br label %52

48:                                               ; preds = %2
  %49 = fcmp fast ogt float %44, 0x401921FB40000000
  br i1 %49, label %50, label %52

50:                                               ; preds = %48
  %51 = fadd fast float %43, 0xC00921FB40000000
  br label %52

52:                                               ; preds = %50, %48, %46
  %53 = phi float [ %47, %46 ], [ %51, %50 ], [ %44, %48 ]
  %54 = extractelement <3 x float> %40, i64 2
  %55 = tail call fast float @air.fast_acos.f32(float %54) #1
  %56 = fmul fast float %55, 0x3FD45F3080000000
  %57 = fmul fast float %53, 0x3FC45F3080000000
  %58 = insertelement <2 x float> undef, float %57, i64 0
  %59 = insertelement <2 x float> %58, float %56, i64 1
  ret <2 x float> %59
}

; Function Attrs: nounwind readnone
declare float @air.fast_acos.f32(float) local_unnamed_addr #1

; Function Attrs: nounwind readnone
declare float @air.fast_atan2.f32(float, float) local_unnamed_addr #1

; Function Attrs: nounwind readnone
declare float @air.fast_rsqrt.f32(float) local_unnamed_addr #1

; Function Attrs: nounwind readnone
declare float @air.dot.v3f32(<3 x float>, <3 x float>) local_unnamed_addr #1

; Function Attrs: nounwind readnone
declare float @air.fast_cos.f32(float) local_unnamed_addr #1

; Function Attrs: nounwind readnone
declare float @air.fast_sin.f32(float) local_unnamed_addr #1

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
!8 = !{<4 x float> (<4 x float>, <3 x float>, <2 x float>, <2 x float>, <2 x float>, %struct._texture_2d_t addrspace(1)*, %"struct.metal::matrix.13" addrspace(2)*, <2 x float> addrspace(2)*, <2 x float> addrspace(2)*)* @psk_global_rotation_fragment, !9, !11}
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
