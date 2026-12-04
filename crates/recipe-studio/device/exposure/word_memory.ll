; SPDX-License-Identifier: LicenseRef-Proprietary
; Bounds and alignment are checked before widening a transfer.
; Copy aligned 64-byte spans, then words, then the remaining individual bytes.
define private void @exposure_word_copy(ptr noalias %dst, ptr noalias %src, i64 %n, i1 %unused) noinline nounwind {
entry:
  %da=ptrtoint ptr %dst to i64
  %sa=ptrtoint ptr %src to i64
  %both=or i64 %sa,%da
  %a16=and i64 %both,15
  %aligned=icmp eq i64 %a16,0
  %vector_end=and i64 %n,-64
  %has=icmp ne i64 %vector_end,0
  %wide=and i1 %aligned,%has
  br i1 %wide,label %vectors,label %check_word_alignment
vectors:
  %offset=phi i64 [0,%entry],[%next_vector,%vectors]
  %i0=add i64 %offset,0
  %d0=getelementptr i8,ptr %dst,i64 %i0
  %s0=getelementptr i8,ptr %src,i64 %i0
  %x0=load <4 x i32>,ptr %s0,align 16
  %i1=add i64 %offset,16
  %d1=getelementptr i8,ptr %dst,i64 %i1
  %s1=getelementptr i8,ptr %src,i64 %i1
  %x1=load <4 x i32>,ptr %s1,align 16
  %i2=add i64 %offset,32
  %d2=getelementptr i8,ptr %dst,i64 %i2
  %s2=getelementptr i8,ptr %src,i64 %i2
  %x2=load <4 x i32>,ptr %s2,align 16
  %i3=add i64 %offset,48
  %d3=getelementptr i8,ptr %dst,i64 %i3
  %s3=getelementptr i8,ptr %src,i64 %i3
  %x3=load <4 x i32>,ptr %s3,align 16
  store <4 x i32> %x0,ptr %d0,align 16
  store <4 x i32> %x1,ptr %d1,align 16
  store <4 x i32> %x2,ptr %d2,align 16
  store <4 x i32> %x3,ptr %d3,align 16
  %next_vector=add i64 %offset,64
  %vend=icmp eq i64 %next_vector,%vector_end
  br i1 %vend,label %check_word_alignment,label %vectors
check_word_alignment:
  %from=phi i64 [0,%entry],[%vector_end,%vectors]
  %a4=and i64 %both,3
  %ok4=icmp eq i64 %a4,0
  %word_end=and i64 %n,-4
  %more4=icmp ult i64 %from,%word_end
  %words=and i1 %ok4,%more4
  br i1 %words,label %word,label %check_tail
word:
  %wi=phi i64 [%from,%check_word_alignment],[%next_word,%word]
  %wd=getelementptr i8,ptr %dst,i64 %wi
  %ws=getelementptr i8,ptr %src,i64 %wi
  %q=load i32,ptr %ws,align 4
  store i32 %q,ptr %wd,align 4
  %next_word=add i64 %wi,4
  %last_word=icmp eq i64 %next_word,%word_end
  br i1 %last_word,label %check_tail,label %word
check_tail:
  %start=phi i64 [%from,%check_word_alignment],[%word_end,%word]
  %more=icmp ult i64 %start,%n
  br i1 %more,label %byte,label %done
byte:
  %bi=phi i64 [%start,%check_tail],[%next,%byte]
  %bd=getelementptr i8,ptr %dst,i64 %bi
  %bs=getelementptr i8,ptr %src,i64 %bi
  %b=load i8,ptr %bs,align 1
  store i8 %b,ptr %bd,align 1
  %next=add i64 %bi,1
  %finish=icmp eq i64 %next,%n
  br i1 %finish,label %done,label %byte
done:
  ret void
}
define private void @exposure_word_set(ptr noalias %dst, i8 %val, i64 %n, i1 %unused) noinline nounwind {
entry:
  %da=ptrtoint ptr %dst to i64
  %v32=zext i8 %val to i32
  %v=mul i32 %v32,16843009
  %v4=insertelement <4 x i32> poison, i32 %v, i64 0
  %vec=shufflevector <4 x i32> %v4,<4 x i32> poison,<4 x i32> zeroinitializer
  %a16=and i64 %da,15
  %aligned=icmp eq i64 %a16,0
  %vector_end=and i64 %n,-64
  %has=icmp ne i64 %vector_end,0
  %wide=and i1 %aligned,%has
  br i1 %wide,label %vectors,label %check_word_alignment
vectors:
  %offset=phi i64 [0,%entry],[%next_vector,%vectors]
  %i0=add i64 %offset,0
  %d0=getelementptr i8,ptr %dst,i64 %i0
  %i1=add i64 %offset,16
  %d1=getelementptr i8,ptr %dst,i64 %i1
  %i2=add i64 %offset,32
  %d2=getelementptr i8,ptr %dst,i64 %i2
  %i3=add i64 %offset,48
  %d3=getelementptr i8,ptr %dst,i64 %i3
  store <4 x i32> %vec,ptr %d0,align 16
  store <4 x i32> %vec,ptr %d1,align 16
  store <4 x i32> %vec,ptr %d2,align 16
  store <4 x i32> %vec,ptr %d3,align 16
  %next_vector=add i64 %offset,64
  %vend=icmp eq i64 %next_vector,%vector_end
  br i1 %vend,label %check_word_alignment,label %vectors
check_word_alignment:
  %from=phi i64 [0,%entry],[%vector_end,%vectors]
  %a4=and i64 %da,3
  %ok4=icmp eq i64 %a4,0
  %word_end=and i64 %n,-4
  %more4=icmp ult i64 %from,%word_end
  %words=and i1 %ok4,%more4
  br i1 %words,label %word,label %check_tail
word:
  %wi=phi i64 [%from,%check_word_alignment],[%next_word,%word]
  %wd=getelementptr i8,ptr %dst,i64 %wi
  store i32 %v,ptr %wd,align 4
  %next_word=add i64 %wi,4
  %last_word=icmp eq i64 %next_word,%word_end
  br i1 %last_word,label %check_tail,label %word
check_tail:
  %start=phi i64 [%from,%check_word_alignment],[%word_end,%word]
  %more=icmp ult i64 %start,%n
  br i1 %more,label %byte,label %done
byte:
  %bi=phi i64 [%start,%check_tail],[%next,%byte]
  %bd=getelementptr i8,ptr %dst,i64 %bi
  store i8 %val,ptr %bd,align 1
  %next=add i64 %bi,1
  %finish=icmp eq i64 %next,%n
  br i1 %finish,label %done,label %byte
done:
  ret void
}
