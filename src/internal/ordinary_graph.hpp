#pragma once
#include "nn_fixed16.hpp"
namespace panostitchkit::internal {
enum class Op {cast,add,sub,mul,relu,concat,conv,upsample_bilinear};
struct ConstantDescriptor {int id;std::size_t offset,count;std::uint16_t literal[2];};
struct NodeDescriptor {Op op;int id,a,b,c;std::size_t count;OrdinaryFixed16Geometry geometry;};
#include "ordinary_graph.inc"
}
