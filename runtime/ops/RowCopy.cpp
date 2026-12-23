#include "ops/RowCopy.hpp"

#include "metal/abi/RowCopy.h"
#include "ops/BufferExtent.hpp"

#include <stdexcept>
#include <utility>

namespace splash::ops {
namespace {

constexpr uint32_t kThreads = metal::CommandGraph::kDefaultThreads;

// The bytes from a buffer's start to the end of `rows` rows of `width`
// values of `region`, which the copy reads or writes.
uint64_t regionBytes(RowRegion region, uint32_t rows, uint32_t width) {
  return rowBytes(uint64_t{region.row} + rows, region.stride, uint64_t{region.column} + width, 2);
}

} // namespace

void RowCopy::add(metal::CommandGraph &graph, metal::MetalBuffer source,
                  RowRegion from, metal::MetalBuffer destination, RowRegion to,
                  uint32_t rows, uint32_t width) {
  if (!rows || !width || from.column + uint64_t{width} > from.stride ||
      to.column + uint64_t{width} > to.stride)
    throw std::invalid_argument("invalid row copy");
  requireBytes(source, regionBytes(from, rows, width), "row copy source");
  requireBytes(destination, regionBytes(to, rows, width), "row copy destination");
  const RowCopyParams params{rows,        width,     from.row,
                             from.stride, from.column, to.row,
                             to.stride,   to.column};
  // One thread per value.
  graph.add("copy_rows_bf16", {std::move(source), std::move(destination)},
            params, {(uint64_t{rows} * width + kThreads - 1) / kThreads, 1, 1},
            {kThreads, 1, 1});
}

void RowCopy::addGroups(metal::CommandGraph &graph, metal::MetalBuffer source, metal::MetalBuffer destination,
                        uint32_t rows, uint32_t groups, uint32_t width, uint32_t stride, bool join) {
  if (!rows || !groups || !width || width % 4 || stride < rows) throw std::invalid_argument("invalid row groups copy");
  const uint64_t values = uint64_t{rows} * groups * width;
  const uint64_t stacked = uint64_t{stride} * groups * width;
  requireBytes(source, (join ? stacked : values) * 2, "row groups source");
  requireBytes(destination, (join ? values : stacked) * 2, "row groups destination");
  graph.add("copy_row_groups_bf16", {std::move(source), std::move(destination)},
            RowGroupsParams{rows, groups, width, stride, join ? 1u : 0u}, {(values / 4 + kThreads - 1) / kThreads, 1, 1},
            {kThreads, 1, 1});
}

} // namespace splash::ops
