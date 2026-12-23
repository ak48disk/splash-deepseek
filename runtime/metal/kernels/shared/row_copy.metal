#include "metal/abi/KernelABI.h"

// One thread per copied value (ops::RowCopy).
kernel void copy_rows_bf16(device const bfloat *source [[buffer(0)]],
                           device bfloat *destination [[buffer(1)]],
                           constant RowCopyParams &p [[buffer(2)]],
                           uint index [[thread_position_in_grid]]) {
  if (index >= p.rows * p.width)
    return;
  const uint row = index / p.width, column = index % p.width;
  destination[ulong(p.destination_row + row) * p.destination_stride +
              p.destination_column + column] =
      source[ulong(p.source_row + row) * p.source_stride + p.source_column +
             column];
}

// Four values a thread (ops::RowCopy::addGroups).
kernel void copy_row_groups_bf16(device const bfloat4 *source [[buffer(0)]],
                                 device bfloat4 *destination [[buffer(1)]],
                                 constant RowGroupsParams &p [[buffer(2)]],
                                 uint index [[thread_position_in_grid]]) {
  const uint width = p.width / 4;
  if (index >= p.rows * p.groups * width)
    return;
  const uint column = index % width, group = index / width % p.groups, row = index / width / p.groups;
  const uint side = (row * p.groups + group) * width + column, stacked = (group * p.stride + row) * width + column;
  destination[p.join ? side : stacked] = source[p.join ? stacked : side];
}
