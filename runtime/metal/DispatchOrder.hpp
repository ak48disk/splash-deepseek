#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace splash::metal {

// The order in which a concurrent encoder takes a run of dispatches: by level,
// with a barrier between two levels, and within a level as the run has them. A
// dispatch's level is one past the highest of the earlier dispatches that write
// bytes it touches or touch bytes it writes, so it reads what the run's own
// order gives it, and dispatches that share nothing written run side by side.
class DispatchOrder final {
public:
  struct Entry {
    size_t index = 0;
    uint32_t level = 0;
  };

  // The place of a piece of memory in the current run. Whoever names the memory
  // keeps one for it; begin() makes every earlier place void, so none is ever
  // cleared, and the rooms of past runs are used again.
  struct Memory {
    uint64_t run = 0;
    size_t use = 0;
  };

  void begin() {
    ++run_;
    used_ = 0;
    touched_.clear();
    entries_.clear();
  }

  // The next dispatch touches bytes [begin, end) of `memory`.
  void touch(Memory &memory, uint64_t begin, uint64_t end, bool writes) {
    if (memory.run != run_) {
      memory = {run_, used_++};
      if (memory.use == uses_.size()) uses_.emplace_back();
      uses_[memory.use].reads.clear();
      uses_[memory.use].writes.clear();
    }
    touched_.push_back({memory.use, {begin, end, 0}, writes});
  }

  // Ends the dispatch `index`, which touches what was named since the last.
  void add(size_t index) {
    uint32_t level = 0;
    for (const Touch &touch : touched_) {
      const Use &use = uses_[touch.use];
      level = std::max(level, past(use.writes, touch.bytes));
      if (touch.writes) level = std::max(level, past(use.reads, touch.bytes));
    }
    for (Touch &touch : touched_) {
      touch.bytes.level = level;
      Use &use = uses_[touch.use];
      // Whatever meets bytes this covers meets this too, and is past it: what
      // is kept of a buffer every dispatch adds to is one entry, not 20,000.
      if (touch.writes) {
        const auto covered = [&](const Bytes &before) {
          return before.level < level && before.begin >= touch.bytes.begin && before.end <= touch.bytes.end;
        };
        std::erase_if(use.writes, covered);
        std::erase_if(use.reads, covered);
      }
      (touch.writes ? use.writes : use.reads).push_back(touch.bytes);
    }
    touched_.clear();
    entries_.push_back({index, level});
  }

  // The run's dispatches as the encoder takes them, until the next begin().
  [[nodiscard]] std::span<const Entry> ordered() {
    std::ranges::stable_sort(entries_, {}, &Entry::level);
    return entries_;
  }

private:
  struct Bytes {
    uint64_t begin = 0;
    uint64_t end = 0;
    uint32_t level = 0;
  };
  struct Use {
    std::vector<Bytes> reads, writes;
  };
  struct Touch {
    size_t use = 0;
    Bytes bytes;
    bool writes = false;
  };

  // The level past those of `earlier` that share a byte with `bytes`.
  static uint32_t past(const std::vector<Bytes> &earlier, const Bytes &bytes) {
    uint32_t level = 0;
    for (const Bytes &before : earlier)
      if (before.begin < bytes.end && bytes.begin < before.end) level = std::max(level, before.level + 1);
    return level;
  }

  uint64_t run_ = 0;
  size_t used_ = 0;
  std::vector<Use> uses_;
  std::vector<Touch> touched_;
  std::vector<Entry> entries_;
};

} // namespace splash::metal
