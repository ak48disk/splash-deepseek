// The order a concurrent encoder takes a run's dispatches in
// (metal::DispatchOrder): each dispatch's level is one past the highest of the
// earlier dispatches it shares a written byte with, zero where there is none,
// against a brute force over random runs; dispatches of one level keep the
// run's order; and a run knows nothing of the memory of the runs before it.
#include "TestChecks.hpp"
#include "metal/DispatchOrder.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <random>
#include <span>
#include <string>
#include <vector>

namespace {

using splash::metal::DispatchOrder;
using splash::test::require;

struct Access {
  size_t memory = 0;
  uint64_t begin = 0, end = 0;
  bool writes = false;
};
using Dispatch = std::vector<Access>;

bool conflict(const Dispatch &earlier, const Dispatch &later) {
  for (const Access &a : earlier)
    for (const Access &b : later)
      if (a.memory == b.memory && (a.writes || b.writes) && a.begin < b.end && b.begin < a.end) return true;
  return false;
}

std::vector<DispatchOrder::Entry> order(DispatchOrder &made, std::span<DispatchOrder::Memory> memory,
                                        const std::vector<Dispatch> &run) {
  made.begin();
  for (size_t index = 0; index < run.size(); ++index) {
    for (const Access &access : run[index]) made.touch(memory[access.memory], access.begin, access.end, access.writes);
    made.add(index);
  }
  const std::span<const DispatchOrder::Entry> entries = made.ordered();
  return {entries.begin(), entries.end()};
}

void randomRunsMatchABruteForce() {
  constexpr size_t kRuns = 3000, kMemory = 4;
  std::mt19937 random(20261223);
  const auto below = [&](uint64_t bound) { return std::uniform_int_distribution<uint64_t>(0, bound - 1)(random); };
  // One order and one place per memory for every run, as the backend keeps them.
  DispatchOrder made;
  std::array<DispatchOrder::Memory, kMemory> memory;
  size_t beside = 0;
  for (size_t number = 0; number < kRuns; ++number) {
    const uint64_t bytes = 1 + below(24);
    std::vector<Dispatch> run(1 + below(24));
    for (Dispatch &dispatch : run)
      for (size_t access = below(4); access > 0; --access) {
        const uint64_t begin = below(bytes);
        dispatch.push_back({below(kMemory), begin, begin + 1 + below(bytes - begin), below(3) == 0});
      }
    std::vector<uint32_t> levels(run.size(), 0);
    for (size_t later = 0; later < run.size(); ++later)
      for (size_t earlier = 0; earlier < later; ++earlier)
        if (conflict(run[earlier], run[later])) levels[later] = std::max(levels[later], levels[earlier] + 1);
    std::vector<DispatchOrder::Entry> expected;
    for (size_t index = 0; index < run.size(); ++index) expected.push_back({index, levels[index]});
    std::ranges::stable_sort(expected, {}, &DispatchOrder::Entry::level);
    const std::vector<DispatchOrder::Entry> entries = order(made, memory, run);
    require(std::ranges::equal(entries, expected,
                               [](const auto &a, const auto &b) { return a.index == b.index && a.level == b.level; }),
            "run " + std::to_string(number) + " is not in the brute force's order");
    beside += run.size() - 1 - *std::ranges::max_element(levels);
  }
  require(beside > kRuns, "the runs held too few dispatches that may run side by side to test them");
}

// What a run touched binds no later run, whose encoder follows it.
void runsStartAnew() {
  DispatchOrder made;
  std::array<DispatchOrder::Memory, 1> memory;
  const std::vector<Dispatch> run{{{0, 0, 8, true}}};
  for (int repeat = 0; repeat < 3; ++repeat)
    require(order(made, memory, run).front().level == 0, "a run waits for a dispatch of the run before it");
}

} // namespace

int main() {
  try {
    randomRunsMatchABruteForce();
    runsStartAnew();
  } catch (const std::exception &error) {
    std::cerr << "dispatch_order_test: FAIL: " << error.what() << '\n';
    return 1;
  }
  std::cout << "dispatch_order_test: PASS\n";
}
