#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

constexpr std::size_t MR = 4, NR = 5, KB = 512;
using Words = std::vector<std::uint64_t>;

// A is M x K; B is stored transposed (N contiguous rows of K).
// Both contain only 0 or 1. Pack zero-padded tiles and K tails.
Words pack(const std::vector<std::uint8_t>& src, std::size_t rows,
           std::size_t k, std::size_t tile);
void gemm(const Words& a, const Words& b, std::uint32_t* c,
          std::size_t m, std::size_t n, std::size_t k);
