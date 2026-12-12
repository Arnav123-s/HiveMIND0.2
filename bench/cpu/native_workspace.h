#pragma once
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <sys/mman.h>
#include <type_traits>
#include <unistd.h>

// The blueprint's concurrent payload is a byte budget, separate from virtual
// alignment and from the process high-water mark (which includes libraries).
class NativeWorkspace {
public:
    static constexpr std::size_t payload_limit = 512'116'535;
    static constexpr std::size_t alignment = 512ull << 20;

    template<class T> struct Slice {
        T* ptr = nullptr;
        std::size_t count = 0;
        T* data() const { return ptr; }
        T* begin() const { return ptr; }
        T* end() const { return ptr + count; }
        bool empty() const { return count == 0; }
        T& operator[](std::size_t i) const { return ptr[i]; }
    };

    NativeWorkspace() = default;
    NativeWorkspace(const NativeWorkspace&) = delete;
    NativeWorkspace& operator=(const NativeWorkspace&) = delete;
    ~NativeWorkspace() { release(); }
    std::size_t bytes() const { return bytes_; }
    bool aligned() const {
        return base_ && reinterpret_cast<std::uintptr_t>(base_) % alignment == 0;
    }

    // Run the same layout twice. Measure and admit all pages before loading,
    // then bind the typed slices after the checkpoint has been validated.
    void reset() {
        release();
        offset_ = bytes_ = 0;
        const long page = sysconf(_SC_PAGESIZE);
        if (page <= 0 || alignment % page) throw std::runtime_error("Unsupported page size");
        page_ = page;
    }
    template<class T> void place(Slice<T>& view, std::initializer_list<std::size_t> shape) {
        static_assert(std::is_trivial_v<T>);
        std::size_t count = 1;
        for (auto n : shape) {
            if (n && count > payload_limit / sizeof(T) / n)
                throw std::runtime_error("RAM cap exceeded by native shape");
            count *= n;
        }
        const auto pages = (count * sizeof(T) + page_ - 1) / page_;
        if (pages > ((base_ ? bytes_ : payload_limit) - offset_) / page_)
            throw std::runtime_error("RAM cap exceeded by native workspace");
        if (base_ && count) {
            view = {reinterpret_cast<T*>(base_ + offset_), count};
            std::uninitialized_value_construct_n(view.ptr, count);
        } else {
            view = {};
        }
        offset_ += pages * page_;
        if (!base_) bytes_ = offset_;
    }

    void allocate() {
        if (base_ || !bytes_) throw std::logic_error("Invalid native workspace plan");
        // Only the page-rounded live slices survive. Neither alignment gap is
        // touched or kept in the address space during training.
        auto raw = mmap(nullptr, bytes_ + alignment, PROT_READ | PROT_WRITE,
                        MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (raw == MAP_FAILED) throw std::bad_alloc();
        auto start = reinterpret_cast<std::uintptr_t>(raw);
        const auto lead = (alignment - start % alignment) % alignment;
        base_ = static_cast<unsigned char*>(raw) + lead;
        if (lead) munmap(raw, lead);
        munmap(base_ + bytes_, alignment - lead);
        offset_ = 0;
    }
private:
    void release() {
        if (base_) munmap(base_, bytes_);
        base_ = nullptr;
    }
    unsigned char* base_ = nullptr;
    std::size_t offset_ = 0, bytes_ = 0, page_ = 0;
};
