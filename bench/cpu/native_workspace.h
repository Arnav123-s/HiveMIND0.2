#pragma once
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <type_traits>
#ifdef _WIN32
#include "native_platform.h"
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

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
#ifdef _WIN32
        SYSTEM_INFO info{};
        GetSystemInfo(&info);
        const long page = info.dwPageSize;
#else
        const long page = sysconf(_SC_PAGESIZE);
#endif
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
#ifdef _WIN32
        // VirtualFree requires the original reservation. Alignment gaps
        // consume virtual addresses only, never commit charge or RSS.
        auto raw = VirtualAlloc(nullptr, bytes_ + alignment, MEM_RESERVE, PAGE_NOACCESS);
        if (!raw) throw std::bad_alloc();
        reservation_ = raw;
#else
        // Only the page-rounded live slices survive. Neither alignment gap is
        // touched or kept in the address space during training.
        auto raw = mmap(nullptr, bytes_ + alignment, PROT_READ | PROT_WRITE,
                        MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (raw == MAP_FAILED) throw std::bad_alloc();
#endif
        auto start = reinterpret_cast<std::uintptr_t>(raw);
        const auto lead = (alignment - start % alignment) % alignment;
        base_ = static_cast<unsigned char*>(raw) + lead;
#ifdef _WIN32
        if (!VirtualAlloc(base_, bytes_, MEM_COMMIT, PAGE_READWRITE)) {
            release();
            throw std::bad_alloc();
        }
#else
        if (lead) munmap(raw, lead);
        munmap(base_ + bytes_, alignment - lead);
#endif
        offset_ = 0;
    }
private:
#ifdef _WIN32
    void* reservation_ = nullptr;
#endif
    void release() {
#ifdef _WIN32
        if (reservation_) VirtualFree(reservation_, 0, MEM_RELEASE);
        reservation_ = nullptr;
#else
        if (base_) munmap(base_, bytes_);
#endif
        base_ = nullptr;
    }
    unsigned char* base_ = nullptr;
    std::size_t offset_ = 0, bytes_ = 0, page_ = 0;
};
