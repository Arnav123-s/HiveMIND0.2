#pragma once

// Export the C ABI alone. Keep the dispatcher and ISA-specific helpers private.
#if defined(_WIN32) && defined(HM_CPU_BUILD)
#define HM_API __declspec(dllexport)
#elif defined(_WIN32)
#define HM_API __declspec(dllimport)
#else
#define HM_API
#endif
