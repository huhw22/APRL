#include "gpu_runtime.h"

#include <iostream>
#include <stdexcept>

int main() {
  try {
    using namespace aprl::gpu;
    constexpr std::size_t mib=1024*1024;
    configureForRank(0);
    const auto before=resourceUsage();
    {
      Buffer<unsigned char> a,b;
      a.resize(3*mib);
      b.resize(mib);
      const unsigned char seed=19;
      a.upload(&seed,1);
      bool rejected=false;
      try { a.resize(3*mib+1); }
      catch (const std::length_error&) { rejected=true; }
      unsigned char value=0;
      a.download(&value,1);
      const auto full=resourceUsage();
      if (!rejected || value!=seed || full.allocated!=4*mib || full.peakAllocated!=4*mib ||
          availableDeviceBytes()!=0)
        throw std::runtime_error("Device budget failed to protect the existing arrays");
    }
    const auto after=resourceUsage();
    if (after.allocated!=before.allocated || after.uploadBytes!=before.uploadBytes+1 ||
        after.downloadBytes!=before.downloadBytes+1)
      throw std::runtime_error("Incorrect device memory or transfer accounting");
    std::cout << "Verified 4 MiB per-rank device array limit, reuse, rejection and release\n";
    return 0;
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
