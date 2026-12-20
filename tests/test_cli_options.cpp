#include "options.h"

#include <iostream>
#include <string_view>
#include <vector>

namespace {

int failures = 0;

void check(bool condition, std::string_view message) {
    if (condition) return;
    std::cerr << "FAIL: " << message << '\n';
    ++failures;
}

ninfer::cli::Options parse(std::vector<const char*> arguments) {
    return ninfer::cli::parse_options(static_cast<int>(arguments.size()),
                                      const_cast<char**>(arguments.data()));
}

} // namespace

int main() {
    using ninfer::ContinuationCacheTiers;
    check(
        parse({"ninfer", "model.ninfer", "--prompt", "hello", "--vision", "dynamic"}).vision_mode ==
            ninfer::VisionMode::Dynamic,
        "dynamic encoder placement");
    try {
        (void)parse({"ninfer", "model.ninfer", "--prompt", "hello", "--vision"});
        check(false, "missing Vision mode accepted");
    } catch (const std::invalid_argument&) {}
    check(parse({"ninfer", "model.ninfer", "--prompt", "hello"}).vision_mode ==
              ninfer::VisionMode::Auto,
          "Vision mode is left to the Engine by default");
    try {
        (void)parse({"ninfer", "model.ninfer", "--prompt", "hello", "--vision", "auto"});
        check(false, "--vision auto accepted");
    } catch (const std::invalid_argument&) {}
    check(parse({"ninfer", "model.ninfer", "--prompt", "hello", "--spec", "dflash",
                 "--draft-tokens", "7"})
                  .vision_mode == ninfer::VisionMode::Auto,
          "DFlash without --vision is accepted and left to the Engine");
    for (const char* mode : {"on", "dynamic"}) {
        const auto parsed = parse({"ninfer", "model.ninfer", "--prompt", "hello", "--spec",
                                   "dflash", "--draft-tokens", "7", "--vision", mode});
        check(parsed.vision_mode ==
                  (mode[0] == 'o' ? ninfer::VisionMode::On : ninfer::VisionMode::Dynamic),
              "the package decides whether DFlash supports Vision");
    }
    check(parse({"ninfer", "model.ninfer", "--prompt", "hello"}).continuation_cache.tiers ==
              ContinuationCacheTiers::Off,
          "native one-shot continuation cache defaults to off");
    check(parse({"ninfer", "model.ninfer", "--prompt", "hello",
                 "--continuation-cache-l2-mib", "32"})
              .continuation_cache.tiers == ContinuationCacheTiers::L1L2,
          "explicit native memory-cache tuning enables l1-l2");
    check(parse({"ninfer", "model.ninfer", "--prompt", "hello", "--continuation-cache-dir",
                 "/tmp/ninfer-cache"})
              .continuation_cache.tiers == ContinuationCacheTiers::L1L2L3,
          "explicit native cache directory enables l1-l2-l3");
    check(ninfer::cli::usage_text("ninfer").find("defaults to off") != std::string::npos,
          "native help documents the off default");
    return failures == 0 ? 0 : 1;
}
