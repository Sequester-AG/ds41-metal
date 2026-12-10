#pragma once
#include <string_view>
#include <string>
#include <vector>

namespace ds41 {
// The three ordered Split(Isolated) expressions in this model's tokenizer.json.
std::vector<std::string> pretokenize_v41(std::string_view text);
}
