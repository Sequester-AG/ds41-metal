#pragma once
#include "tokenizer_split.hpp"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>
#include <queue>

namespace ds41 {

struct ToolCallItem {
    std::string id;
    std::string name;
    std::string arguments_json; // raw JSON object string
};

struct ChatMessage {
    std::string role;              // "system", "user", "assistant", "tool"
    std::string content;
    std::string reasoning_content;
    std::string tool_call_id;
    std::vector<ToolCallItem> tool_calls;
};

struct BPETokenizer {
    uint32_t vocab_size = 0;
    int32_t byte_to_id[256];
    std::vector<std::string> id_to_str;
    struct MergeVal { uint32_t rank; int32_t id; };
    std::unordered_map<uint64_t, MergeVal> merges;
    std::vector<std::pair<std::string, int32_t>> specials;
    std::unordered_map<std::string, int32_t> special_map;

    int32_t bos_id = 0;
    int32_t eos_id = 1;
    int32_t system_id = 128799;
    int32_t user_id = 128803;
    int32_t assistant_id = 128804;
    int32_t think_start_id = 128821;
    int32_t think_end_id = 128822;
    int32_t dsml_id = 128825;

    struct SpecialNode {
        std::unordered_map<unsigned char, size_t> next;
        int32_t id = -1;
    };
    std::vector<SpecialNode> special_trie;

    bool init(const std::string& bin_path) {
        FILE* f = std::fopen(bin_path.c_str(), "rb");
        if (!f) return false;
        char magic[4];
        if (std::fread(magic, 1, 4, f) != 4 || std::memcmp(magic, "TOK1", 4) != 0) { std::fclose(f); return false; }
        uint32_t n_merges = 0, n_specials = 0;
        std::fread(&vocab_size, 4, 1, f);
        std::fread(&n_merges, 4, 1, f);
        std::fread(&n_specials, 4, 1, f);
        std::fread(byte_to_id, 4, 256, f);

        id_to_str.resize(vocab_size);
        for (uint32_t i = 0; i < vocab_size; ++i) {
            uint16_t len = 0;
            std::fread(&len, 2, 1, f);
            id_to_str[i].resize(len);
            if (len > 0) std::fread(id_to_str[i].data(), 1, len, f);
        }

        merges.reserve(n_merges * 2);
        for (uint32_t r = 0; r < n_merges; ++r) {
            int32_t trip[3];
            std::fread(trip, 4, 3, f);
            uint64_t key = (uint64_t(uint32_t(trip[0])) << 32) | uint32_t(trip[1]);
            merges[key] = MergeVal{r, trip[2]};
        }

        specials.reserve(n_specials);
        for (uint32_t i = 0; i < n_specials; ++i) {
            uint16_t len = 0; int32_t tid = 0;
            std::fread(&len, 2, 1, f);
            std::fread(&tid, 4, 1, f);
            std::string s(len, '\0');
            if (len > 0) std::fread(s.data(), 1, len, f);
            specials.push_back({s, tid});
            special_map[s] = tid;
        }
        std::fclose(f);

        auto find_sp = [&](const char* k, int32_t def) {
            auto it = special_map.find(k);
            return it != special_map.end() ? it->second : def;
        };
        bos_id         = find_sp("<｜begin▁of▁sentence｜>", 0);
        eos_id         = find_sp("<｜end▁of▁sentence｜>", 1);
        system_id      = find_sp("<｜System｜>", 128799);
        user_id        = find_sp("<｜User｜>", 128803);
        assistant_id   = find_sp("<｜Assistant｜>", 128804);
        think_start_id = find_sp("<think>", 128821);
        think_end_id   = find_sp("</think>", 128822);
        dsml_id        = find_sp("｜DSML｜", 128825);

        special_trie.clear();
        special_trie.emplace_back();
        for (const auto& special : specials) {
            size_t node = 0;
            for (unsigned char c : special.first) {
                auto entry = special_trie[node].next.emplace(c, special_trie.size());
                size_t next = entry.first->second;
                if (entry.second) special_trie.emplace_back();
                node = next;
            }
            special_trie[node].id = special.second;
        }
        return true;
    }

    void bpe_chunk(std::string_view chunk, std::vector<int32_t>& out) const {
        if (chunk.empty()) return;
        if (chunk.size() <= 64) {
            std::vector<int32_t> syms;
            syms.reserve(chunk.size());
            for (unsigned char c : chunk) syms.push_back(byte_to_id[c]);
    
            while (syms.size() >= 2) {
                uint32_t best_rank = UINT32_MAX;
                int32_t best_id = -1;
                size_t best_pos = 0;
                for (size_t i = 0; i + 1 < syms.size(); ++i) {
                    uint64_t key = (uint64_t(uint32_t(syms[i])) << 32) | uint32_t(syms[i + 1]);
                    auto it = merges.find(key);
                    if (it != merges.end() && it->second.rank < best_rank) {
                        best_rank = it->second.rank;
                        best_id = it->second.id;
                        best_pos = i;
                    }
                }
                if (best_rank == UINT32_MAX) break;
                syms[best_pos] = best_id;
                syms.erase(syms.begin() + best_pos + 1);
            }
            out.insert(out.end(), syms.begin(), syms.end());
            return;
        }
        // Long pieces use an indexed linked list and a heap of adjacent pairs.
        // Original byte positions remain ordered after removal, so (rank,left)
        // preserves the scan algorithm's exact lowest-rank/leftmost tie rule.
        const size_t none = chunk.size();
        struct Node {
            int32_t id;
            size_t previous, next, version = 0;
            bool alive = true;
        };
        struct Pair {
            uint32_t rank;
            size_t left, version;
            int32_t merged_id;
        };
        struct Later {
            bool operator()(const Pair& a, const Pair& b) const {
                return a.rank != b.rank ? a.rank > b.rank : a.left > b.left;
            }
        };
        std::vector<Node> nodes;
        nodes.reserve(chunk.size());
        for (size_t i = 0; i < chunk.size(); ++i)
            nodes.push_back(Node{byte_to_id[(unsigned char)chunk[i]], i ? i-1 : none,
                                 i+1 < chunk.size() ? i+1 : none});
        std::priority_queue<Pair, std::vector<Pair>, Later> pairs;
        auto offer = [&](size_t left) {
            if (left == none || !nodes[left].alive || nodes[left].next == none) return;
            const auto& node = nodes[left];
            uint64_t key = (uint64_t(uint32_t(node.id)) << 32) | uint32_t(nodes[node.next].id);
            auto found = merges.find(key);
            if (found != merges.end() && found->second.rank != UINT32_MAX)
                pairs.push(Pair{found->second.rank, left, node.version, found->second.id});
        };
        for (size_t i = 0; i < nodes.size(); ++i) offer(i);
        while (!pairs.empty()) {
            Pair pair = pairs.top();
            pairs.pop();
            auto& left = nodes[pair.left];
            if (!left.alive || left.version != pair.version || left.next == none) continue;
            size_t right = left.next, before = left.previous, after = nodes[right].next;
            left.id = pair.merged_id;
            left.next = after;
            ++left.version;
            nodes[right].alive = false;
            if (after != none) nodes[after].previous = pair.left;
            // Only these two adjacent pairs changed. Invalidate old heap entries
            // even when a synthetic merge table produces the same token ID.
            if (before != none) ++nodes[before].version;
            offer(before);
            offer(pair.left);
        }
        for (size_t i = 0; i != none; i = nodes[i].next) out.push_back(nodes[i].id);
    }

    void encode_plain(std::string_view text, std::vector<int32_t>& out) const {
        for (const auto& part : pretokenize_v41(text)) bpe_chunk(part, out);
    }

    // Match every configured added token, longest first at each byte position.
    std::vector<int32_t> encode(std::string_view text) const {
        std::vector<int32_t> out;
        out.reserve(text.size() / 3 + 16);
        size_t pos = 0, plain_start = 0;
        while (pos < text.size()) {
            size_t node = 0, best_len = 0;
            int32_t best_id = -1;
            if (!special_trie.empty()) {
                for (size_t end = pos; end < text.size(); ++end) {
                    auto found = special_trie[node].next.find((unsigned char)text[end]);
                    if (found == special_trie[node].next.end()) break;
                    node = found->second;
                    if (special_trie[node].id >= 0) {
                        best_len = end - pos + 1;
                        best_id = special_trie[node].id;
                    }
                }
            }
            if (best_id < 0) { ++pos; continue; }
            if (pos > plain_start) encode_plain(text.substr(plain_start, pos-plain_start), out);
            out.push_back(best_id);
            pos += best_len;
            plain_start = pos;
        }
        if (plain_start < text.size()) encode_plain(text.substr(plain_start), out);
        return out;
    }

    std::string decode_token(int32_t id) const {
        if (id >= 0 && uint32_t(id) < vocab_size) return id_to_str[id];
        return "";
    }

    std::string decode(const std::vector<int32_t>& ids) const {
        std::string s;
        for (int32_t id : ids) s += decode_token(id);
        return s;
    }

    static std::string render_v41_tools_block(const std::vector<std::string>& tool_schemas_json) {
        std::string schemas;
        for (size_t i = 0; i < tool_schemas_json.size(); ++i) {
            if (i > 0) schemas += "\n";
            schemas += tool_schemas_json[i];
        }
        return "## Tools\n\n"
               "You have access to a set of tools to help answer the user's question. You can invoke tools by writing a \"<｜DSML｜ calls>\" block like the following:\n\n"
               "<｜DSML｜ calls>\n"
               "<｜DSML｜ invoke name=\"$TOOL_NAME\">\n"
               "<｜DSML｜ parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</｜DSML｜ parameter>\n"
               "...\n"
               "</｜DSML｜ invoke>\n"
               "<｜DSML｜ invoke name=\"$TOOL_NAME2\">\n"
               "...\n"
               "</｜DSML｜ invoke>\n"
               "</｜DSML｜ calls>\n\n"
               "String parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\n"
               "If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.\n\n"
               "Otherwise, output directly after </think> with tool calls or final response.\n\n"
               "### Available Tool Schemas\n\n" + schemas + "\n\n"
               "You MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n";
    }

    struct ChatMsg { std::string role; std::string content; };
    std::vector<int32_t> encode_chat(const std::vector<ChatMsg>& msgs, bool thinking = true) const {
        std::vector<ChatMessage> full;
        full.reserve(msgs.size());
        for (const auto& m : msgs) full.push_back(ChatMessage{m.role, m.content, "", "", {}});
        return encode_chat_v41(full, {}, thinking, 75, nullptr);
    }

    std::vector<int32_t> encode_chat_v41(
        const std::vector<ChatMessage>& raw_msgs,
        const std::vector<std::string>& tool_schemas_json,
        bool thinking,
        int reasoning_effort,
        std::string (*encode_tc_params_fn)(const std::string&)
    ) const {
        struct MergedMsg {
            std::string role;
            std::vector<std::string> parts;
            std::string content;
            std::string reasoning_content;
            std::vector<ToolCallItem> tool_calls;
            bool is_tool_only_user = false;
        };
        std::vector<MergedMsg> msgs;
        bool has_leading_sys = (!raw_msgs.empty() && raw_msgs[0].role == "system");
        if (!has_leading_sys && !tool_schemas_json.empty()) {
            MergedMsg sm; sm.role = "system"; sm.content = "";
            msgs.push_back(std::move(sm));
        }
        std::vector<ChatMessage> ordered_msgs = raw_msgs;
        for (size_t start = 0; start < ordered_msgs.size(); ++start) {
            if (ordered_msgs[start].role != "tool") continue;
            size_t end = start;
            while (end < ordered_msgs.size() && ordered_msgs[end].role == "tool") ++end;
            if (start > 0 && ordered_msgs[start-1].role == "assistant") {
                const auto& calls = ordered_msgs[start-1].tool_calls;
                auto rank = [&](const ChatMessage& result) {
                    for (size_t i = 0; i < calls.size(); ++i)
                        if (!result.tool_call_id.empty() && calls[i].id == result.tool_call_id) return i;
                    return calls.size();
                };
                std::stable_sort(ordered_msgs.begin() + start, ordered_msgs.begin() + end,
                    [&](const ChatMessage& a, const ChatMessage& b) { return rank(a) < rank(b); });
            }
            start = end - 1;
        }
        for (const auto& m : ordered_msgs) {
            if (m.role == "tool") {
                std::string blk = "<tool_result>" + m.content + "</tool_result>";
                if (!msgs.empty() && msgs.back().role == "user") {
                    msgs.back().parts.push_back(std::move(blk));
                } else {
                    MergedMsg um; um.role = "user"; um.parts.push_back(std::move(blk)); um.is_tool_only_user = true;
                    msgs.push_back(std::move(um));
                }
            } else if (m.role == "user") {
                if (!msgs.empty() && msgs.back().role == "user") {
                    msgs.back().parts.push_back(m.content);
                    msgs.back().is_tool_only_user = false;
                } else {
                    MergedMsg um; um.role = "user"; um.parts.push_back(m.content); um.is_tool_only_user = false;
                    msgs.push_back(std::move(um));
                }
            } else {
                MergedMsg mm;
                mm.role = m.role;
                mm.content = m.content;
                mm.reasoning_content = m.reasoning_content;
                mm.tool_calls = m.tool_calls;
                msgs.push_back(std::move(mm));
            }
        }

        int last_user_idx = -1;
        for (int i = (int)msgs.size() - 1; i >= 0; --i) {
            if ((msgs[i].role == "user" && !msgs[i].is_tool_only_user) || (msgs[i].role == "system" && i > 0)) {
                last_user_idx = i;
                break;
            }
        }

        std::string prompt;
        prompt.reserve(4096);
        prompt += "<｜begin▁of▁sentence｜>";

        if (reasoning_effort < 1) reasoning_effort = 75;
        if (reasoning_effort > 100) reasoning_effort = 100;
        std::string re_prefix = thinking
            ? ("Reasoning Effort: " + std::to_string(reasoning_effort) +
               " (range 1-100, the higher the value, the more thorough the reasoning)\n\n")
            : "";

        for (int i = 0; i < (int)msgs.size(); ++i) {
            const auto& m = msgs[i];
            if (i == 0 && (!re_prefix.empty() || m.role == "system")) {
                prompt += "<｜System｜>";
                prompt += re_prefix;
            }
            if (m.role == "system") {
                if (i > 0) prompt += "<｜System｜>";
                prompt += m.content;
                if (i == 0 && !tool_schemas_json.empty()) {
                    if (!m.content.empty()) prompt += "\n\n";
                    prompt += render_v41_tools_block(tool_schemas_json);
                }
            } else if (m.role == "user") {
                prompt += "<｜User｜>";
                for (size_t p = 0; p < m.parts.size(); ++p) {
                    if (p > 0) prompt += "\n\n";
                    prompt += m.parts[p];
                }
            } else if (m.role == "assistant") {
                if (thinking && i > last_user_idx) {
                    prompt += m.reasoning_content;
                    prompt += "</think>";
                }
                prompt += m.content;
                if (!m.tool_calls.empty()) {
                    prompt += "\n\n<｜DSML｜ calls>\n";
                    for (size_t t = 0; t < m.tool_calls.size(); ++t) {
                        if (t > 0) prompt += "\n";
                        prompt += "<｜DSML｜ invoke name=\"" + m.tool_calls[t].name + "\">\n";
                        if (encode_tc_params_fn) {
                            prompt += encode_tc_params_fn(m.tool_calls[t].arguments_json);
                        }
                        prompt += "\n</｜DSML｜ invoke>";
                    }
                    prompt += "\n</｜DSML｜ calls>";
                }
                prompt += "<｜end▁of▁sentence｜>";
            }

            bool next_is_assistant = (i + 1 < (int)msgs.size() && msgs[i + 1].role == "assistant");
            bool is_last = (i + 1 == (int)msgs.size());
            if ((m.role == "user" || (m.role == "system" && i > 0)) && (next_is_assistant || is_last)) {
                prompt += "<｜Assistant｜>";
                if (thinking && i >= last_user_idx) prompt += "<think>";
                else prompt += "</think>";
            }
        }
        return encode(prompt);
    }
};

} // namespace ds41
