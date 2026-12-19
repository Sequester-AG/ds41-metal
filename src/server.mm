#include "engine.hpp"
#include "tokenizer.hpp"
#include <arpa/inet.h>
#include <atomic>
#include <chrono>
#include <cerrno>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <mutex>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sstream>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

// ============================================================================
// Zero-Dependency C++20 JSON Parser & Serializer (full RFC 8259 subset)
// ============================================================================
static std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back((char)c);
                }
        }
    }
    return out;
}

static void append_utf8(std::string& out, uint32_t cp) {
    if (cp <= 0x7F) {
        out.push_back((char)cp);
    } else if (cp <= 0x7FF) {
        out.push_back((char)(0xC0 | (cp >> 6)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
        out.push_back((char)(0xE0 | (cp >> 12)));
        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    } else {
        out.push_back((char)(0xF0 | (cp >> 18)));
        out.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    }
}

struct JsonVal {
    enum Type { JNULL, JBOOL, JNUM, JSTR, JARR, JOBJ } type = JNULL;
    bool b = false;
    double num = 0.0;
    std::string raw_num;
    std::string str;
    std::vector<JsonVal> arr;
    std::vector<std::pair<std::string, JsonVal>> obj;

    const JsonVal* get(const std::string& k) const {
        if (type != JOBJ) return nullptr;
        for (const auto& kv : obj) if (kv.first == k) return &kv.second;
        return nullptr;
    }
    std::string str_or(const std::string& def = "") const { return type == JSTR ? str : def; }

    std::string dump() const {
        switch (type) {
            case JNULL: return "null";
            case JBOOL: return b ? "true" : "false";
            case JNUM:  return raw_num.empty() ? std::to_string(num) : raw_num;
            case JSTR:  return "\"" + json_escape(str) + "\"";
            case JARR: {
                std::string s = "[";
                for (size_t i = 0; i < arr.size(); ++i) {
                    if (i > 0) s += ",";
                    s += arr[i].dump();
                }
                s += "]";
                return s;
            }
            case JOBJ: {
                std::string s = "{";
                for (size_t i = 0; i < obj.size(); ++i) {
                    if (i > 0) s += ",";
                    s += "\"" + json_escape(obj[i].first) + "\":" + obj[i].second.dump();
                }
                s += "}";
                return s;
            }
        }
        return "null";
    }
};

struct JsonParser {
    const std::string& s;
    size_t i = 0;

    void skip_ws() {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i;
    }

    static uint32_t hex4(const std::string& s, size_t pos) {
        uint32_t v = 0;
        for (size_t k = 0; k < 4 && pos + k < s.size(); ++k) {
            char c = s[pos + k];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= uint32_t(c - '0');
            else if (c >= 'a' && c <= 'f') v |= uint32_t(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= uint32_t(c - 'A' + 10);
            else return UINT32_MAX;
        }
        return v;
    }

    bool parse_string(std::string& out) {
        skip_ws();
        if (i >= s.size() || s[i] != '"') return false;
        ++i;
        out.clear();
        while (i < s.size() && s[i] != '"') {
            if (s[i] == '\\' && i + 1 < s.size()) {
                ++i;
                char c = s[i++];
                switch (c) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        if (i + 4 > s.size()) return false;
                        uint32_t cp = hex4(s, i); i += 4;
                        if (cp == UINT32_MAX) return false;
                        if (cp >= 0xD800 && cp <= 0xDBFF) {
                            if (i + 6 > s.size() || s[i] != '\\' || s[i+1] != 'u') return false;
                            uint32_t lo = hex4(s, i + 2);
                            if (lo < 0xDC00 || lo > 0xDFFF) return false;
                            i += 6;
                            cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                        } else if (cp >= 0xDC00 && cp <= 0xDFFF) return false;
                        append_utf8(out, cp);
                        break;
                    }
                    default: return false;
                }
            } else {
                unsigned char lead = (unsigned char)s[i];
                if (lead < 0x20) return false;
                if (lead < 0x80) { out.push_back(s[i++]); continue; }
                size_t count = (lead >= 0xC2 && lead <= 0xDF) ? 2 :
                               (lead >= 0xE0 && lead <= 0xEF) ? 3 :
                               (lead >= 0xF0 && lead <= 0xF4) ? 4 : 0;
                if (!count || i + count > s.size()) return false;
                for (size_t k = 1; k < count; ++k)
                    if (((unsigned char)s[i+k] & 0xC0) != 0x80) return false;
                unsigned char second = (unsigned char)s[i+1];
                if ((lead == 0xE0 && second < 0xA0) || (lead == 0xED && second >= 0xA0) ||
                    (lead == 0xF0 && second < 0x90) || (lead == 0xF4 && second >= 0x90)) return false;
                out.append(s, i, count);
                i += count;
            }
        }
        if (i < s.size() && s[i] == '"') { ++i; return true; }
        return false;
    }

    bool parse_val(JsonVal& v, int depth = 0) {
        if (depth > 64) return false;
        skip_ws();
        if (i >= s.size()) return false;
        char c = s[i];
        if (c == '"') {
            v.type = JsonVal::JSTR;
            return parse_string(v.str);
        }
        if (c == '{') {
            v.type = JsonVal::JOBJ;
            ++i;
            skip_ws();
            if (i < s.size() && s[i] == '}') { ++i; return true; }
            while (i < s.size()) {
                std::string k;
                if (!parse_string(k)) return false;
                skip_ws();
                if (i >= s.size() || s[i] != ':') return false;
                ++i;
                JsonVal child;
                if (!parse_val(child, depth + 1)) return false;
                if (v.get(k)) return false;
                v.obj.emplace_back(std::move(k), std::move(child));
                skip_ws();
                if (i < s.size() && s[i] == ',') { ++i; continue; }
                if (i < s.size() && s[i] == '}') { ++i; return true; }
                return false;
            }
            return false;
        }
        if (c == '[') {
            v.type = JsonVal::JARR;
            ++i;
            skip_ws();
            if (i < s.size() && s[i] == ']') { ++i; return true; }
            while (i < s.size()) {
                JsonVal child;
                if (!parse_val(child, depth + 1)) return false;
                v.arr.push_back(std::move(child));
                skip_ws();
                if (i < s.size() && s[i] == ',') { ++i; continue; }
                if (i < s.size() && s[i] == ']') { ++i; return true; }
                return false;
            }
            return false;
        }
        if (s.compare(i, 4, "true") == 0)  { v.type = JsonVal::JBOOL; v.b = true;  i += 4; return true; }
        if (s.compare(i, 5, "false") == 0) { v.type = JsonVal::JBOOL; v.b = false; i += 5; return true; }
        if (s.compare(i, 4, "null") == 0)  { v.type = JsonVal::JNULL; i += 4; return true; }
        if (c == '-' || (c >= '0' && c <= '9')) {
            size_t st = i;
            if (s[i] == '-') ++i;
            if (i >= s.size()) return false;
            if (s[i] == '0') ++i;
            else {
                if (s[i] < '1' || s[i] > '9') return false;
                while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
            }
            if (i < s.size() && s[i] == '.') {
                ++i;
                size_t fraction = i;
                while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
                if (i == fraction) return false;
            }
            if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
                ++i;
                if (i < s.size() && (s[i] == '+' || s[i] == '-')) ++i;
                size_t exponent = i;
                while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
                if (i == exponent) return false;
            }
            v.type = JsonVal::JNUM;
            v.raw_num = s.substr(st, i - st);
            v.num = std::strtod(v.raw_num.c_str(), nullptr);
            return true;
        }
        return false;
    }
};

// Convert tool_call JSON arguments string -> DeepSeek V4.1 DSML parameter lines
static std::string encode_json_args_to_dsml(const std::string& args_json) {
    JsonVal v;
    JsonParser p{args_json, 0};
    if (!p.parse_val(v)) {
        return "<｜DSML｜ parameter name=\"arguments\" string=\"true\">" + args_json + "</｜DSML｜ parameter>";
    }
    // Handle double-encoded JSON string
    if (v.type == JsonVal::JSTR) {
        JsonVal v2;
        JsonParser p2{v.str, 0};
        if (p2.parse_val(v2) && v2.type == JsonVal::JOBJ) v = std::move(v2);
    }
    if (v.type != JsonVal::JOBJ) {
        return "<｜DSML｜ parameter name=\"arguments\" string=\"false\">" + v.dump() + "</｜DSML｜ parameter>";
    }
    std::string out;
    for (size_t k = 0; k < v.obj.size(); ++k) {
        if (k > 0) out += "\n";
        const auto& kv = v.obj[k];
        bool is_str = (kv.second.type == JsonVal::JSTR &&
                       kv.second.str.find("<｜DSML｜") == std::string::npos &&
                       kv.second.str.find("</｜DSML｜") == std::string::npos &&
                       kv.second.str.find("<|DSML|") == std::string::npos &&
                       kv.second.str.find("</|DSML|") == std::string::npos);
        out += "<｜DSML｜ parameter name=\"" + kv.first + "\" string=\"" + (is_str ? "true" : "false") + "\">";
        out += is_str ? kv.second.str : kv.second.dump();
        out += "</｜DSML｜ parameter>";
    }
    return out;
}

// Match DeepSeek V4.1 DSML tag variants (with or without space after ｜, calls or function_calls)
static size_t find_any_tag(const std::string& s, size_t pos, const std::initializer_list<const char*>& tags, size_t* out_len = nullptr) {
    size_t best = std::string::npos;
    size_t blen = 0;
    for (const char* t : tags) {
        size_t p = s.find(t, pos);
        if (p != std::string::npos && (best == std::string::npos || p < best)) {
            best = p;
            blen = std::strlen(t);
        }
    }
    if (out_len) *out_len = blen;
    return best;
}

static size_t find_dsml_open(const std::string& s, size_t pos = 0) {
    return find_any_tag(s, pos, {
        "<｜DSML｜ calls>", "<｜DSML｜calls>",
        "<｜DSML｜ function_calls>", "<｜DSML｜function_calls>",
        "<|DSML| calls>", "<|DSML|calls>",
        "<|DSML| function_calls>", "<|DSML|function_calls>"
    });
}

static size_t find_dsml_close(const std::string& s, size_t pos = 0) {
    return find_any_tag(s, pos, {
        "</｜DSML｜ calls>", "</｜DSML｜calls>",
        "</｜DSML｜ function_calls>", "</｜DSML｜function_calls>",
        "</|DSML| calls>", "</|DSML|calls>",
        "</|DSML| function_calls>", "</|DSML|function_calls>"
    });
}

static size_t partial_dsml_open_suffix(const std::string& s) {
    static const char* const kOpens[] = {
        "<｜DSML｜ calls>", "<｜DSML｜calls>",
        "<｜DSML｜ function_calls>", "<｜DSML｜function_calls>",
        "<|DSML| calls>", "<|DSML|calls>",
        "<|DSML| function_calls>", "<|DSML|function_calls>"
    };
    size_t hold = 0;
    for (const char* tag : kOpens) {
        size_t tlen = std::strlen(tag);
        size_t max_k = std::min(s.size(), tlen - 1);
        for (size_t k = max_k; k > hold; --k) {
            if (s.compare(s.size() - k, k, tag, 0, k) == 0) { hold = k; break; }
        }
    }
    return hold;
}

// Parse DeepSeek V4.1 <｜DSML｜ calls>...</｜DSML｜ calls> block -> OpenAI ToolCallItems
static std::atomic<uint64_t> g_call_counter{1};

static std::vector<ds41::ToolCallItem> parse_dsml_tool_calls(const std::string& text, bool assign_ids = true) {
    // A malformed block is atomic: never dispatch a subset or invent {} when
    // parameter headers, JSON values, or closing tags could not be parsed.
    const std::initializer_list<const char*> opens = {"<｜DSML｜ calls>", "<｜DSML｜calls>", "<｜DSML｜ function_calls>", "<｜DSML｜function_calls>", "<|DSML| calls>", "<|DSML|calls>", "<|DSML| function_calls>", "<|DSML|function_calls>"};
    const std::initializer_list<const char*> closes = {"</｜DSML｜ calls>", "</｜DSML｜calls>", "</｜DSML｜ function_calls>", "</｜DSML｜function_calls>", "</|DSML| calls>", "</|DSML|calls>", "</|DSML| function_calls>", "</|DSML|function_calls>"};
    const std::initializer_list<const char*> inv_opens = {"<｜DSML｜ invoke", "<｜DSML｜invoke", "<|DSML| invoke", "<|DSML|invoke"};
    const std::initializer_list<const char*> inv_closes = {"</｜DSML｜ invoke>", "</｜DSML｜invoke>", "</|DSML| invoke>", "</|DSML|invoke>"};
    const std::initializer_list<const char*> par_opens = {"<｜DSML｜ parameter", "<｜DSML｜parameter", "<|DSML| parameter", "<|DSML|parameter"};
    const std::initializer_list<const char*> par_closes = {"</｜DSML｜ parameter>", "</｜DSML｜parameter>", "</|DSML| parameter>", "</|DSML|parameter>"};
    size_t pos = 0;
    auto whitespace = [](char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; };
    auto skip = [&]() { while (pos < text.size() && whitespace(text[pos])) ++pos; };
    auto consume = [&](const std::initializer_list<const char*>& tags) {
        for (const char* tag : tags) {
            size_t n = std::strlen(tag);
            if (text.compare(pos, n, tag) == 0) { pos += n; return true; }
        }
        return false;
    };
    auto header = [&](std::unordered_map<std::string, std::string>& attrs) {
        // Quoted attribute values may contain '>'; whitespace around '=' and
        // either quote style are unambiguous and must not silently drop a key.
        while (pos < text.size()) {
            if (text[pos] == '>') { ++pos; return true; }
            if (!whitespace(text[pos])) return false;
            skip();
            if (pos < text.size() && text[pos] == '>') { ++pos; return true; }
            size_t start = pos;
            while (pos < text.size() && ((text[pos] >= 'a' && text[pos] <= 'z') || text[pos] == '_')) ++pos;
            if (start == pos) return false;
            std::string key = text.substr(start, pos-start);
            skip();
            if (pos >= text.size() || text[pos++] != '=') return false;
            skip();
            if (pos >= text.size() || (text[pos] != '"' && text[pos] != '\'')) return false;
            char quote = text[pos++];
            start = pos;
            while (pos < text.size() && text[pos] != quote) ++pos;
            if (pos == text.size() || attrs.count(key)) return false;
            std::string encoded = "\"" + json_escape(text.substr(start, pos-start)) + "\"";
            JsonVal value;
            JsonParser parser{encoded, 0};
            if (!parser.parse_val(value)) return false;
            attrs.emplace(std::move(key), std::move(value.str));
            ++pos;
        }
        return false;
    };
    std::vector<ds41::ToolCallItem> calls;
    skip();
    while (pos < text.size()) {
        if (!consume(opens)) return {};
        skip();
        while (!consume(closes)) {
            if (!consume(inv_opens)) return {};
            std::unordered_map<std::string, std::string> attrs;
            if (!header(attrs) || attrs.size() != 1 || !attrs.count("name") || attrs["name"].empty()) return {};
            ds41::ToolCallItem item;
            item.name = attrs["name"];
            JsonVal args; args.type = JsonVal::JOBJ;
            skip();
            while (!consume(inv_closes)) {
                if (!consume(par_opens)) return {};
                attrs.clear();
                if (!header(attrs) || !attrs.count("name") || attrs["name"].empty() || attrs.size() > 2 ||
                    (attrs.size() == 2 && !attrs.count("string"))) return {};
                const std::string name = attrs["name"];
                if (args.get(name)) return {};
                bool is_string = !attrs.count("string") || attrs["string"] == "true";
                if (!is_string && attrs["string"] != "false") return {};
                JsonVal value;
                if (is_string) {
                    size_t close_len = 0;
                    size_t end = find_any_tag(text, pos, par_closes, &close_len);
                    if (end == std::string::npos) return {};
                    std::string encoded = "\"" + json_escape(text.substr(pos, end-pos)) + "\"";
                    JsonParser parser{encoded, 0};
                    if (!parser.parse_val(value)) return {};
                    pos = end + close_len;
                } else {
                    // Parse the JSON value itself, so apparent DSML delimiters
                    // inside quoted JSON strings never terminate a parameter.
                    JsonParser parser{text, pos};
                    if (!parser.parse_val(value)) return {};
                    parser.skip_ws();
                    pos = parser.i;
                    if (!consume(par_closes)) return {};
                }
                args.obj.emplace_back(name, std::move(value));
                skip();
            }
            item.arguments_json = args.dump();
            calls.push_back(std::move(item));
            skip();
        }
        skip();
    }
    if (assign_ids) for (auto& item : calls) item.id = "call_" + std::to_string(g_call_counter.fetch_add(1));
    return calls;
}

// ============================================================================
// OpenAI Chat Completion Request Parsing
// ============================================================================
struct ChatReq {
    std::vector<ds41::ChatMessage> messages;
    std::vector<std::string> tool_schemas_json;
    std::vector<std::string> tool_names;
    std::vector<std::string> stop_seqs;
    int max_tokens = 8192;
    float temperature = 0.0f;
    float top_p = 0.95f;
    std::vector<std::string> image_urls;
    std::string model = "deepseek-v4.1-flash";
    int reasoning_effort = 75;
    bool thinking = true;
    bool stream = false;
};

static std::string extract_image_url_from_block(const JsonVal& blk) {
    if (const auto* iu = blk.get("image_url")) {
        if (iu->type == JsonVal::JSTR) return iu->str;
        if (iu->type == JsonVal::JOBJ) {
            if (const auto* u = iu->get("url")) return u->str_or();
        }
    }
    if (const auto* u = blk.get("url")) return u->str_or();
    if (const auto* src = blk.get("source")) {
        if (src->type == JsonVal::JOBJ) {
            if (const auto* d = src->get("data")) {
                std::string mt = "image/png";
                if (const auto* m = src->get("media_type")) if (!m->str_or().empty()) mt = m->str_or();
                return "data:" + mt + ";base64," + d->str_or();
            }
            if (const auto* u = src->get("url")) return u->str_or();
        }
    }
    return "";
}

static std::string extract_content_multimodal(const JsonVal* cv, std::vector<std::string>& out_imgs) {
    if (!cv) return "";
    if (cv->type == JsonVal::JSTR) return cv->str;
    if (cv->type == JsonVal::JARR) {
        std::string out;
        for (const auto& blk : cv->arr) {
            if (blk.type == JsonVal::JOBJ) {
                std::string t = blk.get("type") ? blk.get("type")->str_or() : "";
                if (t == "text" || t == "input_text" || t == "output_text") {
                    const auto* txt = blk.get("text");
                    if (txt && txt->type == JsonVal::JSTR) {
                        if (!out.empty()) out += "\n";
                        out += txt->str;
                    }
                } else if (t == "image_url" || t == "input_image" || t == "image") {
                    std::string url = extract_image_url_from_block(blk);
                    if (!url.empty()) {
                        out_imgs.push_back(std::move(url));
                        out += "<｜deepseek_image｜>";
                    }
                }
            }
        }
        return out;
    }
    return "";
}

static ChatReq parse_chat_req(const std::string& body) {
    ChatReq req;
    JsonVal root;
    JsonParser p{body, 0};
    if (!p.parse_val(root) || root.type != JsonVal::JOBJ) return req;

    if (const auto* v = root.get("max_tokens")) {
        if (v->type == JsonVal::JNUM && v->num > 0) req.max_tokens = std::max(1, (int)v->num);
    }
    if (const auto* v = root.get("max_completion_tokens")) {
        if (v->type == JsonVal::JNUM && v->num > 0) req.max_tokens = std::max(1, (int)v->num);
    }
    if (const auto* v = root.get("temperature")) {
        if (v->type == JsonVal::JNUM) req.temperature = (float)v->num;
    }
    if (const auto* v = root.get("top_p")) {
        if (v->type == JsonVal::JNUM) req.top_p = (float)v->num;
    }
    if (const auto* v = root.get("model")) {
        if (v->type == JsonVal::JSTR && !v->str.empty()) req.model = v->str;
    }
    if (const auto* v = root.get("stream")) {
        if (v->type == JsonVal::JBOOL) req.stream = v->b;
    }
    if (const auto* v = root.get("enable_thinking")) {
        if (v->type == JsonVal::JBOOL) req.thinking = v->b;
    }
    if (const auto* v = root.get("thinking")) {
        if (v->type == JsonVal::JBOOL) req.thinking = v->b;
    }
    if (const auto* ctk = root.get("chat_template_kwargs")) {
        if (ctk->type == JsonVal::JOBJ) {
            if (const auto* v = ctk->get("enable_thinking")) if (v->type == JsonVal::JBOOL) req.thinking = v->b;
            if (const auto* v = ctk->get("thinking")) if (v->type == JsonVal::JBOOL) req.thinking = v->b;
        }
    }
    if (const auto* v = root.get("reasoning_effort")) {
        if (v->type == JsonVal::JNUM) req.reasoning_effort = (int)v->num;
        else if (v->type == JsonVal::JSTR) {
            if (v->str == "low") req.reasoning_effort = 50;
            else if (v->str == "high") req.reasoning_effort = 75;
            else if (v->str == "max") req.reasoning_effort = 100;
            else if (v->str == "none" || v->str == "off") req.thinking = false;
        }
    }
    if (const auto* v = root.get("stop")) {
        if (v->type == JsonVal::JSTR && !v->str.empty()) req.stop_seqs.push_back(v->str);
        else if (v->type == JsonVal::JARR) {
            for (const auto& s : v->arr) if (s.type == JsonVal::JSTR && !s.str.empty()) req.stop_seqs.push_back(s.str);
        }
    }
    std::string forced_tool_name;
    bool disable_tools = false;
    if (const auto* tc = root.get("tool_choice")) {
        if (tc->type == JsonVal::JSTR && tc->str == "none") {
            disable_tools = true;
        } else if (tc->type == JsonVal::JOBJ) {
            if (const auto* fn = tc->get("function")) {
                if (fn->type == JsonVal::JOBJ) {
                    if (const auto* nm = fn->get("name")) forced_tool_name = nm->str_or();
                }
            }
            if (forced_tool_name.empty()) {
                if (const auto* nm = tc->get("name")) forced_tool_name = nm->str_or();
            }
        }
    }
    if (!disable_tools) {
        if (const auto* tools = root.get("tools")) {
            if (tools->type == JsonVal::JARR) {
                for (const auto& t : tools->arr) {
                    if (t.type == JsonVal::JOBJ) {
                        const auto* fn = t.get("function");
                        if (fn && fn->type == JsonVal::JOBJ) {
                            if (!forced_tool_name.empty()) {
                                const auto* nm = fn->get("name");
                                if (!nm || nm->str_or() != forced_tool_name) continue;
                            }
                            req.tool_schemas_json.push_back(fn->dump());
                            if (const auto* nm = fn->get("name")) req.tool_names.push_back(nm->str_or());
                        }
                    }
                }
            }
        }
    }
    if (const auto* msgs = root.get("messages")) {
        if (msgs->type == JsonVal::JARR) {
            for (const auto& m : msgs->arr) {
                if (m.type != JsonVal::JOBJ) continue;
                ds41::ChatMessage cm;
                if (const auto* r = m.get("role")) cm.role = r->str_or();
                cm.content = extract_content_multimodal(m.get("content"), req.image_urls);
                if (const auto* rc = m.get("reasoning_content")) cm.reasoning_content = rc->str_or();
                if (const auto* tcid = m.get("tool_call_id")) cm.tool_call_id = tcid->str_or();
                if (const auto* tcs = m.get("tool_calls")) {
                    if (tcs->type == JsonVal::JARR) {
                        for (const auto& tc : tcs->arr) {
                            if (tc.type != JsonVal::JOBJ) continue;
                            ds41::ToolCallItem item;
                            if (const auto* idv = tc.get("id")) item.id = idv->str_or();
                            if (const auto* fn = tc.get("function")) {
                                if (const auto* nm = fn->get("name")) item.name = nm->str_or();
                                if (const auto* ag = fn->get("arguments")) {
                                    item.arguments_json = (ag->type == JsonVal::JSTR) ? ag->str : ag->dump();
                                }
                            }
                            if (!item.name.empty()) cm.tool_calls.push_back(std::move(item));
                        }
                    }
                }
                if (!cm.role.empty()) req.messages.push_back(std::move(cm));
            }
        }
    }
    return req;
}

static bool decode_chunked_body(const std::string& in, std::string& out) {
    out.clear();
    size_t pos = 0;
    while (pos < in.size()) {
        size_t crlf = in.find("\r\n", pos);
        if (crlf == std::string::npos) return false;
        std::string hex = in.substr(pos, crlf - pos);
        size_t semi = hex.find(';');
        if (semi != std::string::npos) hex.resize(semi);
        char* endp = nullptr;
        unsigned long long sz = std::strtoull(hex.c_str(), &endp, 16);
        if (endp == hex.c_str()) return false;
        pos = crlf + 2;
        if (sz == 0) {
            return in.find("\r\n", pos) != std::string::npos;
        }
        if (pos + (size_t)sz + 2 > in.size()) return false;
        out.append(in, pos, (size_t)sz);
        pos += (size_t)sz + 2;
    }
    return false;
}

static bool send_all(int fd, const std::string& data) {
    size_t sent = 0;
    while (sent < data.size()) {
        ssize_t n = ::send(fd, data.data() + sent, data.size() - sent, 0);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        sent += (size_t)n;
    }
    return true;
}

struct ClientConnection {
    int fd;
    bool write_failed = false;
    bool cancel_on_eof = false;

    bool cancelled() const {
        if (write_failed) return true;
        char byte;
        ssize_t n = ::recv(fd, &byte, 1, MSG_PEEK | MSG_DONTWAIT);
        // A non-streaming HTTP client may legitimately half-close its request
        // while still reading the response. Do not discard that response.
        if (n == 0) return cancel_on_eof;
        return n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR;
    }
    bool send(const std::string& payload) {
        if (write_failed) return false;
        if (!send_all(fd, payload)) { write_failed = true; return false; }
        return true;
    }
};

// ============================================================================
// Bare-Metal Generation Loop:
//   - 5.6 MB Prefix KV Cache Snapshots (multi-turn instant reuse up to 131K!)
//   - Confidence-Gated Adaptive DSpark MTP (works for BOTH temp=0 and temp>0!)
//   - Zero-Cost O(1) 3-Gram Prompt-Copy Drafter (up to M=12 verify!)
//   - Streaming DeepSeek V4.1 DSML <｜DSML｜ calls> -> OpenAI tool_calls!
// ============================================================================
struct GenStats {
    int prompt_tokens = 0;
    int cached_tokens = 0;
    int completion_tokens = 0;
    int mtp_cycles = 0;
    int mtp_accepted = 0;
    int copy_cycles = 0;
    int copy_accepted = 0;
    int m1_steps = 0;
    double prefill_s = 0.0;
    double decode_s = 0.0;
    std::string reasoning;
    std::string content;
    std::vector<ds41::ToolCallItem> tool_calls;
    std::string finish_reason = "stop";
    std::string error_code;
    bool cancelled = false;
};

static void mark_generation_error(GenStats& st, const char* code) {
    if (st.error_code.empty()) st.error_code = code;
    st.finish_reason = "error";
    st.tool_calls.clear();
}

static std::string model_output_error_json(const GenStats& st) {
    const char* message = st.error_code == "generation_loop" ? "The inference model produced a repetition loop." :
                          st.error_code == "invalid_utf8" ? "The inference model produced invalid text encoding." :
                          "The inference model produced an invalid tool call.";
    return "{\"type\":\"invalid_model_output\",\"code\":\"" + json_escape(st.error_code) +
           "\",\"message\":\"" + message + "\"}";
}

static std::string chat_model_error_sse(const GenStats& st) {
    return "data: {\"error\":" + model_output_error_json(st) + "}\n\ndata: [DONE]\n\n";
}

static std::string model_error_http(const std::string& body) {
    return "HTTP/1.1 502 Bad Gateway\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: " +
           std::to_string(body.size()) + "\r\n\r\n" + body;
}

static inline uint64_t hash3(int32_t a, int32_t b, int32_t c) {
    uint64_t h = uint64_t(uint32_t(a)) * 0x9E3779B97F4A7C15ULL;
    h ^= uint64_t(uint32_t(b)) * 0xBF58476D1CE4E5B9ULL;
    h ^= uint64_t(uint32_t(c)) * 0x94D049BB133111EBULL;
    return h ^ (h >> 30);
}

static size_t utf8_complete_prefix_len(const std::string& s, bool* invalid = nullptr) {
    if (invalid) *invalid = false;
    size_t pos = 0;
    while (pos < s.size()) {
        unsigned char lead = (unsigned char)s[pos];
        if (lead < 0x80) { ++pos; continue; }
        size_t count = (lead >= 0xC2 && lead <= 0xDF) ? 2 :
                       (lead >= 0xE0 && lead <= 0xEF) ? 3 :
                       (lead >= 0xF0 && lead <= 0xF4) ? 4 : 0;
        if (!count) { if (invalid) *invalid = true; return pos; }
        for (size_t k = 1; k < count && pos+k < s.size(); ++k) {
            unsigned char next = (unsigned char)s[pos+k];
            if ((next & 0xC0) != 0x80 || (k == 1 &&
                ((lead == 0xE0 && next < 0xA0) || (lead == 0xED && next >= 0xA0) ||
                 (lead == 0xF0 && next < 0x90) || (lead == 0xF4 && next >= 0x90)))) {
                if (invalid) *invalid = true;
                return pos;
            }
        }
        if (pos + count > s.size()) return pos;
        pos += count;
    }
    return pos;
}

static GenStats run_generate(ds41::DS41Engine& eng, const ds41::BPETokenizer& tok,
                             const std::vector<int32_t>& prompt_ids, int max_tokens,
                             float temperature, float top_p, bool use_mtp, bool use_prefix_cache,
                             bool start_in_think,
                             const std::vector<std::string>& stop_seqs,
                             std::function<void(const std::string&, bool)> on_piece,
                             const std::vector<ds41::EncodedImageSpan>* image_spans = nullptr,
                             std::function<bool()> cancelled = nullptr) {
    GenStats st;
    st.prompt_tokens = (int)prompt_ids.size();
    auto stopped = [&]() {
        if (st.cancelled || (cancelled && cancelled())) {
            st.cancelled = true;
            st.finish_reason = "cancelled";
            st.tool_calls.clear();
            return true;
        }
        return false;
    };
    if (stopped()) return st;
    if (prompt_ids.empty() || prompt_ids.size() + 2 >= eng.cfg.max_seq_len) {
        st.finish_reason = "length";
        return st;
    }

    uint64_t rng = 0x9E3779B97F4A7C15ULL ^ uint64_t(std::chrono::steady_clock::now().time_since_epoch().count());

    // V9: O(1) rolling 5-gram + 4-gram + 3-gram suffix index with exact match-order reporting
    std::vector<int32_t> history;
    history.reserve(prompt_ids.size() + size_t(max_tokens) + 16);
    std::unordered_map<uint64_t, uint32_t> trigram_pos, quadgram_pos, pentagram_pos;
    trigram_pos.reserve(prompt_ids.size() + 1024);
    quadgram_pos.reserve(prompt_ids.size() + 1024);
    pentagram_pos.reserve(prompt_ids.size() + 1024);
    // V15: Flat O(1) direct-mapped C bigram table for prompt-recall tree leaf (zero heap churn)
    struct BigramSlot { uint64_t key; int32_t next_tok; };
    constexpr uint32_t BG_BITS = 18u, BG_MASK = (1u << BG_BITS) - 1u;
    std::vector<BigramSlot> bigram_tbl(1u << BG_BITS, BigramSlot{UINT64_MAX, -1});
    auto bigram_key = [](int32_t a, int32_t b) -> uint64_t {
        return (uint64_t(uint32_t(a)) << 32) | uint64_t(uint32_t(b));
    };
    auto bigram_idx = [&](uint64_t k) -> uint32_t {
        return uint32_t((k * 0x9E3779B97F4A7C15ULL) >> (64u - BG_BITS)) & BG_MASK;
    };
    auto lookup_bigram = [&](int32_t a, int32_t b) -> int32_t {
        uint64_t k = bigram_key(a, b);
        const auto& sl = bigram_tbl[bigram_idx(k)];
        return (sl.key == k) ? sl.next_tok : -1;
    };
    auto hash4 = [](int32_t a, int32_t b, int32_t c, int32_t d) -> uint64_t {
        uint64_t h = uint64_t(uint32_t(a)) * 0x9E3779B97F4A7C15ULL;
        h = (h ^ uint64_t(uint32_t(b))) * 0xBF58476D1CE4E5B9ULL;
        h = (h ^ uint64_t(uint32_t(c))) * 0x94D049BB133111EBULL;
        return h ^ (uint64_t(uint32_t(d)) * 0xD6E8FEB86659FD93ULL);
    };
    auto hash5 = [&](int32_t a, int32_t b, int32_t c, int32_t d, int32_t e) -> uint64_t {
        return (hash4(a, b, c, d) * 0x9E3779B97F4A7C15ULL) ^ (uint64_t(uint32_t(e)) * 0x517CC1B727220A95ULL);
    };
    auto push_hist = [&](int32_t tid) {
        size_t n = history.size();
        if (n >= 2) {
            uint64_t bk = bigram_key(history[n-2], history[n-1]);
            bigram_tbl[bigram_idx(bk)] = BigramSlot{bk, tid};
        }
        if (n >= 3) trigram_pos[hash3(history[n-3], history[n-2], history[n-1])] = uint32_t(n - 1);
        if (n >= 4) quadgram_pos[hash4(history[n-4], history[n-3], history[n-2], history[n-1])] = uint32_t(n - 1);
        if (n >= 5) pentagram_pos[hash5(history[n-5], history[n-4], history[n-3], history[n-2], history[n-1])] = uint32_t(n - 1);
        history.push_back(tid);
    };
    for (int32_t tid : prompt_ids) push_hist(tid);

    auto lookup_copy = [&](int32_t t0, int32_t t1, int32_t t2, int max_n, int32_t* out,
                           int32_t tm1 = -1, int32_t tm2 = -1, int* out_order = nullptr) -> int {
        uint32_t p = 0;
        int order = 0;
        if (tm2 >= 0 && tm1 >= 0) {
            auto it5 = pentagram_pos.find(hash5(tm2, tm1, t0, t1, t2));
            if (it5 != pentagram_pos.end()) {
                uint32_t q = it5->second;
                if (q >= 4u && q + 1u < history.size() &&
                    history[q-4] == tm2 && history[q-3] == tm1 && history[q-2] == t0 && history[q-1] == t1 && history[q] == t2) {
                    p = q; order = 5;
                }
            }
        }
        if (order == 0 && tm1 >= 0) {
            auto it4 = quadgram_pos.find(hash4(tm1, t0, t1, t2));
            if (it4 != quadgram_pos.end()) {
                uint32_t q = it4->second;
                if (q >= 3u && q + 1u < history.size() &&
                    history[q-3] == tm1 && history[q-2] == t0 && history[q-1] == t1 && history[q] == t2) {
                    p = q; order = 4;
                }
            }
        }
        if (order == 0) {
            auto it = trigram_pos.find(hash3(t0, t1, t2));
            if (it == trigram_pos.end()) { if (out_order) *out_order = 0; return 0; }
            p = it->second;
            if (p + 1u >= history.size()) { if (out_order) *out_order = 0; return 0; }
            if (p < 2u || history[p-2] != t0 || history[p-1] != t1 || history[p] != t2) { if (out_order) *out_order = 0; return 0; }
            order = 3;
        }
        if (out_order) *out_order = order;
        int cnt = 0;
        while (cnt < max_n && p + 1u + uint32_t(cnt) < history.size()) {
            out[cnt] = history[p + 1u + uint32_t(cnt)];
            ++cnt;
        }
        return cnt;
    };

    if (stopped()) return st;
    // 1. Prefix KV Cache Lookup + Incremental Prefill (works for BOTH text-only and multimodal chats!)
    auto tp0 = std::chrono::steady_clock::now();
    const bool has_images = (image_spans != nullptr && !image_spans->empty());
    std::vector<ds41::ImageSpanSig> img_sigs;
    if (has_images) {
        img_sigs.reserve(image_spans->size());
        for (const auto& sp : *image_spans) {
            img_sigs.push_back(ds41::ImageSpanSig{sp.start_pos, sp.n_tokens, sp.content_hash});
        }
    }
    const std::vector<ds41::ImageSpanSig>* img_sigs_ptr = has_images ? &img_sigs : nullptr;
    const bool eff_prefix_cache = use_prefix_cache;
    bool mtp_kv_valid = false;
    uint32_t pos = 0;
    if (eff_prefix_cache) {
        pos = eng.restore_best_prefix(prompt_ids, mtp_kv_valid, img_sigs_ptr);
        st.cached_tokens = (int)pos;
    } else {
        eng.reset_kv();
    }

    int32_t next_tok = 0;
    bool greedy = (temperature <= 1e-4f);
    // Split 1 token before trailing <think> so the saved KV snapshot matches Turn-2 (which strips <think>!)
    uint32_t total_prompt = (uint32_t)prompt_ids.size();
    bool split_last_tok = (eff_prefix_cache && total_prompt > 64u && pos + 1u < total_prompt);
    uint32_t main_end = split_last_tok ? (total_prompt - 1u) : total_prompt;

    // Build ordered KV checkpoint targets inside (pos, main_end]:
    //  1. Pinned checkpoint right before the first <|User|> token (caches system prompt + all tool schemas across users/chats!)
    //  2. Turn-boundary checkpoints right before subsequent <|User|> tokens (prevents multi-KB fallback when prior thinking is stripped)
    //  3. Final checkpoint at main_end (right before trailing <think>)
    struct PrefillSeg { uint32_t end_pos; bool save_snap; bool pinned; };
    std::vector<PrefillSeg> segs;
    if (eff_prefix_cache && main_end > pos) {
        uint32_t last_cp = pos;
        bool found_first_user = false;
        for (uint32_t i = 0; i < main_end; ++i) {
            if (prompt_ids[i] == tok.user_id) {
                bool is_first = !found_first_user;
                found_first_user = true;
                if (i <= pos) continue;
                if (is_first) {
                    if (i >= 256u && i + 1u < main_end) {
                        segs.push_back(PrefillSeg{i, true, true});
                        last_cp = i;
                    }
                } else {
                    if (i >= last_cp + 1024u && i + 128u < main_end) {
                        segs.push_back(PrefillSeg{i, true, false});
                        last_cp = i;
                    }
                }
            }
        }
    }
    if (eff_prefix_cache && main_end > pos + 1u) {
        uint32_t lcp = eng.find_longest_common_prefix(prompt_ids, main_end, img_sigs_ptr);
        if (lcp >= pos + 256u && lcp + 1u < main_end) {
            segs.push_back(PrefillSeg{lcp, true, lcp >= 1024u});
        }
    }
    if (main_end > pos) {
        segs.push_back(PrefillSeg{main_end, eff_prefix_cache, false});
    }
    if (segs.size() > 1) {
        std::sort(segs.begin(), segs.end(), [](const PrefillSeg& a, const PrefillSeg& b) {
            return a.end_pos < b.end_pos;
        });
        std::vector<PrefillSeg> uniq;
        uniq.reserve(segs.size());
        for (const auto& s : segs) {
            if (!uniq.empty() && uniq.back().end_pos == s.end_pos) {
                uniq.back().save_snap = uniq.back().save_snap || s.save_snap;
                uniq.back().pinned = uniq.back().pinned || s.pinned;
            } else {
                uniq.push_back(s);
            }
        }
        segs = std::move(uniq);
    }

    if (stopped()) return st;
    if (main_end > pos + eng.cfg.max_chunk) {
        eng.prepare_prompt_engram(prompt_ids.data() + pos, main_end - pos, pos);
    }
    for (size_t si = 0; si < segs.size(); ++si) {
        if (stopped()) return st;
        const auto& seg = segs[si];
        bool is_final_seg = (si + 1 == segs.size());
        uint32_t seg_end = seg.end_pos;
        uint32_t seg_len = seg_end - pos;
        bool seg_has_img = false;
        if (has_images) {
            for (const auto& sp : *image_spans) {
                if (sp.start_pos < seg_end && sp.start_pos + sp.n_tokens > pos) { seg_has_img = true; break; }
            }
        }
        // CED (L0..20 + tail-128 L20..39) is valid for any text-only segment > 128 tokens (cold or incremental!)
        bool seg_ced = (!seg_has_img && eng.cfg.ced_prefill && seg_len > 128u && eng.cfg.num_layers > 20);
        while (pos < seg_end) {
            if (stopped()) return st;
            uint32_t rem = seg_end - pos;
            uint32_t chunk = std::min<uint32_t>(rem, eng.cfg.max_chunk);
            if (seg_ced && rem > eng.cfg.max_chunk && (rem - eng.cfg.max_chunk) < 128u) {
                chunk = rem - 128u;
            }
            bool is_last_in_seg = (pos + chunk == seg_end);
            uint32_t next_start = 0, next_chunk = 0;
            if (!is_last_in_seg) {
                next_start = pos + chunk;
                uint32_t nrem = seg_end - next_start;
                next_chunk = std::min<uint32_t>(nrem, eng.cfg.max_chunk);
                if (seg_ced && nrem > eng.cfg.max_chunk && (nrem - eng.cfg.max_chunk) < 128u) {
                    next_chunk = nrem - 128u;
                }
                if (next_chunk < 16u) { next_start = 0; next_chunk = 0; }
            }
            int ced_mode = seg_ced ? (is_last_in_seg ? 2 : 1) : 0;
            bool seed_mtp = (use_mtp && eng.has_mtp && is_final_seg &&
                             (seg_ced ? is_last_in_seg : (pos + chunk + 128u >= main_end)));
            next_tok = eng.forward(prompt_ids.data() + pos, chunk, pos, false, seed_mtp, nullptr, false, ced_mode,
                                   has_images ? image_spans : nullptr, next_start, next_chunk);
            if (stopped()) return st;
            if (seed_mtp) mtp_kv_valid = true;
            pos += chunk;
            if (eff_prefix_cache && !is_last_in_seg && !seg_ced) {
                eng.save_kv_snapshot(prompt_ids, pos, mtp_kv_valid, false, img_sigs_ptr);
            }
        }
        if (seg.save_snap && pos > 0) {
            eng.save_kv_snapshot(prompt_ids, pos, is_final_seg ? mtp_kv_valid : false, seg.pinned, img_sigs_ptr);
        }
    }
    if (pos < total_prompt) {
        if (stopped()) return st;
        bool seed_mtp = (use_mtp && eng.has_mtp);
        next_tok = eng.forward(prompt_ids.data() + pos, total_prompt - pos, pos, false, seed_mtp, nullptr, false, 0, nullptr);
        if (stopped()) return st;
        if (seed_mtp) mtp_kv_valid = true;
        pos = total_prompt;
    }
    if (!greedy) next_tok = eng.sample_logits(0, temperature, top_p, rng);
    st.prefill_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();

    // Streaming DSML <｜DSML｜ calls> / <｜DSML｜calls> / <｜DSML｜ function_calls> interceptor
    bool in_think = start_in_think;
    bool in_dsml = false;
    bool loop_broken = false;
    bool requested_stop = false;
    bool regime_reset_req = false;
    std::string pending_content;
    std::string pending_content_utf8;
    std::string pending_reasoning;
    std::string dsml_raw;

    auto flush_reasoning = [&]() {
        if (!pending_reasoning.empty()) {
            bool invalid = false;
            size_t complete = utf8_complete_prefix_len(pending_reasoning, &invalid);
            if (invalid || complete != pending_reasoning.size()) mark_generation_error(st, "invalid_utf8");
            else if (st.error_code.empty()) {
                st.reasoning += pending_reasoning;
                if (on_piece) on_piece(pending_reasoning, true);
            }
            pending_reasoning.clear();
        }
    };

    auto emit_reasoning_text = [&](const std::string& piece) {
        if (piece.empty() || !st.error_code.empty() || stopped()) return;
        pending_reasoning += piece;
        bool invalid = false;
        size_t clen = utf8_complete_prefix_len(pending_reasoning, &invalid);
        if (invalid) {
            mark_generation_error(st, "invalid_utf8");
            pending_reasoning.clear();
            return;
        }
        if (clen > 0) {
            std::string safe = pending_reasoning.substr(0, clen);
            pending_reasoning.erase(0, clen);
            st.reasoning += safe;
            if (on_piece) on_piece(safe, true);
        }
    };

    auto emit_content_text = [&](const std::string& piece) {
        if (piece.empty() || !st.error_code.empty() || stopped()) return;
        pending_content_utf8 += piece;
        bool invalid = false;
        size_t complete = utf8_complete_prefix_len(pending_content_utf8, &invalid);
        if (invalid) {
            mark_generation_error(st, "invalid_utf8");
            pending_content_utf8.clear();
            return;
        }
        std::string safe_piece = pending_content_utf8.substr(0, complete);
        pending_content_utf8.erase(0, complete);
        if (safe_piece.empty()) return;
        if (in_dsml) {
            dsml_raw += safe_piece;
            return;
        }
        pending_content += safe_piece;
        size_t dp = find_dsml_open(pending_content);
        size_t stop_at = std::string::npos;
        for (const auto& stop : stop_seqs) {
            if (!stop.empty()) stop_at = std::min(stop_at, pending_content.find(stop));
        }
        if (stop_at != std::string::npos && (dp == std::string::npos || stop_at < dp)) {
            std::string before = pending_content.substr(0, stop_at);
            st.content += before;
            if (on_piece && !before.empty()) on_piece(before, false);
            pending_content.clear();
            requested_stop = true;
            return;
        }
        if (dp != std::string::npos) {
            if (dp > 0) {
                std::string before = pending_content.substr(0, dp);
                bool has_non_ws = !st.content.empty();
                if (!has_non_ws) {
                    for (unsigned char ch : before) {
                        if (ch != ' ' && ch != '\t' && ch != '\r' && ch != '\n') { has_non_ws = true; break; }
                    }
                }
                if (has_non_ws) {
                    st.content += before;
                    if (on_piece) on_piece(before, false);
                }
            }
            dsml_raw = pending_content.substr(dp);
            pending_content.clear();
            in_dsml = true;
            return;
        }
        if (st.content.empty()) {
            bool all_ws = true;
            for (unsigned char ch : pending_content) {
                if (ch != ' ' && ch != '\t' && ch != '\r' && ch != '\n') { all_ws = false; break; }
            }
            if (all_ws) return;
        }
        size_t hold = partial_dsml_open_suffix(pending_content);
        // A stop sequence may cross arbitrary token or UTF-8 byte boundaries.
        // Keep its undecided suffix out of both the stored and streamed answer.
        for (const auto& stop : stop_seqs) {
            if (stop.empty()) continue;
            size_t n = std::min(pending_content.size(), stop.size() - 1);
            for (; n > hold; --n) {
                if (pending_content.compare(pending_content.size() - n, n, stop, 0, n) == 0) {
                    hold = n;
                    break;
                }
            }
        }
        size_t avail = pending_content.size() - hold;
        if (avail > 0) {
            size_t clen = utf8_complete_prefix_len(pending_content.substr(0, avail));
            if (clen > 0) {
                std::string safe = pending_content.substr(0, clen);
                pending_content.erase(0, clen);
                st.content += safe;
                if (on_piece) on_piece(safe, false);
            }
        }
    };

    auto check_stop = [&]() -> bool {
        if (requested_stop || !st.error_code.empty() || stopped()) return true;
        return in_dsml && find_dsml_close(dsml_raw) != std::string::npos &&
               !parse_dsml_tool_calls(dsml_raw, false).empty();
    };

    std::vector<int32_t> gen_tokens;
    gen_tokens.reserve(std::min<size_t>(size_t(max_tokens) + 16u, 4096u));
    auto detect_repetition_loop = [&]() -> size_t {
        size_t n = gen_tokens.size();
        if (n < 512u) return 0;
        const int32_t* g = gen_tokens.data();
        for (size_t P = 1u; P <= 128u; ++P) {
            size_t need = std::max<size_t>(512u, P * 8u);
            if (n < need) continue;
            bool match = true;
            for (size_t k = 0; k < need - P; ++k) {
                if (g[n - 1u - k] != g[n - 1u - k - P]) { match = false; break; }
            }
            if (match) return P;
        }
        return 0;
    };

    auto emit_tok = [&](int32_t tid) -> bool {
        if (tid == tok.eos_id || !st.error_code.empty() || stopped()) return false;
        st.completion_tokens++;
        push_hist(tid);
        gen_tokens.push_back(tid);
        if (tid == tok.think_end_id || tid == tok.think_start_id) {
            if (tid == tok.think_end_id) {
                flush_reasoning();
                in_think = false;
                regime_reset_req = true;
            } else in_think = true;
            if (!st.error_code.empty()) return false;
            if (st.completion_tokens >= max_tokens) { st.finish_reason = "length"; return false; }
            return true;
        }
        std::string piece = tok.decode_token(tid);
        if (!piece.empty()) {
            if (in_think) {
                emit_reasoning_text(piece);
            } else {
                emit_content_text(piece);
            }
        }
        if (check_stop()) return false;
        if ((gen_tokens.size() & 31u) == 0u) {
            size_t loop_p = detect_repetition_loop();
            if (loop_p > 0) {
                std::printf("[loop-break] period=%zu gen=%d in_think=%d in_dsml=%d\n",
                            loop_p, st.completion_tokens, int(in_think), int(in_dsml));
                std::fflush(stdout);
                loop_broken = true;
                mark_generation_error(st, "generation_loop");
                return false;
            }
        }
        if (st.completion_tokens >= max_tokens) {
            st.finish_reason = "length";
            return false;
        }
        return true;
    };

    auto td0 = std::chrono::steady_clock::now();
    bool keep_going = emit_tok(next_tok);

    // 2. V12.1 Dynamic Speculative Acceptance + Online Latency + Adaptive Copy-MTP Loop
    uint32_t pending_mh_cnt = 0;
    uint32_t pending_mh_base = pos;
    double cal_conf_sum[11] = {}; uint32_t cal_seen[11] = {}, cal_acc[11] = {};
    uint64_t sum_m_ver = 0, cnt_ver = 0;

    // Auto-select zero-quantization ASCII+Special shortlist unless prompt has >5% non-ASCII tokens!
    bool use_shortlist = (eng.shortlist_size > 0u && !eng.in_shortlist.empty());
    if (use_shortlist) {
        size_t oos = 0;
        for (int32_t tid : prompt_ids) {
            if (tid < 0 || tid >= 129280 || !eng.in_shortlist[size_t(tid)]) ++oos;
        }
        if (oos * 20u > prompt_ids.size()) use_shortlist = false;
    }
    int oos_gen_cnt = 0;

    // A. Online affine GPU latency model: T_fwd(M) = lat_a + lat_b * (M - 1)
    double lat_a = 25.2 + std::min(8.0, double(pos) * 0.00014);
    double lat_b = 4.5;
    double ema_draft_ms = use_shortlist ? 3.5 : 4.9;
    double obs_fwd_sum[13] = {}; uint32_t obs_fwd_cnt[13] = {};
    double obs_draft_sum = 0.0; uint32_t obs_draft_cnt = 0;
    auto pred_fwd = [&](int M) -> double { return lat_a + lat_b * double(M - 1); };
    auto update_lat = [&](int M, double ms) {
        if (ms > 10.0 && ms < 150.0) {
            if (M >= 1 && M <= 12) { obs_fwd_sum[M] += ms; obs_fwd_cnt[M]++; }
            double err = std::clamp(ms - pred_fwd(M), -12.0, 12.0);
            lat_a = std::clamp(lat_a + 0.12 * err, 18.0, 55.0);
            if (M > 1) lat_b = std::clamp(lat_b + 0.03 * err * double(M - 1) / 3.0, 2.5, 9.0);
        }
    };

    // B. Online Bayesian/EMA per-slot DSpark confidence calibration (k=0..10, dynamic B=5/7/9/11!)
    static constexpr float PRIOR_MULT[11] = {0.95f, 1.04f, 1.10f, 1.12f, 1.12f, 0.90f, 0.85f, 0.78f, 0.72f, 0.65f, 0.60f};
    float ema_cal_conf[11], ema_cal_acc[11];
    auto reset_cal = [&](float weight) {
        for (int k = 0; k < 11; ++k) {
            ema_cal_conf[k] = weight * 0.72f;
            ema_cal_acc[k]  = weight * 0.72f * PRIOR_MULT[k];
        }
    };
    reset_cal(5.0f);
    int prev_mtp_accepted = 0;
    int b7_probes = 0, b9_probes = 0, b11_probes = 0;

    // C. Online per-order Prompt/Self-Copy acceptance EMA (0=3-gram, 1=4-gram, 2=5-gram+)
    float copy_p_ema[3] = {0.58f, 0.78f, 0.90f};
    uint32_t copy_seen_ord[3] = {}, copy_hit_ord[3] = {};
    float ema_mtp_rate = 0.056f; // rolling tok/ms of MTP cycles (for copy-vs-MTP & circuit breaker)
    int low_mtp_streak = 0;
    int mtp_skip_rem = 0;
    // V15: Online calibration for 1-level tree leaves: [0]=MTP rank-2, [1]=MTP rank-3, [2]=Prompt bigram
    float alt_cal_num[3] = {0.85f * 4.0f, 0.75f * 4.0f, 0.20f * 4.0f};
    float alt_cal_den[3] = {4.0f, 4.0f, 4.0f};
    uint32_t tree_tries = 0, tree_hits = 0, tree_bg_hits = 0;

    while (keep_going && st.completion_tokens < max_tokens && pos + 14 < eng.cfg.max_seq_len) {
        if (stopped()) return st;
        if (regime_reset_req) {
            // Soft-reset prose calibration when transitioning </think> -> answer/code!
            reset_cal(3.0f);
            b7_probes = 0; b9_probes = 0; b11_probes = 0;
            low_mtp_streak = 0;
            mtp_skip_rem = 0;
            regime_reset_req = false;
        }
        if (use_mtp && st.completion_tokens + 2 <= max_tokens) {
            int32_t drafts[11];
            int n_draft = 0;
            int mtp_n = 0;
            int copy_order = 0; // 3, 4, or 5 when copy tokens are present
            int copy_start = 0; // index in drafts[] where copy tokens begin
            float last_conf[11] = {};
            bool used_copy_only = false;

            // A. Dynamic 5-gram / 4-gram / 3-gram Prompt/Self-Copy Drafter (0.00ms draft!)
            if (history.size() >= 3) {
                size_t hn = history.size();
                int want = std::min(11, max_tokens - st.completion_tokens - 1);
                int32_t tm1 = (hn >= 4) ? history[hn-4] : -1;
                int32_t tm2 = (hn >= 5) ? history[hn-5] : -1;
                int32_t copy_buf[11];
                int ord = 0;
                int cn = lookup_copy(history[hn-3], history[hn-2], history[hn-1], want, copy_buf, tm1, tm2, &ord);
                if (cn >= 2 && ord >= 3) {
                    int oi = std::min(ord - 3, 2);
                    float pc = copy_p_ema[oi];
                    // Pick optimal copy length L in 1..cn maximizing E[tok] / T_fwd(L+1)
                    float best_cr = 1.0f / float(pred_fwd(1));
                    int best_L = 0;
                    float e_tok = 1.0f, c_prob = 1.0f;
                    for (int L = 1; L <= cn; ++L) {
                        c_prob *= pc;
                        e_tok += c_prob;
                        float r = e_tok / float(pred_fwd(L + 1));
                        if (r > best_cr) { best_cr = r; best_L = L; }
                    }
                    // Bypass MTP only when pure copy beats (or matches on 4/5-gram) rolling MTP throughput!
                    float gate = (ord >= 4) ? 0.90f : 1.02f;
                    if (best_L >= 2 && best_cr >= gate * ema_mtp_rate) {
                        for (int k = 0; k < best_L; ++k) drafts[k] = copy_buf[k];
                        n_draft = best_L;
                        used_copy_only = true;
                        copy_order = ord;
                        copy_start = 0;
                    }
                }
            }

            // B. Single-CB 3-layer DSpark MTP + V15 Bayesian Tree (K, n_alt) Optimizer!
            double draft_ms = 0.0;
            bool ran_mtp = false;
            int n_alt = 0;
            int32_t tree_alts[2] = {-1, -1};
            float tree_alt_rawp[2] = {0.0f, 0.0f};
            int tree_alt_src[2] = {0, 0};
            if (n_draft == 0 && eng.has_mtp && mtp_kv_valid && mtp_skip_rem == 0) {
                int32_t mtp_d[11];
                float conf[11] = {0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.5f, 0.5f, 0.45f, 0.45f, 0.4f, 0.4f};
                int32_t alt_d[2] = {-1, -1};
                float alt_p[2] = {0.0f, 0.0f};
                // V12 Dynamic 4-tier prefix-masked B=5/7/9/11 ladder (zero regression on lower tiers!)
                int rem_gen = max_tokens - st.completion_tokens - 1;
                float m5_est = std::clamp(ema_cal_acc[5] / std::max(ema_cal_conf[5], 1e-3f), 0.15f, 1.25f);
                float m7_est = std::clamp(ema_cal_acc[7] / std::max(ema_cal_conf[7], 1e-3f), 0.15f, 1.25f);
                float m9_est = std::clamp(ema_cal_acc[9] / std::max(ema_cal_conf[9], 1e-3f), 0.15f, 1.25f);
                uint32_t B_use = 5u;
                if (rem_gen >= 6 && prev_mtp_accepted >= 3 && (b7_probes < 6 || m5_est > 0.55f)) {
                    B_use = 7u; b7_probes++;
                    if (rem_gen >= 8 && prev_mtp_accepted >= 5 && (b9_probes < 6 || m7_est > 0.50f)) {
                        B_use = 9u; b9_probes++;
                        if (rem_gen >= 10 && prev_mtp_accepted >= 7 && (b11_probes < 6 || m9_est > 0.45f)) {
                            B_use = 11u; b11_probes++;
                        }
                    }
                }
                if (stopped()) return st;
                eng.draft_mtp(next_tok, pos - 1u, pending_mh_cnt, pending_mh_base, mtp_d, conf, &draft_ms, B_use, use_shortlist,
                              greedy ? alt_d : nullptr, greedy ? alt_p : nullptr);
                ran_mtp = true;
                pending_mh_cnt = 0;
                if (draft_ms > 1.0 && draft_ms < 25.0) {
                    ema_draft_ms = 0.85 * ema_draft_ms + 0.15 * draft_ms;
                    obs_draft_sum += draft_ms; obs_draft_cnt++;
                }
                int max_d = std::min(int(B_use), rem_gen);

                // Sunk-cost-correct cycle time: exact draft_ms ALREADY spent for this B_use!
                float T_d = (draft_ms > 1.0 && draft_ms < 25.0) ? float(draft_ms) : float(ema_draft_ms);
                float trunk_exp[12];
                float trunk_cum[12];
                trunk_exp[0] = 1.0f; trunk_cum[0] = 1.0f;
                float p0_cal = 0.9f;
                for (int k = 0; k < max_d; ++k) {
                    float mult = std::clamp(ema_cal_acc[k] / std::max(ema_cal_conf[k], 1e-3f), (k >= 5 ? 0.10f : 0.60f), 1.25f);
                    float pk = std::clamp(conf[k] * mult, 0.02f, 0.98f);
                    if (k == 0) p0_cal = pk;
                    trunk_cum[k + 1] = trunk_cum[k] * pk;
                    trunk_exp[k + 1] = trunk_exp[k] + trunk_cum[k + 1];
                }

                // 1. Evaluate linear trunk (n_alt = 0, M = k + 2 <= 12)
                int keep_d = 0;
                int best_n_alt = 0;
                float best_rate = 1.0f / (T_d + float(pred_fwd(1)));
                float best_exp = 1.0f, best_cum = 1.0f;
                for (int k = 0; k < max_d; ++k) {
                    float rate = trunk_exp[k + 1] / (T_d + float(pred_fwd(k + 2)));
                    if (rate > best_rate) {
                        best_rate = rate;
                        keep_d = k + 1;
                        best_n_alt = 0;
                        best_exp = trunk_exp[k + 1];
                        best_cum = trunk_cum[k + 1];
                    }
                }

                // 2. V15: Evaluate 1-level tree leaves (alt0, alt1 at pos+1, M <= 7) when greedy!
                if (greedy && max_d >= 1 && rem_gen >= 2) {
                    int cand_cnt = 0;
                    int32_t cand_tok[2] = {-1, -1};
                    float cand_rawp[2] = {0.0f, 0.0f};
                    int cand_src[2] = {0, 0};
                    auto try_push_cand = [&](int32_t tk, float rp, int src) {
                        if (cand_cnt >= 2 || tk < 0 || tk >= 129280 || tk == mtp_d[0]) return;
                        if (cand_cnt == 1 && tk == cand_tok[0]) return;
                        cand_tok[cand_cnt] = tk;
                        cand_rawp[cand_cnt] = rp;
                        cand_src[cand_cnt] = src;
                        cand_cnt++;
                    };
                    try_push_cand(alt_d[0], alt_p[0], 0);
                    try_push_cand(alt_d[1], alt_p[1], 1);
                    if (history.size() >= 2 && p0_cal < 0.78f) {
                        int32_t bg = lookup_bigram(history[history.size() - 2], history[history.size() - 1]);
                        if (bg >= 0 && bg < 129280 && bg != mtp_d[0]) {
                            if (cand_cnt < 2) {
                                try_push_cand(bg, 0.20f, 2);
                            } else if (cand_rawp[1] < 0.08f && bg != cand_tok[0]) {
                                cand_tok[1] = bg; cand_rawp[1] = 0.20f; cand_src[1] = 2;
                            }
                        }
                    }
                    if (cand_cnt >= 1) {
                        float miss0 = std::max(0.0f, 1.0f - p0_cal);
                        float p_eff[2] = {0.0f, 0.0f};
                        for (int a = 0; a < cand_cnt; ++a) {
                            int src = cand_src[a];
                            float cal = alt_cal_num[src] / std::max(alt_cal_den[src], 1e-3f);
                            float raw_est = (src == 2)
                                ? std::clamp(cal, 0.02f, 0.45f)
                                : std::clamp(cand_rawp[a] * std::clamp(cal, 0.25f, 1.35f), 0.005f, 0.45f);
                            p_eff[a] = raw_est;
                        }
                        p_eff[0] = std::min(p_eff[0], 0.80f * miss0);
                        p_eff[1] = std::min(p_eff[1], std::max(0.0f, 0.92f * miss0 - p_eff[0]));

                        for (int na = 1; na <= cand_cnt; ++na) {
                            float e_alt = (na == 1) ? p_eff[0] : (p_eff[0] + p_eff[1]);
                            if (e_alt < 0.04f) continue;
                            int max_k_tree = std::min(max_d, 6 - na); // M = 1 + k + na <= 7!
                            for (int k = 1; k <= max_k_tree; ++k) {
                                int m_tot = 1 + k + na;
                                float e_tot = trunk_exp[k] + e_alt;
                                float t_tot = T_d + float(pred_fwd(m_tot)) + 0.15f * e_alt;
                                float rate = e_tot / t_tot;
                                if (rate > best_rate) {
                                    best_rate = rate;
                                    keep_d = k;
                                    best_n_alt = na;
                                    best_exp = trunk_exp[k];
                                    best_cum = trunk_cum[k];
                                }
                            }
                        }
                        if (best_n_alt > 0) {
                            n_alt = best_n_alt;
                            for (int a = 0; a < n_alt; ++a) {
                                tree_alts[a] = cand_tok[a];
                                tree_alt_rawp[a] = cand_rawp[a];
                                tree_alt_src[a] = cand_src[a];
                            }
                        }
                    }
                }

                for (int k = 0; k < keep_d; ++k) { drafts[k] = mtp_d[k]; last_conf[k] = conf[k]; }
                n_draft = keep_d;
                mtp_n = keep_d;

                // Dynamic copy extension after MTP drafts: append ONLY while marginal tok/s improves (up to M=12, skipped if tree leaves active)!
                if (n_alt == 0 && n_draft >= 1 && n_draft < 11 && history.size() >= 3) {
                    int want_ext = std::min(11 - n_draft, max_tokens - st.completion_tokens - 1 - n_draft);
                    if (want_ext > 0) {
                        auto get_tail = [&](int back) -> int32_t {
                            if (back < n_draft) return drafts[n_draft - 1 - back];
                            size_t hb = size_t(back - n_draft);
                            return (hb < history.size()) ? history[history.size() - 1 - hb] : -1;
                        };
                        int32_t ext_buf[11];
                        int ext_ord = 0;
                        int ext = lookup_copy(get_tail(2), get_tail(1), get_tail(0), want_ext, ext_buf,
                                              get_tail(3), get_tail(4), &ext_ord);
                        if (ext >= 1 && ext_ord >= 3) {
                            float pe = copy_p_ema[std::min(ext_ord - 3, 2)];
                            float cur_exp = best_exp, cur_cum = best_cum;
                            float cur_rate = best_rate;
                            int best_ext = 0;
                            for (int e = 1; e <= ext; ++e) {
                                cur_cum *= pe;
                                cur_exp += cur_cum;
                                float r = cur_exp / (T_d + float(pred_fwd(n_draft + e + 1)));
                                if (r > cur_rate) { cur_rate = r; best_ext = e; }
                            }
                            if (best_ext > 0) {
                                copy_start = n_draft;
                                copy_order = ext_ord;
                                for (int e = 0; e < best_ext; ++e) drafts[n_draft + e] = ext_buf[e];
                                n_draft += best_ext;
                            }
                        }
                    }
                }
            } else if (n_draft == 0 && mtp_skip_rem > 0) {
                mtp_skip_rem--;
            }

            if (n_draft > 0) {
                uint32_t M_trunk = uint32_t(n_draft + 1); // 2..12
                uint32_t M_ver = M_trunk + uint32_t(n_alt);
                sum_m_ver += M_ver; cnt_ver++;
                int32_t verify_in[12];
                verify_in[0] = next_tok;
                for (int k = 0; k < n_draft; ++k) verify_in[k + 1] = drafts[k];
                for (int a = 0; a < n_alt; ++a) verify_in[M_trunk + a] = tree_alts[a];

                uint32_t pos_before = pos;
                bool seed_copy_mtp = (used_copy_only && eng.has_mtp);
                double fwd_ms = 0.0;
                // Fused bf16_head_fast_argmax_m2..m12 when greedy (+ V15 1-level tree mode when n_alt > 0)!
                if (stopped()) return st;
                eng.forward(verify_in, M_ver, pos_before, true, seed_copy_mtp, &fwd_ms, greedy, -1, nullptr, 0, 0,
                            (n_alt > 0 ? M_trunk : 0u));
                update_lat(int(M_ver), fwd_ms);
                const int32_t* argmax_preds = (const int32_t*)[eng.b_argmax contents];

                if (used_copy_only) st.copy_cycles++; else st.mtp_cycles++;

                int accepted = 0;
                bool cont = true;
                bool all_ok = true;
                for (int k = 0; k < n_draft; ++k) {
                    int32_t target_tok = greedy ? argmax_preds[k] : eng.sample_logits(uint32_t(k), temperature, top_p, rng);
                    bool hit = (target_tok == drafts[k]);
                    if (k == 0 && n_alt > 0) {
                        tree_tries++;
                        constexpr float AG = 0.92f;
                        for (int a = 0; a < n_alt; ++a) {
                            int src = tree_alt_src[a];
                            bool ahit = (target_tok == tree_alts[a]);
                            if (src == 2) {
                                alt_cal_num[2] = AG * alt_cal_num[2] + (1.0f - AG) * 0.20f + (ahit ? 1.0f : 0.0f);
                                alt_cal_den[2] = AG * alt_cal_den[2] + (1.0f - AG) * 1.0f + 1.0f;
                            } else {
                                float prior = (src == 0) ? 0.85f : 0.75f;
                                alt_cal_num[src] = AG * alt_cal_num[src] + (1.0f - AG) * 0.20f * prior + (ahit ? 1.0f : 0.0f);
                                alt_cal_den[src] = AG * alt_cal_den[src] + (1.0f - AG) * 0.20f + tree_alt_rawp[a];
                            }
                        }
                    }
                    if (!used_copy_only && k < mtp_n) {
                        cal_conf_sum[k] += last_conf[k];
                        cal_seen[k]++;
                        if (hit) cal_acc[k]++;
                        // Online decayed Bayesian calibration update
                        constexpr float GAMMA = 0.92f;
                        ema_cal_conf[k] = GAMMA * ema_cal_conf[k] + (1.0f - GAMMA) * 0.72f + last_conf[k];
                        ema_cal_acc[k]  = GAMMA * ema_cal_acc[k]  + (1.0f - GAMMA) * 0.72f * PRIOR_MULT[k] + (hit ? 1.0f : 0.0f);
                    } else if (copy_order >= 3 && k >= copy_start) {
                        int oi = std::min(copy_order - 3, 2);
                        copy_seen_ord[oi]++;
                        if (hit) copy_hit_ord[oi]++;
                        copy_p_ema[oi] = std::clamp(0.85f * copy_p_ema[oi] + 0.15f * (hit ? 1.0f : 0.0f), 0.15f, 0.96f);
                    }
                    if (use_shortlist && target_tok >= 0 && target_tok < 129280 && !eng.in_shortlist[size_t(target_tok)]) {
                        if (++oos_gen_cnt >= 4) use_shortlist = false;
                    }
                    if (hit) {
                        accepted++;
                        if (used_copy_only) st.copy_accepted++; else st.mtp_accepted++;
                        if (!emit_tok(drafts[k])) { cont = false; all_ok = false; break; }
                    } else {
                        int hit_alt = -1;
                        if (k == 0 && n_alt > 0) {
                            for (int a = 0; a < n_alt; ++a) {
                                if (target_tok == tree_alts[a]) { hit_alt = a; break; }
                            }
                        }
                        if (hit_alt >= 0) {
                            // V15 100% lossless Tree Leaf Hit! Commit alt KV + emit BOTH alt AND its verified next token!
                            tree_hits++;
                            if (tree_alt_src[hit_alt] == 2) tree_bg_hits++;
                            st.mtp_accepted++;
                            eng.commit_tree_alt(uint32_t(hit_alt), target_tok, pos_before + 1u, M_trunk);
                            if (!emit_tok(target_tok)) {
                                cont = false;
                                pos = pos_before + 1u;
                            } else {
                                int32_t leaf_next = argmax_preds[M_trunk + uint32_t(hit_alt)];
                                next_tok = leaf_next;
                                if (use_shortlist && leaf_next >= 0 && leaf_next < 129280 && !eng.in_shortlist[size_t(leaf_next)]) {
                                    if (++oos_gen_cnt >= 4) use_shortlist = false;
                                }
                                if (!emit_tok(next_tok)) cont = false;
                                pos = pos_before + 2u;
                                accepted = 1;
                            }
                        } else {
                            next_tok = target_tok;
                            if (!emit_tok(next_tok)) cont = false;
                            pos = pos_before + uint32_t(accepted + 1);
                            eng.rollback_r2_tail(uint32_t(accepted), (pos & 1u) != 0u);
                        }
                        all_ok = false;
                        break;
                    }
                }
                if (all_ok && cont) {
                    int32_t bonus = greedy ? argmax_preds[n_draft] : eng.sample_logits(uint32_t(n_draft), temperature, top_p, rng);
                    next_tok = bonus;
                    if (!emit_tok(next_tok)) cont = false;
                    pos = pos_before + M_trunk;
                }
                // Update rolling MTP throughput & high-entropy circuit breaker
                if (ran_mtp) prev_mtp_accepted = accepted;
                if (ran_mtp && fwd_ms > 10.0 && fwd_ms < 150.0) {
                    float step_rate = float(accepted + 1) / float(draft_ms + fwd_ms);
                    ema_mtp_rate = 0.85f * ema_mtp_rate + 0.15f * step_rate;
                    float m1_rate = 1.0f / float(lat_a);
                    if (ema_mtp_rate < 0.94f * m1_rate) {
                        if (++low_mtp_streak >= 5) { mtp_skip_rem = 5; low_mtp_streak = 0; }
                    } else {
                        low_mtp_streak = 0;
                    }
                }
                if (seed_copy_mtp) {
                    pending_mh_cnt = 0;
                } else {
                    pending_mh_cnt = pos - pos_before;
                    pending_mh_base = pos_before;
                }
                if (!cont) break;
                continue;
            }
        }

        // Fast bare-metal M=1 decode step (fused fast argmax when greedy!)
        uint32_t pos_before = pos;
        double m1_ms = 0.0;
        if (stopped()) return st;
        next_tok = eng.forward(&next_tok, 1, pos_before, false, (use_mtp && eng.has_mtp), &m1_ms, greedy);
        update_lat(1, m1_ms);
        if (!greedy) next_tok = eng.sample_logits(0, temperature, top_p, rng);
        pos += 1;
        st.m1_steps++;
        pending_mh_cnt = 0; // already seeded mtp_kv_caches in forward()!
        if (!emit_tok(next_tok)) break;
    }

    if (stopped()) return st;
    // Flush only valid UTF-8. Invalid model output is an explicit failed
    // inference request, even when earlier valid prose was already streamed.
    flush_reasoning();
    if (!pending_content_utf8.empty()) mark_generation_error(st, "invalid_utf8");
    if (!in_dsml && (pending_content.find("<｜DSML") != std::string::npos ||
                     pending_content.find("<|DSML") != std::string::npos)) {
        if (st.finish_reason != "length") mark_generation_error(st, "inference_tool_protocol_error");
        pending_content.clear();
    }
    if (st.error_code.empty() && !in_dsml && !pending_content.empty()) {
        st.content += pending_content;
        if (on_piece) on_piece(pending_content, false);
        pending_content.clear();
    }
    if (!in_dsml && st.tool_calls.empty()) {
        size_t dp = find_dsml_open(st.reasoning);
        if (dp != std::string::npos) {
            dsml_raw = st.reasoning.substr(dp);
            st.reasoning.resize(dp);
            in_dsml = true;
        }
    }
    if (in_dsml && st.error_code.empty()) {
        st.tool_calls = parse_dsml_tool_calls(dsml_raw);
        if (!st.tool_calls.empty()) st.finish_reason = "tool_calls";
        else if (st.finish_reason != "length") mark_generation_error(st, "inference_tool_protocol_error");
    }
    if (!st.error_code.empty()) st.tool_calls.clear();

    if (stopped()) return st;
    // Save end-of-generation snapshot so next turn reuses BOTH prompt AND assistant response!
    // Never cache a degenerate repetition-loop tail into the KV pool.
    if (use_prefix_cache && !st.cancelled && st.error_code.empty() && !loop_broken && history.size() == size_t(pos) && pos > prompt_ids.size()) {
        eng.save_kv_snapshot(history, pos, mtp_kv_valid, false, img_sigs_ptr);
    }

    st.decode_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();
    if (cnt_ver >= 10) {
        std::printf("[cal] avgM=%.2f lat=(%.1f+%.1f*(M-1),d=%.1f) | ",
                    double(sum_m_ver) / double(cnt_ver), lat_a, lat_b,
                    obs_draft_cnt ? (obs_draft_sum / obs_draft_cnt) : ema_draft_ms);
        for (int k = 0; k < 11; ++k) {
            if (cal_seen[k] > 0)
                std::printf("k%d:c=%.2f/a=%.2f(m=%.2f,n=%u) ", k, cal_conf_sum[k]/cal_seen[k], double(cal_acc[k])/cal_seen[k],
                            std::clamp(ema_cal_acc[k]/std::max(ema_cal_conf[k],1e-3f), (k >= 5 ? 0.10f : 0.60f), 1.25f), cal_seen[k]);
        }
        std::printf("sl=%d ", int(use_shortlist));
        if (tree_tries > 0) std::printf("tree=%u/%u(bg=%u) ", tree_hits, tree_tries, tree_bg_hits);
        if (copy_seen_ord[0] + copy_seen_ord[1] + copy_seen_ord[2] > 0)
            std::printf("| cp3=%.2f(%u) cp4=%.2f(%u) cp5=%.2f(%u) ",
                        copy_p_ema[0], copy_seen_ord[0], copy_p_ema[1], copy_seen_ord[1], copy_p_ema[2], copy_seen_ord[2]);
        std::printf("| fwd:");
        for (int m = 1; m <= 12; ++m) if (obs_fwd_cnt[m] > 0) std::printf(" M%d=%.1f(%u)", m, obs_fwd_sum[m]/obs_fwd_cnt[m], obs_fwd_cnt[m]);
        std::printf("\n");
        std::fflush(stdout);
    }
    return st;
}


static std::string canonical_tool_key(const std::string& raw) {
    std::string norm;
    norm.reserve(raw.size());
    bool prev_us = false;
    for (unsigned char ch : raw) {
        if ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9')) {
            norm.push_back((char)std::tolower(ch));
            prev_us = false;
        } else {
            // Treat _, ., /, -, ~, whitespace, and non-ASCII bytes (e.g. 搜索) as separators!
            if (!prev_us && !norm.empty()) norm.push_back('_');
            prev_us = true;
        }
    }
    while (!norm.empty() && norm.back() == '_') norm.pop_back();
    // Collapse accidental duplicate adjacent tokens (e.g. mcp_docs_srv_srv_search -> mcp_docs_srv_search)
    std::vector<std::string> parts;
    size_t i = 0;
    while (i < norm.size()) {
        size_t j = norm.find('_', i);
        if (j == std::string::npos) j = norm.size();
        std::string tok = norm.substr(i, j - i);
        if (!tok.empty() && (parts.empty() || parts.back() != tok)) parts.push_back(std::move(tok));
        i = (j < norm.size()) ? (j + 1) : norm.size();
    }
    std::string out;
    for (size_t k = 0; k < parts.size(); ++k) { if (k) out.push_back('_'); out += parts[k]; }
    return out;
}

static int bounded_edit_distance(const std::string& a, const std::string& b, int max_dist) {
    int n = (int)a.size(), m = (int)b.size();
    if (std::abs(n - m) > max_dist) return max_dist + 1;
    std::vector<int> prev(size_t(m + 1)), cur(size_t(m + 1));
    for (int j = 0; j <= m; ++j) prev[size_t(j)] = j;
    for (int i = 1; i <= n; ++i) {
        cur[0] = i;
        int row_min = cur[0];
        for (int j = 1; j <= m; ++j) {
            int cost = (a[size_t(i - 1)] == b[size_t(j - 1)]) ? 0 : 1;
            int v = std::min({prev[size_t(j)] + 1, cur[size_t(j - 1)] + 1, prev[size_t(j - 1)] + cost});
            cur[size_t(j)] = v;
            if (v < row_min) row_min = v;
        }
        if (row_min > max_dist) return max_dist + 1;
        prev.swap(cur);
    }
    return prev[size_t(m)];
}

static void reconcile_declared_tool_calls(std::vector<ds41::ToolCallItem>& calls, const std::vector<std::string>& declared) {
    if (calls.empty() || declared.empty()) return;
    for (auto& tc : calls) {
        bool exact = false;
        for (const auto& d : declared) { if (d == tc.name) { exact = true; break; } }
        if (exact) continue;
        std::string raw_name = tc.name;
        bool had_ellipsis = false;
        while (raw_name.size() >= 3 && raw_name.compare(raw_name.size() - 3, 3, "...") == 0) {
            raw_name.resize(raw_name.size() - 3);
            had_ellipsis = true;
        }
        std::string ck = canonical_tool_key(raw_name);
        if (ck.empty()) continue;

        // 1. Exact canonical match (handles __ -> _, repeated word tokens like srv_srv, . or /)
        int exact_hits = 0;
        std::string exact_match;
        for (const auto& d : declared) {
            if (canonical_tool_key(d) == ck) { ++exact_hits; exact_match = d; }
        }
        if (exact_hits == 1) { tc.name = exact_match; continue; }

        // 2. Unambiguous prefix match for truncated server-qualified names (e.g. mcp_docs_srv_ -> mcp__docs_srv__search_records)
        if (ck.size() >= 8) {
            int pref_hits = 0;
            std::string pref_match;
            std::string ck_pref = ck + "_";
            for (const auto& d : declared) {
                std::string dk = canonical_tool_key(d);
                if (dk.rfind(ck_pref, 0) == 0) { ++pref_hits; pref_match = d; }
            }
            if (pref_hits == 1) { tc.name = pref_match; continue; }
        }

        // 3. Unambiguous unique MCP action suffix match (e.g. mcp_ocs_srv_search_records -> mcp__docs_srv__search_records)
        {
            int suf_hits = 0;
            std::string suf_match;
            for (const auto& d : declared) {
                if (d.rfind("mcp__", 0) != 0) continue;
                size_t sep = d.find("__", 5);
                if (sep == std::string::npos) continue;
                std::string action = canonical_tool_key(d.substr(sep + 2));
                if (action.size() < 8) continue;
                std::string suf = "_" + action;
                if (ck == action || (ck.size() > suf.size() && ck.compare(ck.size() - suf.size(), suf.size(), suf) == 0)) {
                    ++suf_hits;
                    suf_match = d;
                }
            }
            if (suf_hits == 1) { tc.name = suf_match; continue; }
        }

        // 3b. Unambiguous single-tool MCP server match (e.g. mcp__org_docs_搜索_placeholder / mcp_docs_placeholder / mcp_rg_files_placeholder)
        if (ck.rfind("mcp_", 0) == 0 && ck.size() >= 8) {
            std::vector<std::string> cparts;
            for (size_t i = 0; i < ck.size(); ) {
                size_t j = ck.find('_', i);
                if (j == std::string::npos) j = ck.size();
                if (j > i) cparts.push_back(ck.substr(i, j - i));
                i = (j < ck.size()) ? (j + 1) : ck.size();
            }
            auto has_tok = [&](const std::string& w) -> bool {
                for (const auto& p : cparts) if (p == w) return true;
                return false;
            };
            int srv_hits = 0;
            std::string srv_match;
            for (const auto& d : declared) {
                if (d.rfind("mcp__", 0) != 0) continue;
                size_t sep = d.find("__", 5);
                if (sep == std::string::npos) continue;
                std::string srv = canonical_tool_key(d.substr(5, sep - 5));
                size_t us = srv.find('_');
                std::string short_srv = (us != std::string::npos && srv.size() - us - 1 >= 4) ? srv.substr(us + 1) : srv;
                bool matched_srv = (ck.find("_" + srv + "_") != std::string::npos) ||
                                   (ck.size() > srv.size() + 1 && ck.compare(ck.size() - srv.size() - 1, srv.size() + 1, "_" + srv) == 0) ||
                                   (short_srv.size() >= 4 && has_tok(short_srv));
                if (matched_srv) { ++srv_hits; srv_match = d; }
            }
            if (srv_hits == 1) { tc.name = srv_match; continue; }

            // 3c. Unambiguous trailing action sub-suffix (e.g. mcp_..._search_records -> mcp__org_docs__search_records)
            if (cparts.size() >= 3) {
                std::string tail2 = cparts[cparts.size() - 2] + "_" + cparts[cparts.size() - 1];
                if (tail2.size() >= 8 && cparts.back() != "placeholder") {
                    int t_hits = 0;
                    std::string t_match;
                    std::string tsuf = "_" + tail2;
                    for (const auto& d : declared) {
                        std::string dk = canonical_tool_key(d);
                        if (dk.size() > tsuf.size() && dk.compare(dk.size() - tsuf.size(), tsuf.size(), tsuf) == 0) {
                            ++t_hits; t_match = d;
                        }
                    }
                    if (t_hits == 1) { tc.name = t_match; continue; }
                }
            }
        }

        // 4. Unambiguous bounded edit-distance <= 2 match (handles 1-2 char drops like mcp_ocs_srv_search_...)
        if (ck.size() >= 10) {
            int best_d = 3, second_d = 3;
            std::string best_match;
            for (const auto& d : declared) {
                std::string dk = canonical_tool_key(d);
                int dist = bounded_edit_distance(ck, dk, 2);
                if (had_ellipsis && ck.size() >= 12 && dk.size() > ck.size()) {
                    int pdist = bounded_edit_distance(ck, dk.substr(0, std::min(dk.size(), ck.size() + 2)), 2);
                    int pdist2 = bounded_edit_distance(ck, dk.substr(0, ck.size()), 2);
                    dist = std::min({dist, pdist, pdist2});
                }
                if (dist < best_d) { second_d = best_d; best_d = dist; best_match = d; }
                else if (dist < second_d) { second_d = dist; }
            }
            if (best_d <= 2 && second_d >= best_d + 2) {
                tc.name = best_match;
                continue;
            }
        }
    }
}

static std::string build_tool_calls_json(const std::vector<ds41::ToolCallItem>& tcs, bool for_delta) {
    std::string s = "[";
    for (size_t i = 0; i < tcs.size(); ++i) {
        if (i > 0) s += ",";
        s += "{";
        if (for_delta) s += "\"index\":" + std::to_string(i) + ",";
        s += "\"id\":\"" + json_escape(tcs[i].id) + "\",";
        s += "\"type\":\"function\",";
        s += "\"function\":{\"name\":\"" + json_escape(tcs[i].name) + "\",\"arguments\":\"" + json_escape(tcs[i].arguments_json) + "\"}}";
    }
    s += "]";
    return s;
}

// ============================================================================
// Multimodal Image Span Preparation + 16-entry Encoded Vision Cache + Responses API
// ============================================================================
static uint64_t fnv1a_hash64(const std::string& s) {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : s) {
        h ^= uint64_t(c);
        h *= 1099511628211ULL;
    }
    return h ? h : 1ULL;
}

static bool prepare_multimodal_prompt(
    ds41::DS41Engine& eng,
    const std::vector<int32_t>& raw_ids,
    const std::vector<std::string>& image_urls,
    std::vector<int32_t>& out_ids,
    std::vector<ds41::EncodedImageSpan>& out_spans,
    std::string& err
) {
    out_spans.clear();
    if (image_urls.empty()) {
        out_ids = raw_ids;
        return true;
    }
    if (!eng.vision.enabled) {
        err = "vision tower is not loaded";
        return false;
    }
    struct CachedVisionEntry {
        uint64_t hash = 0;
        std::string url;
        ds41::EncodedImageSpan span;
    };
    static std::vector<CachedVisionEntry> vision_cache;
    constexpr size_t MAX_VISION_CACHE = 24;

    out_ids.clear();
    out_ids.reserve(raw_ids.size() + image_urls.size() * 512);
    size_t img_idx = 0;
    for (int32_t tid : raw_ids) {
        if (tid == 129264 && img_idx < image_urls.size()) {
            const std::string& url = image_urls[img_idx];
            uint64_t h = fnv1a_hash64(url);
            uint32_t start_pos = (uint32_t)out_ids.size();
            ds41::EncodedImageSpan span;
            bool hit = false;
            for (size_t ci = 0; ci < vision_cache.size(); ++ci) {
                if (vision_cache[ci].hash == h && vision_cache[ci].url == url) {
                    span = vision_cache[ci].span;
                    span.start_pos = start_pos;
                    span.content_hash = h;
                    if (ci + 1 < vision_cache.size()) {
                        auto tmp = std::move(vision_cache[ci]);
                        vision_cache.erase(vision_cache.begin() + (ptrdiff_t)ci);
                        vision_cache.push_back(std::move(tmp));
                    }
                    hit = true;
                    break;
                }
            }
            if (!hit) {
                ds41::PreprocessedImage pre;
                if (!ds41::VisionEncoder::decode_url_to_patches(url, pre, err)) {
                    return false;
                }
                if (!eng.vision.encode_image_span(eng.mtl, pre, start_pos, span)) {
                    err = "vision encode failed";
                    return false;
                }
                span.content_hash = h;
                if (vision_cache.size() >= MAX_VISION_CACHE) {
                    vision_cache.erase(vision_cache.begin());
                }
                vision_cache.push_back(CachedVisionEntry{h, url, span});
            }
            for (uint32_t k = 0; k < span.n_tokens; ++k) out_ids.push_back(129264);
            out_spans.push_back(std::move(span));
            ++img_idx;
        } else {
            out_ids.push_back(tid);
        }
    }
    return true;
}

struct StoredResponseState {
    std::string id;
    std::vector<ds41::ChatMessage> messages;
    std::vector<std::string> image_urls;
};

static ChatReq parse_responses_req(
    const std::string& body,
    const std::vector<StoredResponseState>& history_store,
    std::string& out_prev_id
) {
    ChatReq req;
    out_prev_id.clear();
    JsonVal root;
    JsonParser p{body, 0};
    if (!p.parse_val(root) || root.type != JsonVal::JOBJ) return req;

    if (const auto* v = root.get("model")) if (v->type == JsonVal::JSTR && !v->str.empty()) req.model = v->str;
    if (const auto* v = root.get("max_output_tokens")) if (v->type == JsonVal::JNUM && v->num > 0) req.max_tokens = std::max(1, (int)v->num);
    if (const auto* v = root.get("max_tokens")) if (v->type == JsonVal::JNUM && v->num > 0) req.max_tokens = std::max(1, (int)v->num);
    if (const auto* v = root.get("temperature")) if (v->type == JsonVal::JNUM) req.temperature = (float)v->num;
    if (const auto* v = root.get("top_p")) if (v->type == JsonVal::JNUM) req.top_p = (float)v->num;
    if (const auto* v = root.get("stream")) if (v->type == JsonVal::JBOOL) req.stream = v->b;
    if (const auto* v = root.get("enable_thinking")) if (v->type == JsonVal::JBOOL) req.thinking = v->b;
    if (const auto* v = root.get("thinking")) if (v->type == JsonVal::JBOOL) req.thinking = v->b;
    if (const auto* r = root.get("reasoning")) {
        if (r->type == JsonVal::JOBJ) {
            if (const auto* ef = r->get("effort")) {
                std::string es = ef->str_or();
                if (es == "none" || es == "off") req.thinking = false;
                else if (es == "low") req.reasoning_effort = 50;
                else if (es == "medium" || es == "high") req.reasoning_effort = 75;
                else if (es == "max") req.reasoning_effort = 100;
            }
        }
    }
    if (const auto* v = root.get("stop")) {
        if (v->type == JsonVal::JSTR && !v->str.empty()) req.stop_seqs.push_back(v->str);
        else if (v->type == JsonVal::JARR) {
            for (const auto& sv : v->arr) if (sv.type == JsonVal::JSTR && !sv.str.empty()) req.stop_seqs.push_back(sv.str);
        }
    }
    if (const auto* pid = root.get("previous_response_id")) {
        if (pid->type == JsonVal::JSTR && !pid->str.empty()) {
            out_prev_id = pid->str;
            for (const auto& st : history_store) {
                if (st.id == out_prev_id) {
                    req.messages = st.messages;
                    req.image_urls = st.image_urls;
                    break;
                }
            }
        }
    }
    if (const auto* inst = root.get("instructions")) {
        if (inst->type == JsonVal::JSTR && !inst->str.empty()) {
            bool has_sys = (!req.messages.empty() && req.messages[0].role == "system");
            if (has_sys) req.messages[0].content = inst->str;
            else req.messages.insert(req.messages.begin(), ds41::ChatMessage{"system", inst->str, "", "", {}});
        }
    }
    if (const auto* tools = root.get("tools")) {
        if (tools->type == JsonVal::JARR) {
            for (const auto& t : tools->arr) {
                if (t.type != JsonVal::JOBJ) continue;
                if (const auto* fn = t.get("function")) {
                    if (fn->type == JsonVal::JOBJ) req.tool_schemas_json.push_back(fn->dump());
                } else if (t.get("type") && t.get("type")->str_or() == "function" && t.get("name")) {
                    std::string tj = "{\"name\":\"" + json_escape(t.get("name")->str_or()) + "\"";
                    if (const auto* d = t.get("description")) tj += ",\"description\":\"" + json_escape(d->str_or()) + "\"";
                    if (const auto* pr = t.get("parameters")) tj += ",\"parameters\":" + pr->dump();
                    tj += "}";
                    req.tool_schemas_json.push_back(std::move(tj));
                }
            }
        }
    }
    if (const auto* inp = root.get("input")) {
        if (inp->type == JsonVal::JSTR) {
            req.messages.push_back(ds41::ChatMessage{"user", inp->str, "", "", {}});
        } else if (inp->type == JsonVal::JARR) {
            for (const auto& item : inp->arr) {
                if (item.type != JsonVal::JOBJ) continue;
                std::string itype = item.get("type") ? item.get("type")->str_or() : "";
                if (itype == "function_call") {
                    ds41::ToolCallItem tc;
                    tc.id = item.get("call_id") ? item.get("call_id")->str_or() : (item.get("id") ? item.get("id")->str_or() : "call_0");
                    tc.name = item.get("name") ? item.get("name")->str_or() : "";
                    if (const auto* ag = item.get("arguments")) tc.arguments_json = (ag->type == JsonVal::JSTR) ? ag->str : ag->dump();
                    if (!tc.name.empty()) {
                        if (!req.messages.empty() && req.messages.back().role == "assistant") {
                            req.messages.back().tool_calls.push_back(std::move(tc));
                        } else {
                            ds41::ChatMessage am; am.role = "assistant"; am.tool_calls.push_back(std::move(tc));
                            req.messages.push_back(std::move(am));
                        }
                    }
                } else if (itype == "function_call_output") {
                    ds41::ChatMessage tm;
                    tm.role = "tool";
                    tm.tool_call_id = item.get("call_id") ? item.get("call_id")->str_or() : "";
                    if (const auto* ov = item.get("output")) tm.content = (ov->type == JsonVal::JSTR) ? ov->str : ov->dump();
                    req.messages.push_back(std::move(tm));
                } else {
                    ds41::ChatMessage cm;
                    std::string role = item.get("role") ? item.get("role")->str_or() : "user";
                    if (role == "developer") role = "system";
                    cm.role = role;
                    cm.content = extract_content_multimodal(item.get("content"), req.image_urls);
                    req.messages.push_back(std::move(cm));
                }
            }
        }
    }
    return req;
}

static std::string build_responses_json(
    const std::string& resp_id, int64_t created_at, const std::string& model, const GenStats& st
) {
    if (!st.error_code.empty()) {
        return "{\"id\":\"" + resp_id + "\",\"object\":\"response\",\"created_at\":" + std::to_string(created_at) +
               ",\"status\":\"failed\",\"model\":\"" + json_escape(model) + "\",\"output\":[],\"error\":" +
               model_output_error_json(st) + "}";
    }
    std::string status = (st.finish_reason == "length") ? "incomplete" : "completed";
    std::string out = "[";
    bool first = true;
    if (!st.reasoning.empty()) {
        out += "{\"id\":\"rs_" + resp_id + "\",\"type\":\"reasoning\",\"status\":\"completed\",\"summary\":[{\"type\":\"summary_text\",\"text\":\"" + json_escape(st.reasoning) + "\"}]}";
        first = false;
    }
    if (!st.content.empty() || st.tool_calls.empty()) {
        if (!first) out += ",";
        out += "{\"id\":\"msg_" + resp_id + "\",\"type\":\"message\",\"status\":\"completed\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"" + json_escape(st.content) + "\",\"annotations\":[]}]}";
        first = false;
    }
    for (size_t i = 0; i < st.tool_calls.size(); ++i) {
        if (!first) out += ",";
        const auto& tc = st.tool_calls[i];
        out += "{\"id\":\"fc_" + resp_id + "_" + std::to_string(i) + "\",\"type\":\"function_call\",\"status\":\"completed\",\"call_id\":\"" + json_escape(tc.id) + "\",\"name\":\"" + json_escape(tc.name) + "\",\"arguments\":\"" + json_escape(tc.arguments_json) + "\"}";
        first = false;
    }
    out += "]";
    char ubuf[512];
    std::snprintf(ubuf, sizeof(ubuf),
        "{\"input_tokens\":%d,\"input_tokens_details\":{\"cached_tokens\":%d},\"output_tokens\":%d,\"total_tokens\":%d}",
        st.prompt_tokens, st.cached_tokens, st.completion_tokens, st.prompt_tokens + st.completion_tokens);
    return "{\"id\":\"" + resp_id + "\",\"object\":\"response\",\"created_at\":" + std::to_string(created_at) +
           ",\"status\":\"" + status + "\",\"model\":\"" + json_escape(model) +
           "\",\"output\":" + out + ",\"output_text\":\"" + json_escape(st.content) +
           "\",\"usage\":" + std::string(ubuf) + "}";
}

static std::atomic<int> g_kv_stop{0};
static void kv_on_stop_signal(int sig) { g_kv_stop.store(sig); }

int main(int argc, char** argv) {
    @autoreleasepool {
        std::signal(SIGPIPE, SIG_IGN);
        ds41::EngineConfig cfg;
        if (const char* env_dir = std::getenv("DS41_MODEL_DIR")) cfg.model_dir = env_dir;
        std::string tokenizer_bin = "tokenizer.bin";
        cfg.max_seq_len = 131072;
        std::string host = "0.0.0.0";
        int port = 18088;
        std::string api_key;
        std::vector<std::string> model_aliases;
        bool bench_mode = false;
        bool use_mtp = true;

        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--help" || a == "-h") {
                std::printf("Usage: ds41-server --model-dir <path> [options]\n"
                            "  --model-dir <path>     Path to DeepSeek-V4.1-Flash FP8/MXFP4 safetensors dir (or $DS41_MODEL_DIR)\n"
                            "  --shader <path>        Metal shader source (default: shaders/ds41.metal)\n"
                            "  --engram-bin <path>    Prebuilt engram tables (default: engram_tables.bin)\n"
                            "  --tokenizer-bin <path> Prebuilt tokenizer binary (default: tokenizer.bin)\n"
                            "  --host <addr>          Bind address (default: 0.0.0.0)\n"
                            "  --port <port>          Listen port (default: 18088)\n"
                            "  --api-key <key>        Optional Bearer API key\n"
                            "  --api-key-file <path>  Read Bearer API key from file\n"
                            "  --model-alias <id>     Extra model ID advertised in /v1/models (repeatable)\n"
                            "  --max-seq-len <N>      Max context length (default: 131072)\n"
                            "  --kv-warm-dir <path>   Warm tier for prefix KV snapshots on a local SSD (default: off)\n"
                            "  --kv-cold-dir <path>   Cold tier for prefix KV snapshots on other storage (default: off)\n"
                            "  --kv-warm-mb <N>       Warm tier cap in MiB (default: 12288)\n"
                            "  --kv-cold-mb <N>       Cold tier cap in MiB, 0 for no cap (default: 0)\n"
                            "  --kv-cold-after-s <N>  Idle seconds before a warm entry moves to cold (default: 14400)\n"
                            "  --num-layers <N>       Override layer count (default: 40)\n"
                            "  --no-mtp               Disable DSpark MTP speculative decoding\n"
                            "  --no-ced               Disable CED prefill skip\n"
                            "  --bench                Run built-in benchmark mode\n");
                return 0;
            }
            if (a == "--model-dir" && i + 1 < argc) cfg.model_dir = argv[++i];
            else if (a == "--shader" && i + 1 < argc) cfg.shader_path = argv[++i];
            else if (a == "--engram-bin" && i + 1 < argc) cfg.engram_bin = argv[++i];
            else if (a == "--tokenizer-bin" && i + 1 < argc) tokenizer_bin = argv[++i];
            else if (a == "--host" && i + 1 < argc) host = argv[++i];
            else if (a == "--port" && i + 1 < argc) port = std::atoi(argv[++i]);
            else if (a == "--api-key" && i + 1 < argc) api_key = argv[++i];
            else if (a == "--api-key-file" && i + 1 < argc) {
                std::ifstream kf(argv[++i]);
                std::getline(kf, api_key);
                while (!api_key.empty() && (api_key.back() == '\r' || api_key.back() == '\n' || api_key.back() == ' ')) api_key.pop_back();
            }
            else if (a == "--num-layers" && i + 1 < argc) cfg.num_layers = std::atoi(argv[++i]);
            else if (a == "--max-seq-len" && i + 1 < argc) cfg.max_seq_len = (uint32_t)std::atoi(argv[++i]);
            else if (a == "--kv-warm-dir" && i + 1 < argc) cfg.kv_warm_dir = argv[++i];
            else if (a == "--kv-cold-dir" && i + 1 < argc) cfg.kv_cold_dir = argv[++i];
            else if (a == "--kv-warm-mb" && i + 1 < argc) cfg.kv_warm_bytes = uint64_t(std::max(0, std::atoi(argv[++i]))) << 20;
            else if (a == "--kv-cold-mb" && i + 1 < argc) cfg.kv_cold_bytes = uint64_t(std::max(0, std::atoi(argv[++i]))) << 20;
            else if (a == "--kv-cold-after-s" && i + 1 < argc) cfg.kv_cold_after_s = uint32_t(std::max(0, std::atoi(argv[++i])));
            else if (a == "--no-mtp") { use_mtp = false; cfg.load_mtp = false; }
            else if (a == "--no-ced") cfg.ced_prefill = false;
            else if (a == "--model-alias" && i + 1 < argc) model_aliases.push_back(argv[++i]);
            else if (a == "--bench") bench_mode = true;
        }
        if (cfg.model_dir.empty()) {
            std::fprintf(stderr, "Error: --model-dir <path> (or DS41_MODEL_DIR) is required.\n");
            return 1;
        }

        ds41::BPETokenizer tok;
        if (!tok.init(tokenizer_bin)) {
            std::fprintf(stderr, "Failed to load tokenizer.bin\n");
            return 1;
        }
        // Build zero-quantization All-ASCII/Code + Special token shortlist for fast MTP draft head!
        {
            std::vector<uint8_t> keep(129280, 0);
            for (uint32_t id = 0; id < tok.vocab_size && id < 128000u; ++id) {
                const std::string& s = tok.id_to_str[id];
                bool ok = !s.empty();
                for (size_t j = 0; j < s.size(); ++j) {
                    unsigned char c = (unsigned char)s[j];
                    if (c < 128u) continue;
                    // Also include Latin-1 / common typography & math symbols (—, –, ’, “, ”, °, ×, →, ≈, ≤, ≥, •, …)
                    if (c == 0xC2u || c == 0xC3u) { if (j + 1 < s.size()) { ++j; continue; } }
                    if (c == 0xE2u && j + 2 < s.size()) {
                        unsigned char c1 = (unsigned char)s[j + 1];
                        if (c1 == 0x80u || c1 == 0x86u || c1 == 0x88u || c1 == 0x89u) { j += 2; continue; }
                    }
                    ok = false; break;
                }
                if (ok) keep[id] = 1;
            }
            for (int32_t sid : {0, 1, 2, tok.bos_id, tok.eos_id, tok.system_id, tok.user_id,
                                tok.assistant_id, tok.think_start_id, tok.think_end_id, tok.dsml_id}) {
                if (sid >= 0 && sid < 129280) keep[size_t(sid)] = 1;
            }
            for (const auto& sp : tok.specials) {
                if (sp.second >= 0 && sp.second < 129280) keep[size_t(sp.second)] = 1;
            }
            cfg.shortlist_ids.clear();
            cfg.shortlist_ids.reserve(74000);
            for (int32_t id = 0; id < 129280; ++id) if (keep[size_t(id)]) cfg.shortlist_ids.push_back(id);
        }
        ds41::DS41Engine eng;
        if (!eng.init(cfg)) {
            std::fprintf(stderr, "Failed to init DS41Engine\n");
            return 1;
        }

        if (bench_mode) {
            std::printf("\n=== FULL BARE-METAL BENCHMARK (layers=%d, mtp=%d, ced=%d, max_seq=%u) ===\n",
                        cfg.num_layers, int(eng.has_mtp && use_mtp), int(cfg.ced_prefill), cfg.max_seq_len);

            auto p_prose = tok.encode_chat({{"user", "Explain Apple Silicon unified memory and Metal threadgroup memory in one short technical paragraph."}}, true);
            auto st1 = run_generate(eng, tok, p_prose, 128, 0.0f, 1.0f, false, false, true, {}, nullptr);
            std::printf("[No-MTP 1-tok] prompt=%d (%.2fs, %.1f tok/s) | gen=%d (%.2fs, %.2f tok/s)\n",
                        st1.prompt_tokens, st1.prefill_s, st1.prompt_tokens / std::max(st1.prefill_s, 1e-6),
                        st1.completion_tokens, st1.decode_s, st1.completion_tokens / std::max(st1.decode_s, 1e-6));
            std::string prev = (st1.reasoning + st1.content).substr(0, 160);
            for (char& c : prev) if (c == '\n') c = ' ';
            std::printf("  sample output: %s\n", prev.c_str());

            if (eng.has_mtp && use_mtp) {
                auto st2 = run_generate(eng, tok, p_prose, 256, 0.0f, 1.0f, true, false, true, {}, nullptr);
                std::printf("[MTP Prose]    prompt=%d (%.2fs) | gen=%d (%.2fs, %.2f tok/s) | cyc=%d (mtp=%d copy=%d m1=%d) avg=%.2f tok/cyc\n",
                            st2.prompt_tokens, st2.prefill_s, st2.completion_tokens, st2.decode_s,
                            st2.completion_tokens / std::max(st2.decode_s, 1e-6),
                            st2.mtp_cycles + st2.copy_cycles + st2.m1_steps, st2.mtp_cycles, st2.copy_cycles, st2.m1_steps,
                            double(st2.completion_tokens) / std::max(1, st2.mtp_cycles + st2.copy_cycles + st2.m1_steps));
                std::string p_prev = (st2.reasoning + st2.content).substr(0, 160);
                for (char& c : p_prev) if (c == '\n') c = ' ';
                std::printf("  prose preview: %s\n", p_prev.c_str());

                std::string code_prompt =
                    "Refactor the following C++20 Metal compute buffer pool to add thread-safe LRU eviction and alignment to 16384 bytes:\n\n"
                    "```cpp\n"
                    "#pragma once\n#include <Metal/Metal.h>\n#include <unordered_map>\n#include <vector>\n#include <cstdint>\n\n"
                    "class MetalBufferPool {\npublic:\n"
                    "    explicit MetalBufferPool(id<MTLDevice> dev, size_t max_bytes) : dev_(dev), max_bytes_(max_bytes) {}\n"
                    "    id<MTLBuffer> acquire(size_t bytes) {\n"
                    "        size_t bucket = (bytes + 4095) & ~size_t(4095);\n"
                    "        auto& vec = free_[bucket];\n"
                    "        if (!vec.empty()) { id<MTLBuffer> b = vec.back(); vec.pop_back(); return b; }\n"
                    "        used_ += bucket;\n"
                    "        return [dev_ newBufferWithLength:bucket options:MTLResourceStorageModeShared];\n"
                    "    }\n"
                    "    void release(id<MTLBuffer> buf) {\n"
                    "        size_t bucket = buf.length;\n"
                    "        free_[bucket].push_back(buf);\n"
                    "    }\n"
                    "private:\n"
                    "    id<MTLDevice> dev_;\n"
                    "    size_t max_bytes_ = 0;\n"
                    "    size_t used_ = 0;\n"
                    "    std::unordered_map<size_t, std::vector<id<MTLBuffer>>> free_;\n"
                    "};\n```\n"
                    "Keep the exact class name MetalBufferPool, member names, and provide the complete updated C++20 header.";
                auto p_code = tok.encode_chat({{"user", code_prompt}}, true);
                auto st3 = run_generate(eng, tok, p_code, 512, 0.0f, 1.0f, true, false, true, {}, nullptr);
                std::printf("[MTP+Copy Code] prompt=%d (%.2fs) | gen=%d (%.2fs, %.2f tok/s) | cyc=%d (mtp=%d copy=%d m1=%d) avg=%.2f tok/cyc\n",
                            st3.prompt_tokens, st3.prefill_s, st3.completion_tokens, st3.decode_s,
                            st3.completion_tokens / std::max(st3.decode_s, 1e-6),
                            st3.mtp_cycles + st3.copy_cycles + st3.m1_steps, st3.mtp_cycles, st3.copy_cycles, st3.m1_steps,
                            double(st3.completion_tokens) / std::max(1, st3.mtp_cycles + st3.copy_cycles + st3.m1_steps));
                std::string cprev = (st3.reasoning + st3.content).substr(0, 180);
                for (char& c : cprev) if (c == '\n') c = ' ';
                std::printf("  code preview:  %s\n", cprev.c_str());
            }

            std::vector<int32_t> p4k(4096);
            for (int i = 0; i < 4096; ++i) p4k[i] = p_prose[i % p_prose.size()];
            eng.reset_kv();
            auto t0 = std::chrono::steady_clock::now();
            eng.forward(p4k.data(), 4096, 0, false, false);
            double ps = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::printf("[4K Raw Prefill] 4096 tokens in %.2fs -> %.1f tok/s!\n", ps, 4096.0 / ps);
            return 0;
        }

        // Start zero-dep POSIX HTTP/1.1 OpenAI server
        int sfd = ::socket(AF_INET, SOCK_STREAM, 0);
        int opt = 1;
        ::setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons((uint16_t)port);
        ::inet_pton(AF_INET, host.c_str(), &addr.sin_addr);
        if (::bind(sfd, (sockaddr*)&addr, sizeof(addr)) < 0 || ::listen(sfd, 32) < 0) {
            std::perror("bind/listen");
            return 1;
        }
        eng.kv_disk_init();
        // No SA_RESTART: accept() must return EINTR so the accept loop can end.
        struct sigaction kv_sa {};
        kv_sa.sa_handler = kv_on_stop_signal;
        sigemptyset(&kv_sa.sa_mask);
        kv_sa.sa_flags = 0;
        ::sigaction(SIGTERM, &kv_sa, nullptr);
        ::sigaction(SIGINT, &kv_sa, nullptr);
        std::printf("ds41-metal server ready on http://%s:%d (layers=%d, mtp=%d, ced=%d, max_seq=%u, auth=%d)\n",
                    host.c_str(), port, cfg.num_layers, int(eng.has_mtp && use_mtp), int(cfg.ced_prefill),
                    cfg.max_seq_len, int(!api_key.empty()));
        std::fflush(stdout);

        std::signal(SIGPIPE, SIG_IGN);

        // Two-level GPU priority gate: interactive streaming chat turns (high) always preempt queued
        // background utility/vision calls (low), while keepalive uses non-blocking try_lock.
        struct PriorityGate {
            std::mutex mu;
            std::condition_variable cv;
            bool busy = false;
            int high_waiters = 0;

            bool lock(bool high, const std::function<bool()>& cancelled = nullptr) {
                std::unique_lock<std::mutex> lk(mu);
                if (high) ++high_waiters;
                auto waiting = [&]() { return busy || (!high && high_waiters > 0); };
                while (waiting()) {
                    if (cancelled && cancelled()) {
                        if (high) --high_waiters;
                        cv.notify_all();
                        return false;
                    }
                    cv.wait_for(lk, std::chrono::milliseconds(50));
                }
                if (high) --high_waiters;
                if (cancelled && cancelled()) { cv.notify_all(); return false; }
                busy = true;
                return true;
            }
            bool try_lock() {
                std::lock_guard<std::mutex> lk(mu);
                if (busy || high_waiters > 0) return false;
                busy = true;
                return true;
            }
            void unlock() {
                {
                    std::lock_guard<std::mutex> lk(mu);
                    busy = false;
                }
                cv.notify_all();
            }
        } infer_gate;

        struct GateGuard {
            PriorityGate& g;
            bool acquired;
            GateGuard(PriorityGate& gate, bool high, const std::function<bool()>& cancelled = nullptr)
                : g(gate), acquired(g.lock(high, cancelled)) {}
            ~GateGuard() { if (acquired) g.unlock(); }
        };

        // Keep the 296 GB MTLResidencySet hot in AGX GPU page tables across idle gaps (>10s idle otherwise incurs a ~3.2s re-wire stall).
        std::thread([&]() {
            while (true) {
                std::this_thread::sleep_for(std::chrono::milliseconds(750));
                if (!infer_gate.try_lock()) continue;
                @autoreleasepool {
                    id<MTLCommandBuffer> cb = [eng.mtl.queue commandBuffer];
                    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
                    [bl fillBuffer:eng.b_dummy range:NSMakeRange(0, 16) value:0];
                    [bl endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                }
                infer_gate.unlock();
            }
        }).detach();
        std::vector<StoredResponseState> resp_store;
        std::atomic<uint64_t> chat_seq{1};
        uint64_t resp_seq = 1;

        auto build_models_json = [&]() {
            std::string j = "{\"object\":\"list\",\"data\":[{\"id\":\"deepseek-v4.1-flash\",\"object\":\"model\",\"owned_by\":\"ds41-metal\",\"max_model_len\":" + std::to_string(cfg.max_seq_len) + "}";
            for (const auto& alias : model_aliases) {
                if (!alias.empty() && alias != "deepseek-v4.1-flash") {
                    j += ",{\"id\":\"" + json_escape(alias) + "\",\"object\":\"model\",\"owned_by\":\"ds41-metal\",\"max_model_len\":" + std::to_string(cfg.max_seq_len) + "}";
                }
            }
            j += "]}";
            return j;
        };

        auto handle_client = [&](int cfd) {
            @autoreleasepool {
                ClientConnection client{cfd};
                int one = 1;
                ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#ifdef SO_NOSIGPIPE
                ::setsockopt(cfd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
                struct timeval rtv{};
                rtv.tv_sec = 30;
                rtv.tv_usec = 0;
                ::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &rtv, sizeof(rtv));
                struct timeval stv{};
                stv.tv_sec = 5;
                ::setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &stv, sizeof(stv));

                std::string raw;
                raw.reserve(65536);
                char buf[65536];
                size_t header_end = std::string::npos;
                size_t content_len = 0;
                bool is_chunked = false;
                bool sent_continue = false;
                std::string body;

                while (true) {
                    ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
                    if (n <= 0) break;
                    raw.append(buf, (size_t)n);
                    if (header_end == std::string::npos) {
                        header_end = raw.find("\r\n\r\n");
                        if (header_end != std::string::npos) {
                            std::string hdrs = raw.substr(0, header_end);
                            for (char& c : hdrs) if (c >= 'A' && c <= 'Z') c += 32;
                            if (!sent_continue && hdrs.find("expect: 100-continue") != std::string::npos) {
                                client.send( "HTTP/1.1 100 Continue\r\n\r\n");
                                sent_continue = true;
                            }
                            if (hdrs.find("transfer-encoding:") != std::string::npos &&
                                hdrs.find("chunked") != std::string::npos) {
                                is_chunked = true;
                            } else {
                                size_t cl = hdrs.find("content-length:");
                                if (cl != std::string::npos) content_len = std::strtoull(hdrs.c_str() + cl + 15, nullptr, 10);
                            }
                        }
                    }
                    if (header_end != std::string::npos) {
                        if (is_chunked) {
                            if (decode_chunked_body(raw.substr(header_end + 4), body)) break;
                        } else if (raw.size() >= header_end + 4 + content_len) {
                            body = raw.substr(header_end + 4, content_len);
                            break;
                        }
                    }
                }
                if (header_end == std::string::npos) { ::close(cfd); return; }
                std::string hdr_block = raw.substr(0, header_end);
                if (!is_chunked && body.empty() && content_len > 0 && raw.size() >= header_end + 4) {
                    body = raw.substr(header_end + 4, std::min(content_len, raw.size() - (header_end + 4)));
                }

                if (hdr_block.rfind("OPTIONS ", 0) == 0) {
                    client.send( "HTTP/1.1 204 No Content\r\nConnection: close\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nContent-Length: 0\r\n\r\n");
                    ::close(cfd);
                    return;
                }
                if (hdr_block.rfind("GET /health", 0) == 0) {
                    client.send( "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: 15\r\n\r\n{\"status\":\"ok\"}");
                    ::close(cfd);
                    return;
                }

                if (!api_key.empty() && hdr_block.find("Bearer " + api_key) == std::string::npos) {
                    client.send( "HTTP/1.1 401 Unauthorized\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: 27\r\n\r\n{\"error\":\"invalid api key\"}");
                    ::close(cfd);
                    return;
                }

                if (hdr_block.rfind("GET /v1/models", 0) == 0) {
                    std::string j = build_models_json();
                    std::string resp = "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(j.size()) + "\r\n\r\n" + j;
                    client.send( resp);
                    ::close(cfd);
                    return;
                }

                if (hdr_block.rfind("POST /v1/chat/completions", 0) == 0) {
                    auto t_req0 = std::chrono::steady_clock::now();
                    ChatReq creq = parse_chat_req(body);
                    std::string model_esc = json_escape(creq.model);
                    std::string req_id = "chatcmpl-" + std::to_string(chat_seq.fetch_add(1, std::memory_order_relaxed));
                    if (!creq.tool_names.empty()) {
                        static std::mutex tn_mu;
                        static std::string last_tn;
                        std::string tn;
                        for (size_t i = 0; i < creq.tool_names.size(); ++i) { if (i) tn += ","; tn += creq.tool_names[i]; }
                        std::lock_guard<std::mutex> tlk(tn_mu);
                        if (tn != last_tn) {
                            last_tn = tn;
                            std::printf("[tools] decl=%zu names=[%s]\n", creq.tool_names.size(), tn.c_str());
                            std::fflush(stdout);
                        }
                    }
                    auto t_wait0 = std::chrono::steady_clock::now();
                    // Tiny readiness probes (max_tokens <= 4) share high priority with interactive streams.
                    client.cancel_on_eof = creq.stream;
                    auto cancelled = [&]() { return client.cancelled(); };
                    GateGuard lk(infer_gate, creq.stream || creq.max_tokens <= 4, cancelled);
                    if (!lk.acquired || cancelled()) { ::close(cfd); return; }
                    double wait_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_wait0).count();
                    auto t_tok0 = std::chrono::steady_clock::now();
                    auto raw_ids = tok.encode_chat_v41(
                        creq.messages, creq.tool_schemas_json, creq.thinking, creq.reasoning_effort, encode_json_args_to_dsml);
                    double tok_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_tok0).count();
                    (void)t_req0;
                    std::vector<int32_t> prompt_ids;
                    std::vector<ds41::EncodedImageSpan> image_spans;
                    std::string img_err;
                    if (cancelled()) { ::close(cfd); return; }
                    if (!prepare_multimodal_prompt(eng, raw_ids, creq.image_urls, prompt_ids, image_spans, img_err)) {
                        std::string ej = "{\"error\":{\"message\":\"" + json_escape(img_err) + "\",\"type\":\"invalid_request_error\"}}";
                        client.send( "HTTP/1.1 400 Bad Request\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(ej.size()) + "\r\n\r\n" + ej);
                        ::close(cfd);
                        return;
                    }

                    if (creq.stream) {
                        client.send( "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n");
                        auto st = run_generate(eng, tok, prompt_ids, creq.max_tokens, creq.temperature, creq.top_p, use_mtp, true, creq.thinking, creq.stop_seqs,
                            [&](const std::string& piece, bool is_reasoning) {
                                std::string field = is_reasoning ? "reasoning_content" : "content";
                                std::string ev = "data: {\"id\":\"" + req_id + "\",\"object\":\"chat.completion.chunk\",\"model\":\"" + model_esc + "\",\"choices\":[{\"index\":0,\"delta\":{\"" + field + "\":\"" + json_escape(piece) + "\"},\"finish_reason\":null}]}\n\n";
                                client.send( ev);
                            }, &image_spans, cancelled);
                        if (st.cancelled || cancelled()) { ::close(cfd); return; }
                        if (!st.error_code.empty()) {
                            client.send( chat_model_error_sse(st));
                            std::printf("[req] api=chat stream=1 id=%s prompt=%d gen=%d error=%s\n",
                                        req_id.c_str(), st.prompt_tokens, st.completion_tokens, st.error_code.c_str());
                            std::fflush(stdout);
                            ::close(cfd);
                            return;
                        }
                        reconcile_declared_tool_calls(st.tool_calls, creq.tool_names);
                        if (!st.tool_calls.empty()) {
                            std::string tc_ev = "data: {\"id\":\"" + req_id + "\",\"object\":\"chat.completion.chunk\",\"model\":\"" + model_esc + "\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":" + build_tool_calls_json(st.tool_calls, true) + "},\"finish_reason\":null}]}\n\n";
                            client.send( tc_ev);
                        }
                        int prefill_n = std::max(0, st.prompt_tokens - st.cached_tokens);
                        double prompt_ms = std::max(0.01, st.prefill_s * 1000.0);
                        double decode_ms = std::max(0.01, st.decode_s * 1000.0);
                        char ubuf[1024];
                        std::snprintf(ubuf, sizeof(ubuf),
                            "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"model\":\"%s\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"%s\"}],\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d,\"prompt_tokens_details\":{\"cached_tokens\":%d},\"prompt_eval_duration\":%.3f,\"generation_duration\":%.3f,\"prompt_tokens_per_second\":%.2f,\"generation_tokens_per_second\":%.2f},\"timings\":{\"prompt_n\":%d,\"prompt_ms\":%.2f,\"predicted_n\":%d,\"predicted_ms\":%.2f}}\n\ndata: [DONE]\n\n",
                            req_id.c_str(), model_esc.c_str(), st.finish_reason.c_str(), st.prompt_tokens, st.completion_tokens, st.prompt_tokens + st.completion_tokens,
                            st.cached_tokens, st.prefill_s, st.decode_s,
                            prefill_n / std::max(st.prefill_s, 1e-6),
                            st.completion_tokens / std::max(st.decode_s, 1e-6),
                            prefill_n, prompt_ms, st.completion_tokens, decode_ms);
                        client.send( ubuf);
                        std::string tc_names;
                        for (size_t ti = 0; ti < st.tool_calls.size(); ++ti) { if (ti) tc_names += ","; tc_names += st.tool_calls[ti].name; }
                        std::printf("[req] api=chat stream=1 id=%s prompt=%d cached=%d disk=%d imgs=%zu gen=%d finish=%s tools=%zu(%s) decl=%zu wait=%.2fs tok=%.2fs prefill=%.2fs decode=%.2fs (%.1f tok/s, mtp=%d copy=%d m1=%d)\n",
                                    req_id.c_str(), st.prompt_tokens, st.cached_tokens, eng.kv_disk_last, image_spans.size(), st.completion_tokens, st.finish_reason.c_str(), st.tool_calls.size(), tc_names.c_str(), creq.tool_names.size(),
                                    wait_s, tok_s, st.prefill_s, st.decode_s, st.completion_tokens / std::max(st.decode_s, 1e-6),
                                    st.mtp_cycles, st.copy_cycles, st.m1_steps);
                        std::fflush(stdout);
                    } else {
                        auto st = run_generate(eng, tok, prompt_ids, creq.max_tokens, creq.temperature, creq.top_p, use_mtp, true, creq.thinking, creq.stop_seqs, nullptr, &image_spans, cancelled);
                        if (st.cancelled || cancelled()) { ::close(cfd); return; }
                        if (!st.error_code.empty()) {
                            client.send( model_error_http("{\"error\":" + model_output_error_json(st) + "}"));
                            std::printf("[req] api=chat stream=0 id=%s prompt=%d gen=%d error=%s\n",
                                        req_id.c_str(), st.prompt_tokens, st.completion_tokens, st.error_code.c_str());
                            std::fflush(stdout);
                            ::close(cfd);
                            return;
                        }
                        reconcile_declared_tool_calls(st.tool_calls, creq.tool_names);
                        int prefill_n = std::max(0, st.prompt_tokens - st.cached_tokens);
                        double prompt_ms = std::max(0.01, st.prefill_s * 1000.0);
                        double decode_ms = std::max(0.01, st.decode_s * 1000.0);
                        char ubuf[896];
                        std::snprintf(ubuf, sizeof(ubuf),
                            "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d,\"prompt_tokens_details\":{\"cached_tokens\":%d},\"prompt_tokens_per_second\":%.2f,\"generation_tokens_per_second\":%.2f},\"timings\":{\"prompt_n\":%d,\"prompt_ms\":%.2f,\"predicted_n\":%d,\"predicted_ms\":%.2f}",
                            st.prompt_tokens, st.completion_tokens, st.prompt_tokens + st.completion_tokens, st.cached_tokens,
                            prefill_n / std::max(st.prefill_s, 1e-6),
                            st.completion_tokens / std::max(st.decode_s, 1e-6),
                            prefill_n, prompt_ms, st.completion_tokens, decode_ms);
                        std::string msg_json = "{\"role\":\"assistant\",\"content\":";
                        if (st.content.empty() && !st.tool_calls.empty()) msg_json += "null";
                        else msg_json += "\"" + json_escape(st.content) + "\"";
                        if (!st.reasoning.empty()) msg_json += ",\"reasoning_content\":\"" + json_escape(st.reasoning) + "\"";
                        if (!st.tool_calls.empty()) msg_json += ",\"tool_calls\":" + build_tool_calls_json(st.tool_calls, false);
                        msg_json += "}";
                        std::string j = "{\"id\":\"" + req_id + "\",\"object\":\"chat.completion\",\"model\":\"" + model_esc + "\",\"choices\":[{\"index\":0,\"message\":" + msg_json + ",\"finish_reason\":\"" + st.finish_reason + "\"}]," + std::string(ubuf) + "}";
                        std::string resp = "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(j.size()) + "\r\n\r\n" + j;
                        client.send( resp);
                        std::printf("[req] api=chat stream=0 prompt=%d cached=%d disk=%d imgs=%zu gen=%d finish=%s tools=%zu wait=%.2fs tok=%.2fs prefill=%.2fs decode=%.2fs (%.1f tok/s, mtp=%d copy=%d m1=%d)\n",
                                    st.prompt_tokens, st.cached_tokens, eng.kv_disk_last, image_spans.size(), st.completion_tokens, st.finish_reason.c_str(), st.tool_calls.size(),
                                    wait_s, tok_s, st.prefill_s, st.decode_s, st.completion_tokens / std::max(st.decode_s, 1e-6),
                                    st.mtp_cycles, st.copy_cycles, st.m1_steps);
                        std::fflush(stdout);
                    }
                    ::close(cfd);
                    return;
                }

                if (hdr_block.rfind("POST /v1/responses", 0) == 0) {
                    bool wants_stream = parse_chat_req(body).stream;
                    client.cancel_on_eof = wants_stream;
                    auto cancelled = [&]() { return client.cancelled(); };
                    GateGuard lk(infer_gate, wants_stream, cancelled);
                    if (!lk.acquired || cancelled()) { ::close(cfd); return; }
                    std::string prev_id;
                    ChatReq creq = parse_responses_req(body, resp_store, prev_id);
                    auto raw_ids = tok.encode_chat_v41(
                        creq.messages, creq.tool_schemas_json, creq.thinking, creq.reasoning_effort, encode_json_args_to_dsml);
                    std::vector<int32_t> prompt_ids;
                    std::vector<ds41::EncodedImageSpan> image_spans;
                    std::string img_err;
                    if (cancelled()) { ::close(cfd); return; }
                    if (!prepare_multimodal_prompt(eng, raw_ids, creq.image_urls, prompt_ids, image_spans, img_err)) {
                        std::string ej = "{\"error\":{\"message\":\"" + json_escape(img_err) + "\",\"type\":\"invalid_request_error\"}}";
                        client.send( "HTTP/1.1 400 Bad Request\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(ej.size()) + "\r\n\r\n" + ej);
                        ::close(cfd);
                        return;
                    }

                    std::string resp_id = "resp_" + std::to_string(resp_seq++);
                    int64_t created_at = std::chrono::duration_cast<std::chrono::seconds>(
                        std::chrono::system_clock::now().time_since_epoch()).count();
                    GenStats st;

                    if (creq.stream) {
                        client.send( "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n");
                        std::string r_init = "{\"id\":\"" + resp_id + "\",\"object\":\"response\",\"created_at\":" + std::to_string(created_at) +
                                             ",\"status\":\"in_progress\",\"model\":\"" + json_escape(creq.model) + "\",\"output\":[]}";
                        client.send( "event: response.created\ndata: {\"type\":\"response.created\",\"response\":" + r_init + "}\n\n");
                        client.send( "event: response.in_progress\ndata: {\"type\":\"response.in_progress\",\"response\":" + r_init + "}\n\n");

                        std::string msg_id = "msg_" + resp_id;
                        std::string rsn_id = "rsn_" + resp_id;
                        bool rsn_opened = false, msg_opened = false;
                        int out_idx = 0, rsn_idx = -1, msg_idx = -1;

                        st = run_generate(eng, tok, prompt_ids, creq.max_tokens, creq.temperature, creq.top_p, use_mtp, true, creq.thinking, creq.stop_seqs,
                            [&](const std::string& piece, bool is_reasoning) {
                                if (is_reasoning) {
                                    if (!rsn_opened) {
                                        rsn_opened = true; rsn_idx = out_idx++;
                                        client.send( "event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"output_index\":" + std::to_string(rsn_idx) + ",\"item\":{\"id\":\"" + rsn_id + "\",\"type\":\"reasoning\",\"summary\":[]}}\n\n");
                                    }
                                    client.send( "event: response.reasoning_text.delta\ndata: {\"type\":\"response.reasoning_text.delta\",\"item_id\":\"" + rsn_id + "\",\"output_index\":" + std::to_string(rsn_idx) + ",\"content_index\":0,\"delta\":\"" + json_escape(piece) + "\"}\n\n");
                                } else {
                                    if (rsn_opened && msg_idx < 0) {
                                        client.send( "event: response.output_item.done\ndata: {\"type\":\"response.output_item.done\",\"output_index\":" + std::to_string(rsn_idx) + ",\"item\":{\"id\":\"" + rsn_id + "\",\"type\":\"reasoning\",\"summary\":[{\"type\":\"summary_text\",\"text\":\"" + json_escape(st.reasoning) + "\"}]}}\n\n");
                                    }
                                    if (!msg_opened) {
                                        msg_opened = true; msg_idx = out_idx++;
                                        client.send( "event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"output_index\":" + std::to_string(msg_idx) + ",\"item\":{\"id\":\"" + msg_id + "\",\"type\":\"message\",\"status\":\"in_progress\",\"role\":\"assistant\",\"content\":[]}}\n\n");
                                        client.send( "event: response.content_part.added\ndata: {\"type\":\"response.content_part.added\",\"item_id\":\"" + msg_id + "\",\"output_index\":" + std::to_string(msg_idx) + ",\"content_index\":0,\"part\":{\"type\":\"output_text\",\"text\":\"\",\"annotations\":[]}}\n\n");
                                    }
                                    client.send( "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"item_id\":\"" + msg_id + "\",\"output_index\":" + std::to_string(msg_idx) + ",\"content_index\":0,\"delta\":\"" + json_escape(piece) + "\"}\n\n");
                                }
                            }, &image_spans, cancelled);

                        if (st.cancelled || cancelled()) { ::close(cfd); return; }
                        if (!st.error_code.empty()) {
                            std::string failed = build_responses_json(resp_id, created_at, creq.model, st);
                            client.send( "event: response.failed\ndata: {\"type\":\"response.failed\",\"response\":" + failed + "}\n\n");
                            std::printf("[req] api=responses stream=1 id=%s prompt=%d gen=%d error=%s\n",
                                        resp_id.c_str(), st.prompt_tokens, st.completion_tokens, st.error_code.c_str());
                            std::fflush(stdout);
                            ::close(cfd);
                            return;
                        }

                        if (msg_opened) {
                            client.send( "event: response.output_text.done\ndata: {\"type\":\"response.output_text.done\",\"item_id\":\"" + msg_id + "\",\"output_index\":" + std::to_string(msg_idx) + ",\"content_index\":0,\"text\":\"" + json_escape(st.content) + "\"}\n\n");
                            client.send( "event: response.content_part.done\ndata: {\"type\":\"response.content_part.done\",\"item_id\":\"" + msg_id + "\",\"output_index\":" + std::to_string(msg_idx) + ",\"content_index\":0,\"part\":{\"type\":\"output_text\",\"text\":\"" + json_escape(st.content) + "\",\"annotations\":[]}}\n\n");
                            client.send( "event: response.output_item.done\ndata: {\"type\":\"response.output_item.done\",\"output_index\":" + std::to_string(msg_idx) + ",\"item\":{\"id\":\"" + msg_id + "\",\"type\":\"message\",\"status\":\"completed\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"" + json_escape(st.content) + "\",\"annotations\":[]}]}}\n\n");
                        }
                        for (size_t ti = 0; ti < st.tool_calls.size(); ++ti) {
                            const auto& tc = st.tool_calls[ti];
                            std::string fcid = "fc_" + resp_id + "_" + std::to_string(ti);
                            std::string oi = std::to_string(out_idx++);
                            client.send( "event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"output_index\":" + oi + ",\"item\":{\"id\":\"" + fcid + "\",\"type\":\"function_call\",\"status\":\"in_progress\",\"call_id\":\"" + json_escape(tc.id) + "\",\"name\":\"" + json_escape(tc.name) + "\",\"arguments\":\"\"}}\n\n");
                            client.send( "event: response.function_call_arguments.delta\ndata: {\"type\":\"response.function_call_arguments.delta\",\"item_id\":\"" + fcid + "\",\"output_index\":" + oi + ",\"delta\":\"" + json_escape(tc.arguments_json) + "\"}\n\n");
                            client.send( "event: response.function_call_arguments.done\ndata: {\"type\":\"response.function_call_arguments.done\",\"item_id\":\"" + fcid + "\",\"output_index\":" + oi + ",\"arguments\":\"" + json_escape(tc.arguments_json) + "\"}\n\n");
                            client.send( "event: response.output_item.done\ndata: {\"type\":\"response.output_item.done\",\"output_index\":" + oi + ",\"item\":{\"id\":\"" + fcid + "\",\"type\":\"function_call\",\"status\":\"completed\",\"call_id\":\"" + json_escape(tc.id) + "\",\"name\":\"" + json_escape(tc.name) + "\",\"arguments\":\"" + json_escape(tc.arguments_json) + "\"}}\n\n");
                        }
                        std::string full_j = build_responses_json(resp_id, created_at, creq.model, st);
                        std::string terminal = st.finish_reason == "length" ? "response.incomplete" : "response.completed";
                        client.send( "event: " + terminal + "\ndata: {\"type\":\"" + terminal + "\",\"response\":" + full_j + "}\n\n");
                    } else {
                        st = run_generate(eng, tok, prompt_ids, creq.max_tokens, creq.temperature, creq.top_p, use_mtp, true, creq.thinking, creq.stop_seqs, nullptr, &image_spans, cancelled);
                        std::string j = build_responses_json(resp_id, created_at, creq.model, st);
                        if (st.cancelled || cancelled()) { ::close(cfd); return; }
                        if (!st.error_code.empty()) {
                            client.send( model_error_http(j));
                            std::printf("[req] api=responses stream=0 id=%s prompt=%d gen=%d error=%s\n",
                                        resp_id.c_str(), st.prompt_tokens, st.completion_tokens, st.error_code.c_str());
                            std::fflush(stdout);
                            ::close(cfd);
                            return;
                        }
                        std::string resp = "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(j.size()) + "\r\n\r\n" + j;
                        client.send( resp);
                    }

                    if (st.cancelled || cancelled()) { ::close(cfd); return; }
                    ds41::ChatMessage asst;
                    asst.role = "assistant";
                    asst.content = st.content;
                    asst.reasoning_content = st.reasoning;
                    asst.tool_calls = st.tool_calls;
                    creq.messages.push_back(std::move(asst));
                    if (resp_store.size() >= 64) resp_store.erase(resp_store.begin());
                    resp_store.push_back(StoredResponseState{resp_id, std::move(creq.messages), std::move(creq.image_urls)});

                    std::printf("[req] api=responses stream=%d prompt=%d cached=%d imgs=%zu gen=%d finish=%s tools=%zu prefill=%.2fs decode=%.2fs (%.1f tok/s, mtp=%d copy=%d m1=%d)\n",
                                int(creq.stream), st.prompt_tokens, st.cached_tokens, image_spans.size(), st.completion_tokens, st.finish_reason.c_str(), st.tool_calls.size(),
                                st.prefill_s, st.decode_s, st.completion_tokens / std::max(st.decode_s, 1e-6),
                                st.mtp_cycles, st.copy_cycles, st.m1_steps);
                    std::fflush(stdout);
                    ::close(cfd);
                    return;
                }

                client.send( "HTTP/1.1 404 Not Found\r\nConnection: close\r\nContent-Length: 0\r\n\r\n");
                ::close(cfd);
            }
        };

        while (g_kv_stop.load() == 0) {
            sockaddr_in cli{};
            socklen_t clen = sizeof(cli);
            int cfd = ::accept(sfd, (sockaddr*)&cli, &clen);
            if (cfd < 0) continue;
            std::thread(handle_client, cfd).detach();
        }
        // Graceful stop: while no request is running, write every in-memory prefix
        // snapshot to the warm tier so the next start reuses them from disk.
        if (infer_gate.try_lock()) {
            eng.kv_disk_flush_all(45.0);
            eng.kv_disk_wait_idle(15.0);
            infer_gate.unlock();
        } else {
            std::printf("[kv-disk] stop flush skipped: a request is still running\n");
        }
        std::fflush(stdout);
        // The helper threads started above outlive main's local objects; leave without destroying them.
        std::_Exit(0);
    }
    return 0;
}
