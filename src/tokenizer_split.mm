#include "tokenizer_split.hpp"
#import <Foundation/Foundation.h>
#include <cstdlib>

namespace ds41 {
std::vector<std::string> pretokenize_v41(std::string_view text) {
    @autoreleasepool {
        static NSArray<NSRegularExpression*>* patterns = [] {
            NSArray<NSString*>* source = @[
                @"\\p{N}{1,3}",
                @"[\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+",
                @"[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+"
            ];
            NSMutableArray<NSRegularExpression*>* result = [NSMutableArray array];
            for (NSString* expression in source) {
                NSError* error = nil;
                NSRegularExpression* regex = [NSRegularExpression regularExpressionWithPattern:expression options:0 error:&error];
                if (!regex || error) std::abort();
                [result addObject:regex];
            }
            return [result copy];
        }();
        NSString* input = [[NSString alloc] initWithBytes:text.data() length:text.size() encoding:NSUTF8StringEncoding];
        // API inputs are validated UTF-8. Preserve invalid raw bytes for callers
        // outside that boundary instead of silently deleting them.
        if (!input) return {std::string(text)};
        NSArray<NSString*>* parts = @[input];
        for (NSRegularExpression* regex in patterns) {
            NSMutableArray<NSString*>* next = [NSMutableArray array];
            for (NSString* part in parts) {
                NSUInteger position = 0;
                for (NSTextCheckingResult* match in [regex matchesInString:part options:0 range:NSMakeRange(0, part.length)]) {
                    NSRange range = match.range;
                    if (range.location > position) [next addObject:[part substringWithRange:NSMakeRange(position, range.location-position)]];
                    if (range.length) [next addObject:[part substringWithRange:range]];
                    position = NSMaxRange(range);
                }
                if (position < part.length) [next addObject:[part substringFromIndex:position]];
            }
            parts = next;
        }
        std::vector<std::string> result;
        result.reserve(parts.count);
        for (NSString* part in parts) {
            NSData* bytes = [part dataUsingEncoding:NSUTF8StringEncoding];
            result.emplace_back(static_cast<const char*>(bytes.bytes), bytes.length);
        }
        return result;
    }
}
}
