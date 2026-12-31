#include "tokenizers/tokenizer.h"
#include "tokenizers/chat_template.h"
#include "tokenizers/pre_tokenized_string.h"
#include "tokenizers/tokenizer_config.h"
#include "core/added_vocabulary_impl.h"

#include <algorithm>

namespace tokenizers {

Tokenizer::Tokenizer() = default;

Tokenizer::Tokenizer(ModelPtr model)
    : model_(std::move(model)),
      added_vocabulary_(std::make_unique<AddedVocabulary>()) {}

Tokenizer::~Tokenizer() = default;
Tokenizer::Tokenizer(Tokenizer&&) noexcept = default;
Tokenizer& Tokenizer::operator=(Tokenizer&&) noexcept = default;

Tokenizer& Tokenizer::with_normalizer(NormalizerPtr normalizer) {
    normalizer_ = std::move(normalizer);
    return *this;
}

Tokenizer& Tokenizer::with_pre_tokenizer(PreTokenizerPtr pre_tokenizer) {
    pre_tokenizer_ = std::move(pre_tokenizer);
    return *this;
}

Tokenizer& Tokenizer::with_post_processor(PostProcessorPtr post_processor) {
    post_processor_ = std::move(post_processor);
    return *this;
}

Tokenizer& Tokenizer::with_decoder(DecoderPtr decoder) {
    decoder_ = std::move(decoder);
    return *this;
}

Tokenizer& Tokenizer::with_truncation(std::optional<TruncationParams> params) {
    truncation_ = std::move(params);
    return *this;
}

Tokenizer& Tokenizer::with_padding(std::optional<PaddingParams> params) {
    padding_ = std::move(params);
    return *this;
}

size_t Tokenizer::get_vocab_size() const {
    size_t size = model_ ? model_->get_vocab_size() : 0;
    if (added_vocabulary_) size += added_vocabulary_->size();
    return size;
}

std::optional<TokenId> Tokenizer::token_to_id(std::string_view token) const {
    if (model_) {
        auto id = model_->token_to_id(token);
        if (id) return id;
    }
    if (added_vocabulary_) {
        return added_vocabulary_->token_to_id(std::string(token));
    }
    return std::nullopt;
}

std::optional<std::string> Tokenizer::id_to_token(TokenId id) const {
    if (model_) {
        auto tok = model_->id_to_token(id);
        if (tok) return tok;
    }
    if (added_vocabulary_) {
        return added_vocabulary_->id_to_token(id);
    }
    return std::nullopt;
}

size_t Tokenizer::add_tokens(const std::vector<AddedToken>& tokens) {
    if (!added_vocabulary_) {
        added_vocabulary_ = std::make_unique<AddedVocabulary>();
    }
    return added_vocabulary_->add_tokens(tokens, model_.get());
}

size_t Tokenizer::add_special_tokens(const std::vector<AddedToken>& tokens) {
    if (!added_vocabulary_) {
        added_vocabulary_ = std::make_unique<AddedVocabulary>();
    }
    return added_vocabulary_->add_special_tokens(tokens, model_.get());
}

Result<Encoding> Tokenizer::encode_single(std::string_view input, bool add_special_tokens) const {
    if (!model_) {
        return make_error("No model set on Tokenizer");
    }

    // 0. Split input on added/special tokens.
    //    Each matched added token becomes a single-token Encoding.
    //    Non-matching segments go through the full pipeline (normalize → pre-tokenize → model).
    if (added_vocabulary_ && !added_vocabulary_->get_added_tokens().empty()) {
        auto segments = added_vocabulary_->split_on_added_tokens(input);
        Encoding merged;
        for (auto& seg : segments) {
            if (seg.id.has_value()) {
                // This segment is an added token — create a single-token encoding
                auto id_str = added_vocabulary_->id_to_token(*seg.id).value_or(seg.text);
                Encoding tok_enc({*seg.id}, {0}, {id_str}, {std::nullopt},
                                 {Offsets{0, seg.text.size()}}, {1}, {1}, {}, {});
                merged.merge_with(std::move(tok_enc), true);
            } else {
                // Regular text — run through the full pipeline
                auto enc = encode_segment(seg.text);
                if (!enc) return std::unexpected(enc.error());
                merged.merge_with(std::move(*enc), true);
            }
        }
        return merged;
    }

    return encode_segment(std::string(input));
}

/// Run the normalize → pre-tokenize → model pipeline on a text segment.
Result<Encoding> Tokenizer::encode_segment(const std::string& text) const {
    // 1. Create PreTokenizedString
    PreTokenizedString pretokenized{text};

    // 2. Normalize
    if (normalizer_) {
        auto result = pretokenized.normalize(
            [this](NormalizedString& ns) { return normalizer_->normalize(ns); });
        if (!result) return std::unexpected(result.error());
    }

    // 3. Pre-tokenize
    if (pre_tokenizer_) {
        auto result = pre_tokenizer_->pre_tokenize(pretokenized);
        if (!result) return std::unexpected(result.error());
    }

    // 4. Tokenize each split using the model
    auto tok_result = pretokenized.tokenize(
        [this](const NormalizedString& ns) -> Result<std::vector<Token>> {
            return model_->tokenize(ns.get());
        });
    if (!tok_result) return std::unexpected(tok_result.error());

    // 5. Build encoding
    auto encoding = pretokenized.into_encoding(std::nullopt, 0, OffsetType::Byte);
    if (!encoding) return std::unexpected(encoding.error());

    return std::move(*encoding);
}

Result<Encoding> Tokenizer::encode_full(std::string_view input, bool add_special_tokens) const {
    auto encoding = encode_single(input, add_special_tokens);
    if (!encoding) return std::unexpected(encoding.error());

    // Post-process
    if (post_processor_) {
        auto result = post_processor_->process(std::move(*encoding), std::nullopt, add_special_tokens);
        if (!result) return std::unexpected(result.error());
        encoding = std::move(*result);
    }
    return encoding;
}

Result<Encoding> Tokenizer::encode(std::string_view input, bool add_special_tokens) const {
    auto encoding = encode_full(input, add_special_tokens);
    if (!encoding) return encoding;

    // Truncation
    if (truncation_) {
        encoding->truncate(truncation_->max_length, truncation_->stride,
                           truncation_->direction == TruncationDirection::Right);
    }

    // Padding
    if (padding_) {
        size_t target = padding_->fixed_length;
        if (padding_->strategy == PaddingStrategy::BatchLongest) {
            target = encoding->len();
        }
        if (padding_->pad_to_multiple_of > 0) {
            size_t m = padding_->pad_to_multiple_of;
            target = ((target + m - 1) / m) * m;
        }
        if (target > 0) {
            encoding->pad(target, padding_->pad_id, padding_->pad_type_id,
                          padding_->pad_token,
                          padding_->direction == PaddingDirection::Right);
        }
    }

    return encoding;
}

Result<Encoding> Tokenizer::encode_pair(std::string_view input, std::string_view pair,
                                         bool add_special_tokens) const {
    auto enc1 = encode_single(input, add_special_tokens);
    if (!enc1) return std::unexpected(enc1.error());

    auto enc2 = encode_single(pair, add_special_tokens);
    if (!enc2) return std::unexpected(enc2.error());

    // Post-process with pair
    if (post_processor_) {
        auto result = post_processor_->process(std::move(*enc1), std::move(*enc2), add_special_tokens);
        if (!result) return std::unexpected(result.error());
        enc1 = std::move(*result);
    } else {
        enc1->merge_with(std::move(*enc2), false);
    }

    // Truncation
    if (truncation_) {
        enc1->truncate(truncation_->max_length, truncation_->stride,
                       truncation_->direction == TruncationDirection::Right);
    }

    // Padding
    if (padding_) {
        size_t target = padding_->fixed_length;
        if (padding_->strategy == PaddingStrategy::BatchLongest) {
            target = enc1->len();
        }
        if (padding_->pad_to_multiple_of > 0) {
            size_t m = padding_->pad_to_multiple_of;
            target = ((target + m - 1) / m) * m;
        }
        if (target > 0) {
            enc1->pad(target, padding_->pad_id, padding_->pad_type_id,
                      padding_->pad_token,
                      padding_->direction == PaddingDirection::Right);
        }
    }

    return enc1;
}

Result<std::vector<Encoding>> Tokenizer::encode_batch(
    const std::vector<std::string>& inputs, bool add_special_tokens) const {
    std::vector<Encoding> results;
    results.reserve(inputs.size());
    for (const auto& input : inputs) {
        auto enc = encode(input, add_special_tokens);
        if (!enc) return std::unexpected(enc.error());
        results.push_back(std::move(*enc));
    }
    return results;
}

Result<std::string> Tokenizer::decode(const std::vector<TokenId>& ids,
                                       bool skip_special_tokens) const {
    if (!model_) {
        return make_error("No model set on Tokenizer");
    }

    std::vector<std::string> tokens;
    tokens.reserve(ids.size());

    for (TokenId id : ids) {
        auto tok = model_->id_to_token(id);
        if (!tok) {
            // Check added vocabulary
            if (added_vocabulary_) {
                tok = added_vocabulary_->id_to_token(id);
            }
            if (!tok) continue;
        }

        if (skip_special_tokens && added_vocabulary_ &&
            added_vocabulary_->is_special_token(*tok)) {
            continue;
        }

        tokens.push_back(std::move(*tok));
    }

    if (decoder_) {
        return decoder_->decode(std::move(tokens));
    }

    // Default: join with space
    std::string result;
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (i > 0) result += ' ';
        result += tokens[i];
    }
    return result;
}

Result<std::vector<std::string>> Tokenizer::decode_batch(
    const std::vector<std::vector<TokenId>>& batch_ids,
    bool skip_special_tokens) const {
    std::vector<std::string> results;
    results.reserve(batch_ids.size());
    for (const auto& ids : batch_ids) {
        auto result = decode(ids, skip_special_tokens);
        if (!result) return std::unexpected(result.error());
        results.push_back(std::move(*result));
    }
    return results;
}

// Serialization: from_file, from_string, from_directory, to_string, save are in serialization.cpp

// ── Config & Chat Template ──────────────────────────────────────────────────

Tokenizer& Tokenizer::with_config(TokenizerConfig config) {
    config_ = std::move(config);
    return *this;
}

const TokenizerConfig* Tokenizer::get_config() const {
    return config_ ? &*config_ : nullptr;
}

std::string Tokenizer::bos_token() const {
    return config_ ? config_->bos_token.value_or("") : "";
}

std::string Tokenizer::eos_token() const {
    return config_ ? config_->eos_token.value_or("") : "";
}

bool Tokenizer::has_chat_template() const {
    return config_ && config_->has_chat_template();
}

std::string Tokenizer::chat_template_str(const std::string& name) const {
    if (!config_) return "";
    return config_->get_chat_template(name).value_or("");
}

Result<std::string> Tokenizer::apply_chat_template(
    const std::vector<ChatMessage>& messages,
    bool add_generation_prompt,
    const std::string& template_name,
    const nlohmann::ordered_json& template_args) const {
    auto tmpl_str = chat_template_str(template_name);
    if (tmpl_str.empty()) {
        return make_error("No chat template available");
    }
    return apply_chat_template(tmpl_str, messages, add_generation_prompt, template_args);
}

Result<std::string> Tokenizer::apply_chat_template(
    const std::string& template_str,
    const std::vector<ChatMessage>& messages,
    bool add_generation_prompt,
    const nlohmann::ordered_json& template_args) const {
    ChatTemplate chat_template(template_str,
                               config_ ? config_->bos_token : std::nullopt,
                               config_ ? config_->eos_token : std::nullopt);
    return chat_template.apply(messages, add_generation_prompt, template_args);
}

Result<std::string> Tokenizer::apply_chat_template_json(
    const nlohmann::ordered_json& messages_json,
    bool add_generation_prompt,
    const std::string& template_name,
    const nlohmann::ordered_json& template_args) const {
    auto tmpl_str = chat_template_str(template_name);
    if (tmpl_str.empty()) {
        return make_error("No chat template available");
    }

    ChatTemplate chat_template(tmpl_str,
                               config_ ? config_->bos_token : std::nullopt,
                               config_ ? config_->eos_token : std::nullopt);
    return chat_template.apply_json(messages_json, add_generation_prompt, template_args);
}

Result<Encoding> Tokenizer::encode_chat(
    const std::vector<ChatMessage>& messages,
    bool add_generation_prompt,
    bool add_special_tokens,
    const nlohmann::ordered_json& template_args) const {
    auto formatted = apply_chat_template(messages, add_generation_prompt, "default",
                                         template_args);
    if (!formatted) return std::unexpected(formatted.error());
    return encode(*formatted, add_special_tokens);
}

Result<Encoding> Tokenizer::encode_chat_json(
    const nlohmann::ordered_json& messages_json,
    bool add_generation_prompt,
    const std::string& template_name,
    const nlohmann::ordered_json& template_args) const {
    auto formatted = apply_chat_template_json(messages_json, add_generation_prompt, template_name, template_args);
    if (!formatted) return std::unexpected(formatted.error());
    return encode(*formatted, false);
}

Result<MultimodalEncoding> Tokenizer::encode_multimodal(
    std::string_view rendered, const MultimodalTokenSpec& spec, std::span<const size_t> counts) const {
    const auto base = encode_full(rendered, false);
    if (!base) return std::unexpected(base.error());
    if (spec.placeholder.empty() && !counts.empty()) return make_error("Multimodal placeholder must not be empty");
    const auto marker = spec.placeholder.empty() ? std::nullopt : token_to_id(spec.placeholder);
    if (!marker && !counts.empty()) return make_error("Tokenizer lacks multimodal placeholder: " + spec.placeholder);
    const auto tokens = [&](const std::string& text) -> Result<std::vector<TokenId>> {
        if (text.empty()) return std::vector<TokenId>{};
        auto encoded = encode_full(text, false);
        if (!encoded) return std::unexpected(encoded.error());
        return encoded->get_ids();
    };
    auto prefix = tokens(spec.prefix), suffix = tokens(spec.suffix);
    if (!prefix) return std::unexpected(prefix.error());
    if (!suffix) return std::unexpected(suffix.error());
    if (marker && (std::ranges::contains(*prefix, *marker) || std::ranges::contains(*suffix, *marker)))
        return make_error("Multimodal wrappers must not contain the placeholder token");
    if (std::ranges::any_of(counts, [](size_t count) { return !count; }))
        return make_error("Multimodal placeholder counts must be positive");
    const auto& ids = base->get_ids();
    std::vector<size_t> positions;
    for (size_t index = 0; index < ids.size(); ++index)
        if (marker && ids[index] == *marker) positions.push_back(index);
    if (positions.size() != counts.size()) return make_error("Multimodal placeholder count mismatch");

    MultimodalEncoding result;
    size_t copied = 0;
    for (size_t index = 0; index < positions.size(); ++index) {
        const auto position = positions[index];
        result.ids.insert(result.ids.end(), ids.begin() + copied, ids.begin() + position);
        const auto prefix_present = !prefix->empty() && position >= prefix->size() &&
            std::equal(prefix->begin(), prefix->end(), ids.begin() + position - prefix->size());
        if (!prefix_present) result.ids.insert(result.ids.end(), prefix->begin(), prefix->end());
        const auto start = result.ids.size();
        result.ids.insert(result.ids.end(), counts[index], *marker);
        result.spans.push_back({start, counts[index]});
        const auto suffix_present = !suffix->empty() && ids.size() - position - 1 >= suffix->size() &&
            std::equal(suffix->begin(), suffix->end(), ids.begin() + position + 1);
        if (!suffix_present) result.ids.insert(result.ids.end(), suffix->begin(), suffix->end());
        copied = position + 1;
    }
    result.ids.insert(result.ids.end(), ids.begin() + copied, ids.end());

    if (!truncation_ || result.ids.size() <= truncation_->max_length) return result;
    const auto dropped = result.ids.size() - truncation_->max_length;
    const bool right = truncation_->direction == TruncationDirection::Right;
    for (auto& span : result.spans) {
        const bool cut = right ? span.position + span.length + suffix->size() > truncation_->max_length
                               : span.position < dropped + prefix->size();
        if (cut) return make_error("Multimodal encoding exceeds the truncation length and would lose an image");
        if (!right) span.position -= dropped;
    }
    if (right) result.ids.resize(truncation_->max_length);
    else result.ids.erase(result.ids.begin(), result.ids.begin() + static_cast<std::ptrdiff_t>(dropped));
    return result;
}

} // namespace tokenizers
