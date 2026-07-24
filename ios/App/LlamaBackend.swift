import Foundation
import MuseumGuideKit
import llama

/// ChatBackend over llama.cpp running a quantized Qwen instruct model.
/// Not thread-safe; callers serialize access (ChatViewModel does).
final class LlamaBackend: ChatBackend {
    enum LlamaError: Error, LocalizedError {
        case modelLoadFailed(String)
        case contextCreationFailed
        case tokenizationFailed
        case decodeFailed

        var errorDescription: String? {
            switch self {
            case .modelLoadFailed(let path): return "could not load model at \(path)"
            case .contextCreationFailed: return "could not create llama context"
            case .tokenizationFailed: return "prompt tokenization failed"
            case .decodeFailed: return "llama_decode failed"
            }
        }
    }

    private let model: OpaquePointer
    private let vocab: OpaquePointer
    private let context: OpaquePointer
    private let sampler: UnsafeMutablePointer<llama_sampler>
    private let contextTokens: Int32

    init(modelPath: String, contextTokens: Int32 = 4096,
         temperature: Float = 0.7, topP: Float = 0.9) throws {
        llama_backend_init()

        var modelParams = llama_model_default_params()
        modelParams.n_gpu_layers = 99  // Metal offload
        guard let model = llama_model_load_from_file(modelPath, modelParams) else {
            throw LlamaError.modelLoadFailed(modelPath)
        }
        self.model = model
        self.vocab = llama_model_get_vocab(model)

        var ctxParams = llama_context_default_params()
        ctxParams.n_ctx = UInt32(contextTokens)
        ctxParams.n_batch = 512
        guard let context = llama_init_from_model(model, ctxParams) else {
            llama_model_free(model)
            throw LlamaError.contextCreationFailed
        }
        self.context = context
        self.contextTokens = contextTokens

        let chain = llama_sampler_chain_init(llama_sampler_chain_default_params())
        llama_sampler_chain_add(chain, llama_sampler_init_top_p(topP, 1))
        llama_sampler_chain_add(chain, llama_sampler_init_temp(temperature))
        llama_sampler_chain_add(chain, llama_sampler_init_dist(0x5EED))
        self.sampler = chain!
    }

    deinit {
        llama_sampler_free(sampler)
        llama_free(context)
        llama_model_free(model)
        llama_backend_free()
    }

    func generate(prompt: String, maxTokens: Int,
                  onToken: @escaping (String) -> Void) throws -> String {
        // fresh KV cache per call; ChatSession resends rolling history
        llama_memory_clear(llama_get_memory(context), true)

        var tokens = try tokenize(prompt)
        let budget = Int(contextTokens) - maxTokens - 8
        if tokens.count > budget {
            tokens = Array(tokens.suffix(budget))
        }

        var batch = llama_batch_get_one(&tokens, Int32(tokens.count))
        guard llama_decode(context, batch) == 0 else {
            throw LlamaError.decodeFailed
        }

        var output = ""
        var pieceBuffer = [CChar](repeating: 0, count: 128)

        for _ in 0..<maxTokens {
            var token = llama_sampler_sample(sampler, context, -1)
            if llama_vocab_is_eog(vocab, token) { break }

            let length = llama_token_to_piece(vocab, token, &pieceBuffer,
                                              Int32(pieceBuffer.count), 0, false)
            if length > 0 {
                let piece = String(decoding: pieceBuffer[0..<Int(length)].map {
                    UInt8(bitPattern: $0)
                }, as: UTF8.self)
                output += piece
                onToken(piece)
            }

            batch = llama_batch_get_one(&token, 1)
            guard llama_decode(context, batch) == 0 else {
                throw LlamaError.decodeFailed
            }
        }
        return output
    }

    private func tokenize(_ text: String) throws -> [llama_token] {
        let utf8Count = Int32(text.utf8.count)
        var tokens = [llama_token](repeating: 0, count: Int(utf8Count) + 16)
        let count = llama_tokenize(vocab, text, utf8Count, &tokens,
                                   Int32(tokens.count), true, true)
        guard count >= 0 else { throw LlamaError.tokenizationFailed }
        return Array(tokens[0..<Int(count)])
    }
}
