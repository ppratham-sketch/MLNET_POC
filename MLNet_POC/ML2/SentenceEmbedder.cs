using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;

namespace MLNet_POC.ML2
{
    /*public class SentenceEmbedder
    {
        private readonly InferenceSession _session;
        private readonly Tokenizer _tokenizer;
        private const int MaxLength = 256; // depends on model

        public SentenceEmbedder(string modelPath, string tokenizerPath)
        {
            _session = new InferenceSession(modelPath);
            _tokenizer = new Tokenizer(tokenizerPath);
        }

        public float[] GetEmbedding(string text)
        {
            // 1. Tokenize
            var encoding = _tokenizer.Encode(text);
            var inputIds = PadOrTruncate(encoding.Ids, MaxLength);
            var attentionMask = PadOrTruncate(encoding.AttentionMask, MaxLength);
            var tokenTypeIds = PadOrTruncate(encoding.TypeIds, MaxLength);

            // 2. Convert to tensors
            var inputIdsTensor = new DenseTensor<long>(new[] { 1, MaxLength });
            var attentionMaskTensor = new DenseTensor<long>(new[] { 1, MaxLength });
            var tokenTypeIdsTensor = new DenseTensor<long>(new[] { 1, MaxLength });

            for (int i = 0; i < MaxLength; i++)
            {
                inputIdsTensor[0, i] = inputIds[i];
                attentionMaskTensor[0, i] = attentionMask[i];
                tokenTypeIdsTensor[0, i] = tokenTypeIds[i];
            }

            // 3. Run ONNX model
            var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor("input_ids", inputIdsTensor),
            NamedOnnxValue.CreateFromTensor("attention_mask", attentionMaskTensor),
            NamedOnnxValue.CreateFromTensor("token_type_ids", tokenTypeIdsTensor)
        };

            using var results = _session.Run(inputs);
            var lastHiddenState = results.First().AsEnumerable<float>().ToArray();

            // 4. Mean pooling across tokens (ignoring padding)
            int hiddenSize = lastHiddenState.Length / MaxLength;
            float[] pooled = new float[hiddenSize];
            int validTokens = attentionMask.Sum();

            for (int i = 0; i < MaxLength; i++)
            {
                if (attentionMask[i] == 0) continue;
                for (int j = 0; j < hiddenSize; j++)
                    pooled[j] += lastHiddenState[i * hiddenSize + j];
            }

            for (int j = 0; j < hiddenSize; j++)
                pooled[j] /= validTokens;

            return pooled;
        }

        private List<long> PadOrTruncate(IEnumerable<long> ids, int length)
        {
            var list = ids.Take(length).ToList();
            while (list.Count < length) list.Add(0);
            return list;
        }
    */

    public class SentenceEmbedder
    {
        private readonly InferenceSession _session;
        private readonly SimpleTokenizer _tokenizer;
        private const int MaxLength = 256; // adjust based on your model

        public SentenceEmbedder(string modelPath, string vocabPath)
        {
            _session = new InferenceSession(modelPath);
            _tokenizer = new SimpleTokenizer(vocabPath);
        }

        public float[] GetEmbedding(string text)
        {
            // 1. Tokenize
            var encoding = _tokenizer.Encode(text);
            var inputIds = PadOrTruncate(encoding.Ids, MaxLength);
            var attentionMask = PadOrTruncate(encoding.AttentionMask, MaxLength);
            var tokenTypeIds = PadOrTruncate(encoding.TypeIds, MaxLength);

            // 2. Convert to tensors
            var inputIdsTensor = new DenseTensor<long>(new[] { 1, MaxLength });
            var attentionMaskTensor = new DenseTensor<long>(new[] { 1, MaxLength });
            var tokenTypeIdsTensor = new DenseTensor<long>(new[] { 1, MaxLength });

            for (int i = 0; i < MaxLength; i++)
            {
                inputIdsTensor[0, i] = inputIds[i];
                attentionMaskTensor[0, i] = attentionMask[i];
                tokenTypeIdsTensor[0, i] = tokenTypeIds[i];
            }

            // 3. Run ONNX model
            var inputs = new List<NamedOnnxValue>
            {
                NamedOnnxValue.CreateFromTensor("input_ids", inputIdsTensor),
                NamedOnnxValue.CreateFromTensor("attention_mask", attentionMaskTensor),
                NamedOnnxValue.CreateFromTensor("token_type_ids", tokenTypeIdsTensor)
            };

            using (var results = _session.Run(inputs))
            {
                var lastHiddenState = results.First().AsEnumerable<float>().ToArray();

                // 4. Mean pooling (ignoring padding)
                int hiddenSize = lastHiddenState.Length / MaxLength;
                float[] pooled = new float[hiddenSize];
                long validTokens = attentionMask.Sum();

                for (int i = 0; i < MaxLength; i++)
                {
                    if (attentionMask[i] == 0) continue;
                    for (int j = 0; j < hiddenSize; j++)
                        pooled[j] += lastHiddenState[i * hiddenSize + j];
                }

                for (int j = 0; j < hiddenSize; j++)
                    pooled[j] /= validTokens;

                return pooled;
            }
        }

        private List<long> PadOrTruncate(List<long> ids, int length)
        {
            var list = ids.Take(length).ToList();
            while (list.Count < length) list.Add(0); // padding with 0
            return list;
        }
    }

    public class SimpleTokenizer
    {
        private readonly Dictionary<string, long> _vocab;

        public SimpleTokenizer(string vocabFilePath)
        {
            _vocab = File.ReadAllLines(vocabFilePath)
                         .Select((word, index) => new { word, index = (long)index })
                         .ToDictionary(x => x.word, x => x.index);
        }

        public TokenEncoding Encode(string text)
        {
            var tokens = text.ToLower()
                             .Split(new[] { ' ', '.', ',', '!', '?', ';', ':' }, StringSplitOptions.RemoveEmptyEntries);

            var ids = tokens.Select(t => _vocab.ContainsKey(t) ? _vocab[t] : _vocab["[UNK]"]).ToList();
            var attention = ids.Select(_ => 1L).ToList();
            var typeIds = ids.Select(_ => 0L).ToList();

            return new TokenEncoding
            {
                Ids = ids,
                AttentionMask = attention,
                TypeIds = typeIds
            };
        }
    }

    public class TokenEncoding
    {
        public List<long> Ids { get; set; }
        public List<long> AttentionMask { get; set; }
        public List<long> TypeIds { get; set; }
    }
}