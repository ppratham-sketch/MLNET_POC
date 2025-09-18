using FuzzySharp;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Web;

namespace MLNet_POC.ML2
{
    /*    public class SemanticKeywordMatcher
        {
            private readonly InferenceSession _session;

            public SemanticKeywordMatcher(string modelPath)
            {
                _session = new InferenceSession(modelPath);
            }

            private float[] GetEmbedding(string text)
            {
                // Tokenization step: here you would preprocess text into tokens
                // For demo purposes assume you have a function Tokenize(text) -> tensor
                // In real implementation, integrate HuggingFace tokenizer (C# or pre-tokenized)

                var inputTensor = new DenseTensor<long>(new[] { 1, text.Length });
                for (int i = 0; i < text.Length; i++)
                    inputTensor[0, i] = text[i]; // fake encoding (replace with tokenizer)

                var inputs = new List<NamedOnnxValue>
            {
                NamedOnnxValue.CreateFromTensor("input_ids", inputTensor)
            };

                var results = _session.Run(inputs);
                var output = results.First().AsEnumerable<float>().ToArray();

                return output;
            }

            private double CosineSimilarity(float[] v1, float[] v2)
            {
                double dot = 0, normA = 0, normB = 0;
                for (int i = 0; i < v1.Length; i++)
                {
                    dot += v1[i] * v2[i];
                    normA += Math.Pow(v1[i], 2);
                    normB += Math.Pow(v2[i], 2);
                }
                return dot / (Math.Sqrt(normA) * Math.Sqrt(normB));
            }

            public Dictionary<string, string> MatchKeywords(List<string> list1, List<string> list2)
            {
                var results = new Dictionary<string, string>();
                var embeddings2 = list2.ToDictionary(w => w, w => GetEmbedding(w));

                foreach (var word1 in list1)
                {
                    var v1 = GetEmbedding(word1);
                    string bestMatch = null;
                    double bestScore = -1;

                    foreach (var kvp in embeddings2)
                    {
                        double score = CosineSimilarity(v1, kvp.Value);
                        if (score > bestScore)
                        {
                            bestScore = score;
                            bestMatch = kvp.Key;
                        }
                    }

                    results[word1] = bestMatch;
                }

                return results;}}
          */


    // Second Method : Working But Not Accurate
    /*public class KeywordMatcher
    {
        private readonly SentenceEmbedder _embedder;

        public KeywordMatcher(SentenceEmbedder embedder)
        {
            _embedder = embedder;
        }

        public Dictionary<string, string> Match(List<string> list1, List<string> list2)
        {
            var result = new Dictionary<string, string>();
            var embeddings2 = list2.ToDictionary(w => w, w => _embedder.GetEmbedding(w));

            foreach (var word1 in list1)
            {
                var v1 = _embedder.GetEmbedding(word1);
                string bestMatch = null;
                double bestScore = -1;

                foreach (var kvp in embeddings2)
                {
                    double score = CosineSimilarity(v1, kvp.Value);
                    if (score > bestScore)
                    {
                        bestScore = score;
                        bestMatch = kvp.Key;
                    }
                }

                result[word1] = bestMatch;
            }

            return result;
        }

        private double CosineSimilarity(float[] v1, float[] v2)
        {
            double dot = 0, normA = 0, normB = 0;
            for (int i = 0; i < v1.Length; i++)
            {
                dot += v1[i] * v2[i];
                normA += Math.Pow(v1[i], 2);
                normB += Math.Pow(v2[i], 2);
            }
            return dot / (Math.Sqrt(normA) * Math.Sqrt(normB));
        }
    }*/

    /*    public class KeywordMatcher
        {
            private readonly SentenceEmbedder _embedder;

            public KeywordMatcher(SentenceEmbedder embedder)
            {
                _embedder = embedder;
            }

            public Dictionary<string, string> Match(string[] list1, string[] list2, double semanticThreshold = 0.75, int fuzzyThreshold = 85)
            {
                var result = new Dictionary<string, string>();
                var embeddings2 = list2.ToDictionary(w => w, w => _embedder.GetEmbedding(w));

                foreach (var word1 in list1)
                {
                    // ---------- 1. Fuzzy Match ----------
                    string fuzzyMatch = GetBestFuzzyMatch(word1, list2, out int fuzzyScore);

                    if (fuzzyScore >= fuzzyThreshold)
                    {
                        result[word1] = fuzzyMatch + $" (fuzzy:{fuzzyScore})";
                        continue; // good enough → skip semantic
                    }

                    // ---------- 2. Semantic Match ----------
                    var v1 = _embedder.GetEmbedding(word1);
                    string bestMatch = null;
                    double bestScore = -1;

                    foreach (var kvp in embeddings2)
                    {
                        double score = CosineSimilarity(v1, kvp.Value);
                        if (score > bestScore)
                        {
                            bestScore = score;
                            bestMatch = kvp.Key;
                        }
                    }

                    if (bestScore >= semanticThreshold)
                        result[word1] = bestMatch + $" (semantic:{bestScore:F2})";
                    else
                        result[word1] = "No good match";
                }

                return result;
            }

            // Cosine similarity (already in your code)
            private double CosineSimilarity(float[] v1, float[] v2)
            {
                double dot = 0, normA = 0, normB = 0;
                for (int i = 0; i < v1.Length; i++)
                {
                    dot += v1[i] * v2[i];
                    normA += Math.Pow(v1[i], 2);
                    normB += Math.Pow(v2[i], 2);
                }
                return dot / (Math.Sqrt(normA) * Math.Sqrt(normB));
            }

            // Fuzzy matching using Levenshtein
            private string GetBestFuzzyMatch(string input, string[] candidates, out int bestScore)
            {
                string bestMatch = null;
                bestScore = -1;

                foreach (var candidate in candidates)
                {
                    int score = FuzzyScore(input, candidate);
                    if (score > bestScore)
                    {
                        bestScore = score;
                        bestMatch = candidate;
                    }
                }

                return bestMatch;
            }

            // Simple Levenshtein ratio (scaled 0-100)
            private int FuzzyScore(string s1, string s2)
            {
                int distance = LevenshteinDistance(s1.ToLower(), s2.ToLower());
                int maxLen = Math.Max(s1.Length, s2.Length);
                return maxLen == 0 ? 100 : (int)((1.0 - (double)distance / maxLen) * 100);
            }

            private int LevenshteinDistance(string s, string t)
            {
                int n = s.Length;
                int m = t.Length;
                int[,] d = new int[n + 1, m + 1];

                if (n == 0) return m;
                if (m == 0) return n;

                for (int i = 0; i <= n; d[i, 0] = i++) { }
                for (int j = 0; j <= m; d[0, j] = j++) { }

                for (int i = 1; i <= n; i++)
                {
                    for (int j = 1; j <= m; j++)
                    {
                        int cost = (t[j - 1] == s[i - 1]) ? 0 : 1;
                        d[i, j] = Math.Min(
                            Math.Min(d[i - 1, j] + 1, d[i, j - 1] + 1),
                            d[i - 1, j - 1] + cost);
                    }
                }

                return d[n, m];
            }
        }*/

    public class KeywordMatcher
    {
        private readonly SentenceEmbedder _embedder;

        public KeywordMatcher(SentenceEmbedder embedder)
        {
            _embedder = embedder;
        }

        public Dictionary<string, string> Match(
            string[] list1, string[] list2,
            double semanticThreshold = 0.75, int fuzzyThreshold = 85)
        {
            var result = new Dictionary<string, string>();
            var embeddings2 = list2.ToDictionary(w => w, w => _embedder.GetEmbedding(w));

            foreach (var word1 in list1)
            {
                // ---------- 1. Fuzzy Match ----------
                string fuzzyMatch = GetBestFuzzyMatch(word1, list2, out int fuzzyScore);

                if (fuzzyScore >= fuzzyThreshold)
                {
                    result[word1] = fuzzyMatch + $" (fuzzy:{fuzzyScore})";
                    continue; // good enough → skip semantic
                }

                // ---------- 2. Semantic Match ----------
                var v1 = _embedder.GetEmbedding(word1);
                string bestMatch = null;
                double bestScore = -1;

                foreach (var kvp in embeddings2)
                {
                    double score = CosineSimilarity(v1, kvp.Value);
                    if (score > bestScore)
                    {
                        bestScore = score;
                        bestMatch = kvp.Key;
                    }
                }

                if (bestScore >= semanticThreshold)
                    result[word1] = bestMatch + $" (semantic:{bestScore:F2})";
                else
                    result[word1] = "No good match";
            }

            return result;
        }

        // Cosine similarity (unchanged)
        private double CosineSimilarity(float[] v1, float[] v2)
        {
            double dot = 0, normA = 0, normB = 0;
            for (int i = 0; i < v1.Length; i++)
            {
                dot += v1[i] * v2[i];
                normA += Math.Pow(v1[i], 2);
                normB += Math.Pow(v2[i], 2);
            }
            return dot / (Math.Sqrt(normA) * Math.Sqrt(normB));
        }

        // ---------- Improved Fuzzy Matching ----------
        private string GetBestFuzzyMatch(string input, string[] candidates, out int bestScore)
        {
            string bestMatch = null;
            bestScore = -1;

            foreach (var candidate in candidates)
            {
                // Multiple fuzzy strategies
                int score1 = Fuzz.TokenSetRatio(input, candidate);
                int score2 = Fuzz.PartialRatio(input, candidate);
                int score = Math.Max(score1, score2);

                // Acronym check (e.g., DOJ ↔ Date of Joining)
                string initials = string.Concat(
                    candidate.Split(new[] { ' ' }, StringSplitOptions.RemoveEmptyEntries)
                             .Select(w => char.ToUpper(w[0]))
                );
                if (string.Equals(input.ToUpper(), initials, StringComparison.OrdinalIgnoreCase))
                {
                    score = 100;
                }

                if (score > bestScore)
                {
                    bestScore = score;
                    bestMatch = candidate;
                }
            }

            return bestMatch;
        }
    }
}