using Microsoft.ML;
using Microsoft.ML.Data;
using Microsoft.ML.Transforms.Text;
using System;
using System.Collections.Generic;
using System.Linq;

namespace MLNet_POC.MLVector
{

    public class InputWord
    {
        public string Text { get; set; }
    }

    public class WordVector
    {
        [VectorType(300)] // GloVe/Word2Vec dimension
        public float[] Embedding { get; set; }
    }

    public class SemanticMatcher
    {
        private readonly MLContext _mlContext;
        private readonly ITransformer _embeddingModel;

        public SemanticMatcher(string embeddingFilePath)
        {
            _mlContext = new MLContext();

            var pipeline = _mlContext.Transforms.Text.ApplyWordEmbedding(
                outputColumnName: "Embedding",
                inputColumnName: "Text",
                modelKind: WordEmbeddingEstimator.PretrainedModelKind.SentimentSpecificWordEmbedding
            );

            // NOTE: Built-in embeddings are limited (SSWE). For full GloVe/Word2Vec, you need custom loading
            _embeddingModel = pipeline.Fit(_mlContext.Data.LoadFromEnumerable(new List<InputWord>()));
        }

        public float[] GetVector(string word)
        {
            var data = _mlContext.Data.LoadFromEnumerable(new List<InputWord> { new InputWord { Text = word } });
            var transformed = _embeddingModel.Transform(data);

            var embeddings = _mlContext.Data.CreateEnumerable<WordVector>(transformed, reuseRowObject: false).FirstOrDefault();
            return embeddings?.Embedding ?? new float[300];
        }

        public float CosineSimilarity(float[] v1, float[] v2)
        {
            float dot = 0, norm1 = 0, norm2 = 0;
            for (int i = 0; i < v1.Length; i++)
            {
                dot += v1[i] * v2[i];
                norm1 += v1[i] * v1[i];
                norm2 += v2[i] * v2[i];
            }
            return dot / (float)(Math.Sqrt(norm1) * Math.Sqrt(norm2));
        }
    }

}