using System;
using System.Collections.Generic;
using System.Linq;
using System.Web;

namespace MLNet_POC.MLVector
{
/*    public class KeywordMatcher
    {
        private SemanticMatcher _semantic;

        public KeywordMatcher(string embeddingPath)
        {
            _semantic = new SemanticMatcher(embeddingPath);
        }

        public string FindBestMatch(string query, List<string> candidates)
        {
            var queryVec = _semantic.GetVector(query);

            float bestScore = -1;
            string bestMatch = null;

            foreach (var candidate in candidates)
            {
                var candVec = _semantic.GetVector(candidate);
                var score = _semantic.CosineSimilarity(queryVec, candVec);

                if (score > bestScore)
                {
                    bestScore = score;
                    bestMatch = candidate;
                }
            }

            return $"{bestMatch} (score={bestScore})";
        }
    }*/

}