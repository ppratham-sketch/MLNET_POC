using Newtonsoft.Json;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Net.Http;
using System.Text;
using System.Threading.Tasks;
using System.Web;

namespace MLNet_POC.LLM
{
    public class OpenAIService
    {
        private readonly string _apiKey;
        private readonly HttpClient _httpClient;

        public OpenAIService(string apiKey)
        {
            _apiKey = apiKey;
            _httpClient = new HttpClient();
            _httpClient.DefaultRequestHeaders.Add("Authorization", $"Bearer {_apiKey}");
        }

        public async Task<Dictionary<string,int>> RunAsync(List<string> mainList, List<string> referenceList)
        {
            Dictionary<int,string> keyValuePairs = new Dictionary<int, string>();
            for (int i = 0; i < mainList.Count(); i++)
            {

                keyValuePairs[i] = mainList[i];

            }


            var referenceListJson = JsonConvert.SerializeObject(referenceList,Formatting.Indented);
            var dictjson = JsonConvert.SerializeObject(keyValuePairs,Formatting.Indented);


            var payload = new
            {
                model = "gpt-4.1-mini", // same as python
                messages = new[]
                {
        new { role = "system", content = $@"
You are an expert in string matching and indexing.
You will be provided a list X that contains column names from a excel sheet and a  Dictionary Y where its keys are the sequential index and values are column names from another excel sheet. 
Your task is to map each column name in list X to the key of closest logically matching column name value in Dictionary Y.
If there are multiple matching column name values in Dictionary Y, then use key of the first match only.
If no sufficiently close match exists, use -1 as key.

Guidelines:
    - For logical match, consider direct string match, semantic match and fuzzy match.
    - Match column names even if they differ in case, spacing, underscores, or PascalCase etc.
    - Handle abbreviations, synonyms or shorthand notations.
    - Use fuzzy similarity or semantic reasoning to decide the best match.
    - When using fuzzy, must consider their original meanings.

Return only valid JSON (no markdown, no explanation). 
The JSON must be of type Dictionary<string,int>, mapping each column in list X to the best matching key in Dictionary Y or -1 if no match.

list X = {referenceListJson}
Dictionary Y = {dictjson}
"}
    },
                temperature = 0.01
            };

            var json = JsonConvert.SerializeObject(payload);
            var response = await _httpClient.PostAsync(
                "https://api.openai.com/v1/chat/completions",
                new StringContent(json, Encoding.UTF8, "application/json")
            );

            var result = await response.Content.ReadAsStringAsync();
            dynamic parsed = JsonConvert.DeserializeObject(result);
            string jsonAnswer = parsed.choices[0].message.content.ToString();

            var mapping = JsonConvert.DeserializeObject<Dictionary<string, int>>(jsonAnswer);

            return mapping;
        }
    }

}