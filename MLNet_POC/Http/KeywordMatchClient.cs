using Newtonsoft.Json;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Net.Http;
using System.Text;
using System.Threading.Tasks;
using System.Web;

namespace MLNet_POC.Http
{
    public class KeywordMatchClient
    {
        private readonly HttpClient _httpClient;

        public KeywordMatchClient(string baseUrl = "http://localhost:5000")
        {
            _httpClient = new HttpClient();
        }

        public async Task<Dictionary<string, int>> MatchListsAsync(string[] referenceList, string[] mainList)
        {
            // Ensure HttpClient has the correct base address

            var payload = new
            {
                reference_list = referenceList,
                main_list = mainList
            };

            var json = JsonConvert.SerializeObject(payload);
            var content = new StringContent(json, Encoding.UTF8, "application/json");

            // Matches: curl --location 'http://localhost:10000/match'
            var response = await _httpClient.PostAsync("http://localhost:10000/match", content);

            response.EnsureSuccessStatusCode();

            var responseContent = await response.Content.ReadAsStringAsync();

            // Expecting {"Client Name":2,"DateOfBirth":0, ...} etc.
            return JsonConvert.DeserializeObject<Dictionary<string, int>>(responseContent);
        }
    }
}